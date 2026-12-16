"""The team's locked model, called through its own code (nothing re-implemented), plus SubspaceAD and LocalSubspaceAD."""
import shutil
import sys
import tempfile
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from ..base import DEV, Method, module_bytes, module_params, rgb
from ..paths import ROOT, TEAM, THIRD

sys.path.append(str(TEAM))


class _SC203(Method):
    tier = "A"
    bs = 8                    # the batch size of the team's locked runs; fp16 features change slightly with it

    def __init__(self, **kw):
        super().__init__(**kw)
        self.pp = "center-crop" if self.frame == "native" else "full-frame"
        self.crop = 0.875 if self.frame == "native" else 1.0

    def _enc(self):
        from sc203_bplus.features import load_dinov2_encoder
        if not hasattr(self, "enc"):
            self.enc = load_dinov2_encoder("b14", DEV, max_block=8)
        return self.enc

    def _tokens(self, paths):
        """[392-token, 784-token] features on disk-backed memmaps, plus a cleanup function."""
        from sc203_bplus.features import extract_single_pass_features
        (ROOT / "results").mkdir(exist_ok=True)
        tmp = Path(tempfile.mkdtemp(prefix="_tok_", dir=ROOT / "results"))
        f = extract_single_pass_features(paths, self._enc(), DEV, self.pp, batch_size=self.bs, include_v1_v2=False, memmap_dir=tmp)
        return [f["sub_392"], f["sub_784"]], lambda: shutil.rmtree(tmp, ignore_errors=True)

    def fit(self, train, seed=0):
        from sc203_bplus.runners.stage7_v3_optim import compute_build_cov_f64
        from sc203_bplus.subspace_codec import fit_pca_spectrum, load_class_bank
        toks, done = self._tokens(train)
        spectra = [fit_pca_spectrum(t, device=DEV) for t in toks]
        covs = [compute_build_cov_f64(t, device=DEV)[1] for t in toks]
        del toks
        done()
        self.payload = self._encode(spectra, covs)
        self.bank = load_class_bank(self.payload, DEV)

    def predict(self, paths):
        from sc203_bplus.subspace_codec import score_multiscale_bank
        s, m = [], []
        for i in range(0, len(paths), 256):
            toks, done = self._tokens(paths[i:i + 256])
            sc, mp = score_multiscale_bank(toks, self.bank, DEV)
            del toks
            done()
            s.append(torch.as_tensor(sc).float().cpu())
            m.append(torch.as_tensor(mp).float().cpu().reshape(-1, *mp.shape[-2:]))
        return torch.cat(s).numpy(), torch.cat(m)

    def memory(self):
        e = self._enc()
        return {"shared_bytes": module_bytes(e), "shared_params": module_params(e), "class_bytes": len(self.payload),
                "class_state": "serialized payload incl. header, means, scales"}


class OursS2(_SC203):
    name = "ours_s2_64k"

    def _encode(self, spectra, covs):
        from sc203_bplus.runners.stage8_paper_closure import encode_stage8_subspace_bank
        return encode_stage8_subspace_bank(spectra, covs, budget_bytes=64 * 1024, solver="gptq")["payload"]


class OursBPlus(_SC203):
    name = "ours_bplus_256k"

    def _encode(self, spectra, covs):
        from sc203_bplus.subspace_codec import SubspaceCodecConfig, encode_class_bank
        return encode_class_bank(spectra, SubspaceCodecConfig(side_mode="adaptive", codec="int8", budget_bytes=256 * 1024))["payload"]


class _GiantTokens:
    """DINOv2-with-registers-giant tokens as SubspaceAD defines them (HF hidden_states, layers -12..-18, mean, 672 px)."""

    ckpt = "facebook/dinov2-with-registers-giant"

    def __init__(self, res=672, layers=(-12, -13, -14, -15, -16, -17, -18)):
        from transformers import AutoImageProcessor, AutoModel
        self.res = res
        self.proc = AutoImageProcessor.from_pretrained(self.ckpt)
        self.model = AutoModel.from_pretrained(self.ckpt, dtype=torch.float16).eval().requires_grad_(False)
        n = self.model.config.num_hidden_layers
        self.blocks = sorted(n + k for k in layers)                  # hidden_states[n+1+k] is the output of block n+k
        self.layer_list = self.model.encoder.layer
        self.model.encoder.layer = self.layer_list[:self.blocks[-1] + 1]   # later blocks are never read
        self.model.to(DEV)
        self.skip = 1 + self.model.config.num_register_tokens
        self.side = res // self.model.config.patch_size

    @torch.no_grad()
    def __call__(self, pil):
        sz = {"height": self.res, "width": self.res}
        x = self.proc(images=pil, return_tensors="pt", do_resize=True, size=sz, do_center_crop=False)["pixel_values"].to(DEV, torch.float16)
        hs = []

        def grab(_m, _a, o):
            hs.append((o[0] if isinstance(o, (tuple, list)) else o)[:, self.skip:].float())
        hooks = [self.model.encoder.layer[i].register_forward_hook(grab) for i in self.blocks]
        self.model(pixel_values=x)
        for h in hooks:
            h.remove()
        assert len(hs) == len(self.blocks) and hs[0].shape[1] == self.side ** 2
        return torch.stack(hs).mean(0)                               # [B, P, 1536]


class SubspaceAD(Method):
    """Official settings (scripts/benchmark_full_shot.sh): ViT-g/14-reg, 672 px, EV 0.99, reconstruction residual, mtop1p."""

    name = "subspacead_g"
    tier = "A"
    deviations = ("fp16 backbone with SDPA instead of fp32 eager attention: attention maps are only used by the optional saliency mask, "
                  "and fp32 + output_attentions does not fit 8 GB",)

    def fit(self, train, seed=0):
        self.net = _GiantTokens()
        d = 1536
        mu = torch.zeros(d, dtype=torch.float64, device=DEV)
        s2 = torch.zeros(d, d, dtype=torch.float64, device=DEV)
        n, shift = 0, None
        for p in train:
            z = self.net([rgb(p)]).reshape(-1, d).double()
            shift = z.mean(0) if shift is None else shift            # shifted accumulation: one pass, same covariance
            z = z - shift
            mu += z.sum(0)
            s2 += z.T @ z
            n += len(z)
        m = mu / n
        ev, V = torch.linalg.eigh((s2 - n * torch.outer(m, m)) / (n - 1))
        ev, V = ev.flip(0), V.flip(1)
        k = int(torch.searchsorted(torch.cumsum(ev, 0) / ev.sum(), torch.tensor([0.99], dtype=ev.dtype, device=DEV)).item()) + 1
        self.k, self.mu, self.V = k, (m + shift).float(), V[:, :k].float()

    def predict(self, paths):
        sys.path.insert(0, str(THIRD / "SubspaceAD" / "src"))
        from subspacead.post_process.scoring import aggregate_image_score, post_process_map
        s, m = [], []
        for p in paths:
            z = self.net([rgb(p)])[0] - self.mu
            r = (z - (z @ self.V) @ self.V.T).square().sum(-1)
            a = post_process_map(r.reshape(self.net.side, self.net.side).cpu().numpy(), self.net.res)
            s.append(aggregate_image_score(a, "mtop1p"))
            m.append(F.interpolate(torch.from_numpy(a)[None, None], (256, 256), mode="bilinear", align_corners=False)[0, 0])
        return np.array(s), torch.stack(m)

    def memory(self):
        n = (self.k + 1) * 1536
        return {"shared_bytes": module_bytes(self.net.model), "shared_params": module_params(self.net.model), "class_bytes": n * 4, "class_bytes_fp16": n * 2,
                "class_state": f"fp32 mean + {self.k} PCA axes"}


class LocalSubspace(Method):
    """LocalSubspaceAD (arXiv 2611.32424), K=128, tau=0.99, on the same DINOv2-B tokens (784 px) as our model."""

    name = "local_subspace_b"
    tier = "A"
    K = 128
    deviations = ("no public code found: this is the team's re-implementation", "DINOv2-B blocks 5-8 (our tokens) instead of ViT-g / DINOv3-L")

    def fit(self, train, seed=0):
        from ..local_subspace import fit_local
        self.h = OursS2(frame=self.frame)
        self.crop = self.h.crop
        toks, done = self.h._tokens(train)
        self.model = fit_local(np.asarray(toks[1]), self.K, seed=seed)
        del toks
        done()

    def predict(self, paths):
        from sc203_bplus.subspace_codec import gaussian_blur_separable, mtop1p_score
        from ..local_subspace import score_local
        s, m = [], []
        for i in range(0, len(paths), 128):
            toks, done = self.h._tokens(paths[i:i + 128])
            r = score_local(np.asarray(toks[1]), self.model)
            del toks
            done()
            r = F.interpolate(r[:, None], (224, 224), mode="bilinear", align_corners=False)
            r = gaussian_blur_separable(r).reshape(-1, 224, 224)
            s.append(mtop1p_score(r).cpu())
            m.append(r.cpu())
        return torch.cat(s).numpy(), torch.cat(m)

    def memory(self):
        from ..local_subspace import model_bytes
        e = self.h._enc()
        return {"shared_bytes": module_bytes(e), "shared_params": module_params(e), "class_bytes": model_bytes(self.model, 2.0),
                "class_state": f"fp16 means + bases of {len(self.model['ranks'])} clusters"}
