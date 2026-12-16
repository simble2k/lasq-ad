"""Adapters around the authors' own repositories in third_party/."""
import os
import sys
import time
from types import SimpleNamespace

import numpy as np
import torch

from ..base import DEV, Method, batches, module_bytes, module_params, rgb
from ..paths import DTD, THIRD, WEIGHTS
from ..spill import DiskList


class ADiT(Method):
    """cnulab/ADiT run_retrieve_seq.py: 512 px, layers 2,5,8,11, k_image=150, max_ratio=0.01, full patch bank (no coreset)."""

    name = "adit_base"
    size = "base"
    tier = "B*"

    class _DS(torch.utils.data.Dataset):
        def __init__(self, paths, tf, test):
            self.p, self.tf, self.test = paths, tf, test

        def __len__(self):
            return len(self.p)

        def __getitem__(self, i):
            x = self.tf(rgb(self.p[i]))
            return (x, torch.zeros(1, 8, 8), 0, str(self.p[i])) if self.test else (x, 0)

    def fit(self, train, seed=0):
        sys.path.insert(0, str(THIRD / "ADiT"))
        from detect.ret.dataset import get_data_transforms
        from detect.ret.ret_sep import build_memory_bank_multilayer
        from models import get_model
        self.net = get_model(model=f"adit/adit_{self.size}")
        sd = torch.load(THIRD / "ADiT" / "adit_ckpts" / f"adit_{self.size}.pt", map_location="cpu", weights_only=True)
        self.net.load_state_dict(sd.get("student_model", sd))
        self.net.to(DEV).eval()
        self.tf = get_data_transforms(512)[0]
        self.layers, self.cls, self.patch = build_memory_bank_multilayer(
            encoder=self.net, dataset=self._DS(train, self.tf, False), device=DEV, batch_size=8, layer_idx_list=[2, 5, 8, 11], num_workers=0)

    def predict(self, paths):
        from detect.ret.ret_sep import eval_patch_knn_multilayer_cluster
        s, m = [], []
        for i in range(0, len(paths), 200):                          # chunked: the official function keeps 512x512 maps in VRAM
            dl = torch.utils.data.DataLoader(self._DS(paths[i:i + 200], self.tf, True), batch_size=1)
            _, a, _, b, _ = eval_patch_knn_multilayer_cluster(
                encoder=self.net, layer_indices=self.layers, cls_banks=self.cls, patch_banks=self.patch, test_dataloader=dl, device=DEV,
                k_image=150, resize_mask=512, max_ratio=0.01)
            s.append(b)
            m.append(torch.from_numpy(a))
        return np.concatenate(s), torch.cat(m)

    def memory(self):
        n = sum(t.numel() for t in [*self.patch, self.cls[-1]])      # every patch bank is read, but only the last CLS bank
        return {"shared_bytes": module_bytes(self.net), "shared_params": module_params(self.net), "class_bytes": int(n * 4), "class_bytes_fp16": int(n * 2),
                "class_state": "all training patches of 4 layers (fp32 as released)"}


class ADiTSmall(ADiT):
    name = "adit_small"
    size = "small"


class ProCon(Method):
    """jw-chae/Procon, paper recipe p3_drop4_3689, 5 banks; 5% coreset on MVTec/VisA, 1% elsewhere; 448->392 crop in native mode."""

    name = "procon"
    tier = "A"

    def fit(self, train, seed=0):
        sys.path.insert(0, str(THIRD / "Procon"))
        from procon.consensus.banks import build_consensus_banks
        from procon.consensus.recipes import get_recipe
        from procon.engine import build_feature_extractor
        from procon.models.backbones import dinov2_multilayer  # noqa: F401
        from procon.models.feature_extractors import vit_patchcore  # noqa: F401
        from procon.utils import load_yaml
        cfg = load_yaml(str(THIRD / "Procon" / "configs" / "mvtec_default.yaml"))
        self.r = get_recipe("p3_drop4_3689")
        self.groups = self.r["v28_groups"]
        ratio = self.cfg.get("memory_ratio") or (0.05 if self.cfg.get("dataset") in ("mvtec_ad", "visa") else 0.01)
        self.resize = 448 if self.frame == "native" else 392
        self.crop = 0.875 if self.frame == "native" else 1.0
        torch.manual_seed(seed)
        np.random.seed(seed)
        cfg["backbone"]["layers"] = sorted({x for g in self.groups.values() for x in g})
        # ProCon calls torch.hub.load("facebookresearch/dinov2") on an unpinned branch through GitHub's rate-limited API: use the pinned clone.
        hub = torch.hub.load
        torch.hub.load = lambda repo, *a, **k: hub(str(THIRD / "dinov2"), *a, source="local", **k)
        try:
            self.ext = build_feature_extractor(cfg["features"], backbone_cfg=cfg["backbone"])
        finally:
            torch.hub.load = hub
        self.ext.backbone.to(DEV)
        feats = {g: DiskList() for g in self.groups}
        with torch.inference_mode():
            for x in self._load(train, 8):
                for g, t in self.ext.extract_groups(x, self.groups).items():
                    feats[g].append(t.detach().float().flatten(0, 1))
        self.banks = {}
        for g in self.groups:
            bk = build_consensus_banks(feats.pop(g).vstack("cpu"), None, num_banks=self.r["num_banks"], ratio=ratio, seed=seed, diversity="seed",
                                       proj_dim=192, device=None, dtype="fp16")
            self.banks[g] = [b.embeddings.to(DEV, torch.float16) for b in bk]

    def _load(self, paths, bs):
        from procon.data.gpu_transforms import preprocess_images
        from torchvision.transforms.functional import to_tensor
        for i in range(0, len(paths), bs):
            yield preprocess_images([to_tensor(rgb(p)) for p in paths[i:i + bs]], 392, self.resize, DEV)

    @torch.inference_mode()
    def predict(self, paths):
        from procon.consensus.runner import _score_one_image_layergroup
        from procon.postprocess.maps import blur_map, patches_to_map
        s, m, g = [], [], list(self.groups)
        for x in self._load(paths, 8):
            f = self.ext.extract_groups(x, self.groups)
            for j in range(len(x)):
                sc, sf = _score_one_image_layergroup(
                    {k: f[k][j] for k in g}, g, self.banks, {}, sp_k=self.r["softproj_k"], sp_tau=None, groupnorm=self.r["v28_groupnorm"],
                    layer_combine=self.r["layer_combine"], trim_ratio=0.1, pool="quantile", q=0.5, readout=self.r["v28_readout"],
                    topmean_ratio=self.r["topmean_ratio"])
                s.append(sc)
                m.append(blur_map(patches_to_map(sf[None], self.ext.last_grid_shape, 392), 4, use_torch=True)[0, 0].float().cpu())
        return np.array(s), torch.stack(m)

    def memory(self):
        net = self.ext.backbone.model
        return {"shared_bytes": module_bytes(net), "shared_params": module_params(net),
                "class_bytes": int(sum(b.numel() * 2 for v in self.banks.values() for b in v)), "class_state": "5 fp16 coresets x 4 layers"}


class _Edge(Method):
    """AMCO-UniPD/moviad with MobileNetV2 at 224 px (ImageNet normalisation)."""

    tier = "A"

    def __init__(self, **kw):
        super().__init__(**kw)
        from torchvision import transforms as T
        sys.path.insert(0, str(THIRD / "moviad" / "src"))
        self.tf = T.Compose([T.Resize((224, 224)), T.ToTensor(), T.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])])


RESCALE = ("moviad min-max rescales each BATCH of anomaly maps (anomaly_map.py: rescale), which makes pixel scores depend on batch size and image order; "
           "the rescale is disabled here",)


class PatchCoreEdge(_Edge):
    """PatchCore-Edge: layers 4,7,10, coreset of 10 000 patches."""

    name = "patchcore_edge"
    pq = False
    deviations = RESCALE

    def fit(self, train, seed=0):
        from moviad.models.patchcore.anomaly_map import AnomalyMapGenerator
        from moviad.models.patchcore.patchcore import PatchCore
        AnomalyMapGenerator.rescale = staticmethod(lambda x: x)
        from moviad.utilities.custom_feature_extractor_trimmed import CustomFeatureExtractor
        torch.manual_seed(seed)
        np.random.seed(seed)
        fe = CustomFeatureExtractor("mobilenet_v2", ["features.4", "features.7", "features.10"], DEV, frozen=True)
        self.m = PatchCore(fe, apply_quantization=self.pq)
        self.m.train()
        with torch.no_grad():
            e = torch.cat([self.m(x.to(DEV)) for x in batches(train, self.tf, 16)])
            self.m.coreset_extractor.k = min(10_000, len(e) - 1)
            bank = self.m.coreset_extractor.extract_coreset(e).float().contiguous()
            if self.pq:
                self.m.product_quantizer.fit(bank.cpu().numpy())
                bank = self.m.product_quantizer.encode(bank)
        self.m.memory_bank = bank.to(DEV)
        self.m.eval()

    @torch.no_grad()
    def predict(self, paths):
        s, m = [], []
        for x in batches(paths, self.tf, 2 if self.pq else 8):
            a, sc = self.m(x.to(DEV))
            s.append(sc.reshape(-1).float().cpu())
            m.append(a.reshape(-1, *a.shape[-2:]).float().cpu())
        return torch.cat(s).numpy(), torch.cat(m)

    def memory(self):
        net = self.m.feature_extractor.model
        b = self.m.memory_bank
        c, st = int(b.numel() * 4), f"fp32 coreset {tuple(b.shape)}"
        if self.pq:
            q = self.m.product_quantizer.quantizer
            c = int(b.shape[0] * q.sa_code_size() + 2 ** q.pq.nbits * q.d * 4)
            st = f"PQ codes {b.shape[0]}x{q.sa_code_size()} B + codebooks (m={q.pq.M}, b={q.pq.nbits}, d={q.d})"
        return {"shared_bytes": module_bytes(net), "shared_params": module_params(net), "class_bytes": c, "class_state": st}


class PatchCoreLite(PatchCoreEdge):
    """PatchCore-Lite exactly as released: the coarse search is an L2 distance between raw PQ code indices."""

    name = "patchcore_lite_official"
    pq = True


class PatchCoreLitePaper(PatchCoreLite):
    """PatchCore-Lite as the paper's equations describe it: coarse search on distances between codebook centroids."""

    name = "patchcore_lite_paper"
    deviations = RESCALE + ("coarse search uses distances to decoded centroids (paper, Sec. III-C2) instead of raw code indices; fine search unchanged",)

    def fit(self, train, seed=0):
        super().fit(train, seed)
        pq = self.m.product_quantizer
        dec = pq.decode(self.m.memory_bank).to(DEV)

        def search(embedding, n_neighbors):
            s, loc = [], []
            for e in embedding.float().split(1024):
                qe = pq.decode(pq.encode(e.contiguous())).to(DEV)
                cand = torch.cdist(qe, dec).topk(min(1000, len(dec)), largest=False, dim=1).indices
                v, i = torch.cdist(e, dec).gather(1, cand).topk(n_neighbors, largest=False, dim=1)
                s.append(v)
                loc.append(cand.gather(1, i))
            return torch.cat(s), torch.cat(loc)

        self.m.nearest_neighbors_quantized = search


class PadimEdge(_Edge):
    """PaDiM-Edge: layers 7,10,13 (224-d), full covariance per position."""

    name = "padim_edge"
    lite = False

    def fit(self, train, seed=0):
        import random
        from moviad.models.padim.padim import Padim
        from moviad.models.padim.padim_lite import PadimLite
        random.seed(seed)
        self.m = (PadimLite if self.lite else Padim)("mobilenet_v2", (7, 10, 13), DEV)
        self.m.train()
        out = {k: [] for k in self.m.layers_idxs}
        for x in batches(train, self.tf, 16):
            for k, o in self.m(x.to(DEV)).items():
                out[k].extend(o)
        e = self.m.raw_feature_maps_to_embeddings(out)
        if self.lite:
            self.m.fit_diagonal_gaussian(e)
        else:
            self.m.fit_multivariate_gaussian(e, update_params=True)
        self.m.eval()

    def predict(self, paths):
        s, m = [], []
        for x in batches(paths, self.tf, 32):
            a, sc = self.m(x.to(DEV))
            s.append(sc.reshape(-1).float())
            m.append(a.reshape(-1, *a.shape[-2:]).float())
        return torch.cat(s).numpy(), torch.cat(m)

    def memory(self):
        net = self.m.backbone_model.model
        cov = self.m.diagonal_gauss_cov if self.lite else self.m.gauss_cov
        return {"shared_bytes": module_bytes(net), "shared_params": module_params(net), "class_bytes": int((self.m.gauss_mean.size + cov.size) * 4),
                "class_state": f"fp32 mean {self.m.gauss_mean.shape} + cov {cov.shape}"}


class PadimLiteM(PadimEdge):
    """PaDiM-Lite: same features, diagonal covariance."""

    name = "padim_lite"
    lite = True


class TinyGLASS(Method):
    """ETH-PBL/TinyGLASS, ResNet-18, 256 px, 150 epochs, LAST epoch."""

    name = "tinyglass"
    tier = "B"
    needs_training = True
    released = False
    deviations = ("the released trainer keeps the epoch with the best image AUROC on the TEST set (glass.py:384); here training never sees test data and "
                  "the last epoch is used",
                  "full mode resizes to 256x256; the released code resizes the short side and centre-crops (extra 329/288 zoom for toothbrush and wood)")

    def _tf(self):
        from torchvision import transforms as T
        norm = [T.ToTensor(), T.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])]
        if self.frame == "native":                                    # the released test transform (MVTec images are square)
            z = round(256 * 329 / 288) if self.cfg.get("cls") in ("toothbrush", "wood") else 256
            self.crop = 256 / z
            return T.Compose([T.Resize(z), T.CenterCrop(256), *norm])
        return T.Compose([T.Resize((256, 256)), *norm])

    def fit(self, train, seed=0):
        sys.path.insert(0, str(THIRD / "TinyGLASS"))
        if not hasattr(np, "sctypes"):                                 # imgaug still reads this table, removed in NumPy 2
            np.sctypes = {"float": [np.float16, np.float32, np.float64], "int": [np.int8, np.int16, np.int32, np.int64],
                          "uint": [np.uint8, np.uint16, np.uint32, np.uint64]}
        import backbones
        import glass
        bb = backbones.load("resnet18")
        bb.name, bb.seed = "resnet18", None
        g = glass.GLASS(DEV)
        g.load(backbone=bb, layers_to_extract_from=["layer2", "layer3"], device=DEV, input_shape=(3, 256, 256), pretrain_embed_dimension=384,
               target_embed_dimension=384, patchsize=3, meta_epochs=150, eval_epochs=5, dsc_layers=2, dsc_hidden=512, pre_proj=1, mining=1,
               noise=0.015, radius=0.75, p=0.5, step=20, limit=392)
        self.g = g.to(DEV)
        self.tf = self._tf()
        if self.released:
            f = sorted(x for x in WEIGHTS.glob("hf/hub/models--pietrobonazzi--TinyGLASS/snapshots/*/**/ckpt_best*.pth") if x.parent.name.endswith(self.cfg["cls"]))
            assert f, "no released checkpoint for this class"
            g.discriminator.load_state_dict(torch.load(f[0], map_location=DEV, weights_only=True)["discriminator"])
            return
        import utils
        from datasets import mvtec
        utils.fix_seeds(seed, DEV)
        tr = [["c", "good", str(p), None] for p in train]

        class DS(mvtec.MVTecDataset):
            def get_image_data(self):
                return {"c": {"good": [t[2] for t in tr]}}, tr

        size = 256 if self.frame == "native" else [256, 256]
        ds = DS("", str(DTD), classname=self.cfg.get("cls", "c") if self.frame == "native" else "c", resize=size, imagesize=256, distribution=2, mean=0.5,
                std=0.1, fg=0, rand_aug=1, batch_size=8)
        assert ds.anomaly_source_paths, "DTD textures missing"
        dl = torch.utils.data.DataLoader(ds, batch_size=8, shuffle=True, num_workers=0 if os.name == "nt" else min(8, os.cpu_count()))
        g.distribution = g.svd = 0                                    # what trainer() sets for --distribution 2
        g.logger = SimpleNamespace(logger=SimpleNamespace(add_scalar=lambda *a: None), g_iter=0, step=lambda: None)
        bar = SimpleNamespace(set_description_str=lambda s: None)
        self.global_step = 2 if self.smoke else 150                   # epochs
        for ep in range(self.global_step):
            g.forward_modules.eval()
            with torch.no_grad():
                g.c = sum(g._embed(d["image"].float().to(DEV)).permute(0, 2, 3, 1).reshape(-1, 128).mean(0) for d in dl) / len(dl)
            t0 = time.perf_counter()
            g._train_discriminator(dl, ep, bar, "")
        self.est_full_train_min = (time.perf_counter() - t0) * 2 * 150 / 60        # two passes over the data per epoch

    def predict(self, paths):
        s, m = [], []
        for x in batches(paths, self.tf, 8):
            a, b = self.g._predict(x)
            s += [float(v) for v in a]
            m += [torch.as_tensor(np.asarray(v)).float() for v in b]
        return np.array(s), torch.stack(m)

    def memory(self):
        r = self.g.resNet18
        return {"shared_bytes": module_bytes(r), "shared_params": module_params(r), "class_bytes": module_bytes(self.g.discriminator),
                "class_state": "fp32 discriminator"}


class TinyGLASSReleased(TinyGLASS):
    """Only to check our wrapper against the README. NOT valid for comparison: those checkpoints were selected on the test set."""

    name = "tinyglass_released_ckpt"
    released = True
    needs_training = False
