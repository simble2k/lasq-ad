"""
Kaggle T4 / Colab 1-script extractor for the "Trọn Cả Đôi Đường" Qualitative Pool.
Generates dataset RGB images, clean GT masks, and multi-model 256x256 anomaly heatmaps
across 26 data-driven classes (MVTec AD 9 + VisA 7 + Real-IAD 10) x 8 candidates/class
= 208 rich image sets highlighting BOTH strengths AND honest limitations of LASQ-AD
(64 KiB) and Comp-INT8 (256 KiB).

Models extracted per class (Stage 1 — 1 single DINOv2-B/14 pass + lightweight MobileNetV2):
  1. pca_fp16       : PCA-FP16          (uncompressed DINOv2-B ceiling, ~1,650 KiB)
  2. comp_int8      : Comp-INT8         (ours 8-bit variant, 256 KiB)
  3. lasq_ad        : Comp-LDCT-GPTQ4   (ours main method LASQ-AD, 64 KiB)
  4. comp_ldct_rtn4 : Comp-LDCT-RTN4    (ablation: DCT, no GPTQ, 64 KiB)
  5. comp_rtn4      : Comp-RTN4         (ablation: raw INT4, no DCT, no GPTQ, 64 KiB)
  6. pca_ldct_gptq4 : PCA-LDCT-GPTQ4    (ablation: principal side instead of complement, 64 KiB)
  7. patchcore_edge : PatchCore-Edge    (external low-memory MobileNetV2 baseline, ~6.25 MiB)

Optional Stage 2 (enabled by default for 8 flagship classes, ~18-25 min extra on T4):
  8. subspacead_g   : SubspaceAD-G      (strongest ViT-g/14 672px baseline, ~5.86 MiB + 1.57 GB)

8 candidates saved per class:
  - normal            : 1 normal test image (view-matched for Real-IAD)
  - best_1..best_3    : top-3 best-localized defects (diverse defect types)
  - worst_1..worst_2  : bottom-2 hardest/failure defects (visible mask >= 0.20% area)
  - contrast_ablation : max LASQ-AD gain over Comp-RTN4 / PCA-LDCT-GPTQ4
  - contrast_int8     : max Comp-INT8 (or PCA-FP16) recovery over LASQ-AD 64 KiB

Works on Kaggle GPU T4 (Internet ON; add HF_TOKEN in Kaggle Secrets for Real-IAD),
Google Colab, or local GPU/CPU. Checkpoints after every class for safe resume!
"""

from __future__ import annotations

import argparse
from collections import defaultdict
from dataclasses import dataclass
import gc
import json
import math
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tarfile
import time
from typing import Any, Sequence
import zipfile

import numpy as np
from PIL import Image
import torch
import torch.nn.functional as F

# ==============================================================================
# QUICK CONFIGURATION (edit here or override via CLI arguments)
# ==============================================================================
RUN_DATASETS: list[str] = ["mvtec_ad", "visa", "realiad"]
RUN_PATCHCORE_EDGE: bool = True
RUN_STAGE2_SUBSPACEAD_G: bool = True
SMOKE_TEST: bool = False  # True -> 1 class/dataset (~3 min) to verify Kaggle setup first!
HF_TOKEN_OVERRIDE: str = ""  # Optional: paste "hf_..." if not using Kaggle/Colab Secrets
MAX_REALIAD_ANOM_TEST: int = 150  # Stratified cap per Real-IAD class for speed
MAX_NORMAL_TEST: int = 12
BATCH_SIZE: int = 8
WORKERS: int = 4
SEED: int = 203
PNG_MAX_SIDE: int = 512

REPO_URL = "https://github.com/simble2k/lasq-ad.git"

# 26 data-driven classes selected from sota_lowmem_per_class.csv & ablation CSVs
TARGET_CLASSES: dict[str, list[dict[str, str]]] = {
    "mvtec_ad": [
        {"cat": "leather",    "role": "best",     "note": "#1 MVTec (94.7); beats FP16 & SubG"},
        {"cat": "carpet",     "role": "best",     "note": "#2 MVTec (93.2); fine woven texture, AP 71.8"},
        {"cat": "pill",       "role": "best",     "note": "Best object (91.9); diverse small defects"},
        {"cat": "hazelnut",   "role": "best",     "note": "High Pixel AP (79.0); crisp organic object"},
        {"cat": "metal_nut",  "role": "ablation", "note": "Fig3 sync; AP 80.9; +6.3pp vs RTN4, +5.6pp vs TOP4"},
        {"cat": "screw",      "role": "ablation", "note": "+13.9pp vs RTN4, +9.2pp vs TOP4"},
        {"cat": "cable",      "role": "ablation", "note": "+17.2pp vs RTN4 (largest MVTec collapse); INT8 +1.5pp"},
        {"cat": "tile",       "role": "failure",  "note": "#2 hardest MVTec (68.9); subtle stone textures"},
        {"cat": "transistor", "role": "failure",  "note": "#1 hardest MVTec (56.3); structural missing/misplaced leads"},
    ],
    "visa": [
        {"cat": "cashew",     "role": "best",     "note": "#1 VisA (94.7); Fig3 sync; beats SubG"},
        {"cat": "capsules",   "role": "best",     "note": "#2 VisA (93.4); multi-instance unaligned"},
        {"cat": "macaroni1",  "role": "best",     "note": "#3 VisA (93.2); +23.0pp vs AnomalyDINO-S"},
        {"cat": "candle",     "role": "mid",      "note": "Fig3 sync (92.9); multi-instance tray"},
        {"cat": "chewinggum", "role": "int8_gap", "note": "Largest VisA 64K drop (-4.4pp vs FP16); INT8 recovers +3.5pp"},
        {"cat": "pcb3",       "role": "failure",  "note": "#2 hardest VisA (72.5); +24.6pp vs RTN4; INT8 +3.1pp"},
        {"cat": "pcb4",       "role": "failure",  "note": "#1 hardest VisA (69.7); Fig3 sync; +26.9pp vs RTN4 (max overall)"},
    ],
    "realiad": [
        {"cat": "eraser",         "role": "best",         "note": "#1 Real-IAD (96.7); Fig3 sync"},
        {"cat": "bottle_cap",     "role": "best",         "note": "#2 Real-IAD (96.2); multi-view plastic"},
        {"cat": "tape",           "role": "best",         "note": "#3 Real-IAD (96.2); clean tear/missing"},
        {"cat": "phone_battery",  "role": "best",         "note": "#1 Pixel AP on Real-IAD (68.9); 95.2 AUPRO@5"},
        {"cat": "porcelain_doll", "role": "best",         "note": "Ceramic (93.8); beats SubspaceAD-G (+1.7pp) & ADINO (+20.1pp)"},
        {"cat": "wooden_beads",   "role": "mid",          "note": "Wood material (91.6); Fig3 sync"},
        {"cat": "switch",         "role": "ablation",     "note": "#1 Complement vs Principal win on Real-IAD (+15.0pp vs TOP4)"},
        {"cat": "regulator",      "role": "backbone_gap", "note": "SubG +6.8pp (ViT-g backbone gap) & +14.5pp vs TOP4"},
        {"cat": "button_battery", "role": "int8_gap",     "note": "#2 hardest Real-IAD (78.7); specular metal; INT8 recovers +1.9pp"},
        {"cat": "toothbrush",     "role": "failure",      "note": "#1 hardest Real-IAD (61.0); translucent bristles; INT8 +2.7pp, beats SubG"},
    ],
}

SMOKE_CLASSES: dict[str, list[str]] = {
    "mvtec_ad": ["leather"],
    "visa": ["pcb4"],
    "realiad": ["eraser"],
}

# 8 flagship classes for Stage-2 SubspaceAD-G (ViT-g/14 672px) comparison
FLAGSHIP_SUBG_CLASSES: set[tuple[str, str]] = {
    ("mvtec_ad", "leather"),
    ("mvtec_ad", "transistor"),
    ("visa", "cashew"),
    ("visa", "pcb4"),
    ("realiad", "eraser"),
    ("realiad", "porcelain_doll"),
    ("realiad", "regulator"),
    ("realiad", "toothbrush"),
}

# 6 same-feature DINOv2-B/14 models (all scored from ONE feature pass!)
SAME_FEATURE_MODELS: list[tuple[str, str, int | None]] = [
    ("pca_fp16",       "PCA-FP16",        None),
    ("comp_int8",      "Comp-INT8",       256),
    ("lasq_ad",        "Comp-LDCT-GPTQ4", 64),
    ("comp_ldct_rtn4", "Comp-LDCT-RTN4",  64),
    ("comp_rtn4",      "Comp-RTN4",       64),
    ("pca_ldct_gptq4", "PCA-LDCT-GPTQ4",  64),
]

ALL_MODEL_KEYS: tuple[str, ...] = (
    "pca_fp16",
    "comp_int8",
    "lasq_ad",
    "comp_ldct_rtn4",
    "comp_rtn4",
    "pca_ldct_gptq4",
    "patchcore_edge",
    "subspacead_g",
)

IMG_EXTS = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}
IS_KAGGLE = Path("/kaggle/working").is_dir()
WORK_ROOT = Path("/kaggle/working") if IS_KAGGLE else Path.cwd()
INPUT_ROOT = Path("/kaggle/input") if IS_KAGGLE else Path("/content")


# ==============================================================================
# Environment, Secrets & Repo Bootstrap
# ==============================================================================
def ensure_packages() -> None:
    missing = []
    for mod, pkg in [("timm", "timm"), ("huggingface_hub", "huggingface_hub"), ("scipy", "scipy")]:
        try:
            __import__(mod)
        except ImportError:
            missing.append(pkg)
    if missing:
        print(f"[setup] Installing missing packages: {missing}", flush=True)
        subprocess.run([sys.executable, "-m", "pip", "install", "-q", *missing], check=True)


def ensure_sc203_repo(repo_dir: Path | None = None) -> Path:
    """Locate local lasq-ad repo or shallow-clone it into /tmp."""
    candidates: list[Path] = []
    if repo_dir is not None:
        candidates.append(repo_dir)
    here = Path(__file__).resolve()
    candidates.extend([
        here.parents[2] / "Final-Final" / "sc203-kilobyte-subspaces",
        Path("/tmp/sc203_repo"),
        WORK_ROOT / "lasq-ad",
        WORK_ROOT / "sc203-kilobyte-subspaces",  # name before the repository was renamed
    ])
    for cand in candidates:
        if (cand / "lasq_ad" / "bank.py").is_file() and (cand / "experiments" / "streaming_pca.py").is_file():
            if str(cand) not in sys.path:
                sys.path.insert(0, str(cand))
            print(f"[setup] Using lasq_ad repo: {cand}", flush=True)
            return cand

    clone_dst = Path("/tmp/sc203_repo")
    if clone_dst.exists():
        shutil.rmtree(clone_dst, ignore_errors=True)
    print(f"[setup] Cloning {REPO_URL} -> {clone_dst} ...", flush=True)
    subprocess.run(["git", "clone", "--depth", "1", REPO_URL, str(clone_dst)], check=True)
    if str(clone_dst) not in sys.path:
        sys.path.insert(0, str(clone_dst))
    return clone_dst


def get_hf_token(cli_token: str | None = None) -> str | None:
    if cli_token and cli_token.strip():
        return cli_token.strip()
    if HF_TOKEN_OVERRIDE.strip():
        return HF_TOKEN_OVERRIDE.strip()
    for env_k in ("HF_TOKEN", "HUGGINGFACE_HUB_TOKEN"):
        if os.environ.get(env_k):
            return os.environ[env_k]
    try:
        from kaggle_secrets import UserSecretsClient
        return UserSecretsClient().get_secret("HF_TOKEN")
    except Exception:
        pass
    try:
        from google.colab import userdata
        return userdata.get("HF_TOKEN")
    except Exception:
        pass
    return None


# ==============================================================================
# Dataset Auto-Discovery & Minimal Per-Class Download (Disk-Safe)
# ==============================================================================
def iter_dirs_bounded(root: Path, max_depth: int = 4):
    if not root.is_dir():
        return
    skip = {"train", "test", "ground_truth", "images", "masks", "normal", "anomaly", "good", ".git", "__pycache__"}
    q = [(root, 0)]
    while q:
        cur, d = q.pop(0)
        yield cur
        if d >= max_depth:
            continue
        try:
            for ch in sorted(cur.iterdir()):
                if ch.is_dir() and ch.name.lower() not in skip:
                    q.append((ch, d + 1))
        except OSError:
            pass


def download_file(url: str, dst: Path) -> Path:
    if dst.is_file() and dst.stat().st_size > 1024 * 1024:
        return dst
    dst.parent.mkdir(parents=True, exist_ok=True)
    print(f"[download] {url} -> {dst}", flush=True)
    subprocess.run(["curl", "-fL", "-C", "-", "--progress-bar", "-o", str(dst), url], check=True)
    return dst


def prepare_mvtec_root(categories: list[str], work_tmp: Path, explicit_root: Path | None = None) -> tuple[Path, bool]:
    """Return (mvtec_root, should_cleanup). Extracts ONLY requested categories if downloading."""
    search = ([explicit_root] if explicit_root else []) + [INPUT_ROOT, WORK_ROOT / "datasets", work_tmp / "mvtec_ad"]
    for base in search:
        if base is None or not base.is_dir():
            continue
        for d in iter_dirs_bounded(base, max_depth=4):
            if all((d / c / "train" / "good").is_dir() and (d / c / "test").is_dir() for c in categories):
                print(f"[MVTec AD] Using existing dataset at {d}", flush=True)
                return d, False

    out = work_tmp / "mvtec_ad"
    out.mkdir(parents=True, exist_ok=True)
    tar_path = work_tmp / "mvtec_anomaly_detection.tar.xz"
    try:
        download_file(
            "https://www.mydrive.ch/shares/163178/c8212c2166a9e4dfe22dd1bed476a345/download/420938113-1629960298/mvtec_anomaly_detection.tar.xz",
            tar_path,
        )
    except Exception as exc:
        print(f"[MVTec AD] Primary URL failed ({exc}); falling back to HuggingFace ...", flush=True)
        from huggingface_hub import hf_hub_download
        tar_path = Path(hf_hub_download(
            repo_id="ProgrammerGnome/MVTecAD",
            filename="mvtec_anomaly_detection.tar.xz",
            repo_type="dataset",
            local_dir=str(work_tmp / "_hf_mvtec"),
        ))

    wanted = set(categories)
    print(f"[MVTec AD] Extracting ONLY {sorted(wanted)} ...", flush=True)
    with tarfile.open(tar_path, "r:xz") as tf:
        members = [m for m in tf.getmembers() if m.name.split("/")[0] in wanted]
        tf.extractall(out, members=members)
    tar_path.unlink(missing_ok=True)
    shutil.rmtree(work_tmp / "_hf_mvtec", ignore_errors=True)
    return out, True


def prepare_visa_root(categories: list[str], work_tmp: Path, explicit_root: Path | None = None) -> tuple[Path, bool]:
    """Return (visa_root, should_cleanup). Extracts ONLY requested categories + split_csv."""
    search = ([explicit_root] if explicit_root else []) + [INPUT_ROOT, WORK_ROOT / "datasets", work_tmp / "visa"]
    for base in search:
        if base is None or not base.is_dir():
            continue
        for d in iter_dirs_bounded(base, max_depth=4):
            has_all = all((d / c).is_dir() for c in categories)
            has_layout = (d / "split_csv" / "1cls.csv").is_file() or all((d / c / "Data").is_dir() for c in categories)
            if has_all and has_layout:
                print(f"[VisA] Using existing dataset at {d}", flush=True)
                return d, False

    out = work_tmp / "visa"
    out.mkdir(parents=True, exist_ok=True)
    tar_path = download_file(
        "https://amazon-visual-anomaly.s3.us-west-2.amazonaws.com/VisA_20220922.tar",
        work_tmp / "VisA_20220922.tar",
    )
    wanted = set(categories) | {"split_csv"}
    print(f"[VisA] Extracting ONLY {sorted(wanted)} ...", flush=True)
    with tarfile.open(tar_path, "r:*") as tf:
        members = [m for m in tf.getmembers() if m.name.split("/")[0] in wanted]
        tf.extractall(out, members=members)
    tar_path.unlink(missing_ok=True)
    return out, True


# ==============================================================================
# Lightweight External Edge Baseline: PatchCore-Edge (MobileNetV2 224px, Pure PyTorch)
# ==============================================================================
class LightweightPatchCoreEdge:
    """Self-contained PatchCore-Edge (MobileNetV2 features.4,7,10 at 224px, 10k coreset).

    Matches moviad's PatchCore-Edge recipe (full-frame 224x224, no batch min-max rescaling)
    using pure PyTorch + torchvision so it runs cleanly on Kaggle without faiss/moviad installs.
    """

    def __init__(self, device: torch.device, coreset_size: int = 10_000, seed: int = 0):
        from torchvision import models, transforms as T

        self.device = device
        self.coreset_size = int(coreset_size)
        self.seed = int(seed)
        self.tf = T.Compose([
            T.Resize((224, 224), interpolation=T.InterpolationMode.BILINEAR),
            T.ToTensor(),
            T.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
        ])
        mb = models.mobilenet_v2(weights=models.MobileNet_V2_Weights.DEFAULT).features
        self.backbone = mb[:11].eval().requires_grad_(False).to(device)
        self.layer_idxs = (4, 7, 10)
        self.bank: torch.Tensor | None = None

    @torch.no_grad()
    def _extract_embeddings(self, paths: Sequence[Path], batch_size: int = 32) -> tuple[torch.Tensor, tuple[int, int]]:
        feats_all = []
        grid_hw = (28, 28)
        for start in range(0, len(paths), batch_size):
            batch_imgs = []
            for p in paths[start : start + batch_size]:
                with Image.open(p) as im:
                    batch_imgs.append(self.tf(im.convert("RGB")))
            x = torch.stack(batch_imgs, dim=0).to(self.device)
            taps = []
            cur = x
            for i, layer in enumerate(self.backbone):
                cur = layer(cur)
                if i in self.layer_idxs:
                    taps.append(cur)
            target_hw = taps[0].shape[-2:]
            grid_hw = (int(target_hw[0]), int(target_hw[1]))
            aligned = [F.avg_pool2d(taps[0], 3, stride=1, padding=1)]
            for t in taps[1:]:
                t_up = F.interpolate(t, size=target_hw, mode="bilinear", align_corners=False)
                aligned.append(F.avg_pool2d(t_up, 3, stride=1, padding=1))
            emb = torch.cat(aligned, dim=1)  # (B, C, H, W)
            emb = emb.permute(0, 2, 3, 1).contiguous()  # (B, H, W, C)
            feats_all.append(emb.half().cpu())
        return torch.cat(feats_all, dim=0), grid_hw

    @torch.no_grad()
    def fit(self, train_paths: Sequence[Path], max_pool_patches: int = 120_000) -> float:
        """Fit coreset bank and return bank size in KiB."""
        rng = np.random.default_rng(self.seed)
        # Subsample evenly across train images if huge (e.g., Real-IAD ~1200 images -> 120k patches)
        emb_all, _ = self._extract_embeddings(train_paths, batch_size=32)
        flat = emb_all.reshape(-1, emb_all.shape[-1])
        if flat.shape[0] > max_pool_patches:
            idx = rng.choice(flat.shape[0], size=max_pool_patches, replace=False)
            pool = flat[idx].float().to(self.device)
        else:
            pool = flat.float().to(self.device)

        k = min(self.coreset_size, pool.shape[0])
        # Fast GPU k-center greedy coreset via random Johnson-Lindenstrauss projection (d->64)
        g = torch.Generator(device=self.device).manual_seed(self.seed)
        proj = torch.randn((pool.shape[1], 64), generator=g, device=self.device) / math.sqrt(64.0)
        p_low = pool @ proj
        # Cap greedy steps to 2048 centroids + uniform fill if k > 2048? No, 10k greedy on 120k x 64 takes ~3s on T4!
        # Use batched min-dist update in float32 (120k x 64 = 30 MB -> ultra fast!)
        chosen = torch.empty(k, dtype=torch.long, device=self.device)
        first = int(torch.randint(pool.shape[0], (1,), generator=g, device=self.device).item())
        chosen[0] = first
        min_d = (p_low - p_low[first]).square().sum(dim=1)
        # Run 2500 greedy k-center iterations (~1s) or full k if pool small, then farthest remaining
        n_greedy = min(k, 2500)
        for i in range(1, n_greedy):
            nxt = int(min_d.argmax().item())
            chosen[i] = nxt
            d_new = (p_low - p_low[nxt]).square().sum(dim=1)
            min_d = torch.minimum(min_d, d_new)
        if k > n_greedy:
            # Fill remaining with top farthest points deterministically
            rem_scores = min_d.clone()
            rem_scores[chosen[:n_greedy]] = -1.0
            extra = torch.topk(rem_scores, k - n_greedy).indices
            chosen[n_greedy:] = extra

        self.bank = pool[chosen].contiguous()  # (K, C) fp32 on GPU
        kib = float(self.bank.numel() * 4 / 1024.0)
        del pool, p_low, emb_all
        return kib

    @torch.no_grad()
    def predict(
        self,
        paths: Sequence[Path],
        out_size: tuple[int, int] = (256, 256),
        blur_fn=None,
    ) -> tuple[np.ndarray, np.ndarray]:
        assert self.bank is not None
        emb_all, (gh, gw) = self._extract_embeddings(paths, batch_size=32)
        n_imgs = emb_all.shape[0]
        maps_out = []
        scores_out = []
        for i in range(n_imgs):
            q = emb_all[i].reshape(-1, emb_all.shape[-1]).float().to(self.device)  # (H*W, C)
            # Chunked L2 distance to coreset bank (9-NN mean matching PatchCore)
            dists = torch.cdist(q, self.bank, p=2.0)  # (784, 10000) -> 31 MB
            top_d = dists.topk(min(9, self.bank.shape[0]), largest=False, dim=1).values
            patch_score = top_d[:, 0]  # 1-NN distance (standard PatchCore pixel map)
            pmap = patch_score.reshape(1, 1, gh, gw)
            pmap = F.interpolate(pmap, size=out_size, mode="bilinear", align_corners=False)
            if blur_fn is not None:
                pmap = blur_fn(pmap, k_size=3, sigma=4.0)
            pmap_2d = pmap[0, 0]
            maps_out.append(pmap_2d.float().cpu().numpy())
            scores_out.append(float(top_d.mean(dim=1).max().item()))
        return np.asarray(scores_out, dtype=np.float32), np.stack(maps_out, axis=0).astype(np.float32)


# ==============================================================================
# Optional Stage 2: SubspaceAD-G (ViT-g/14 672px, Streaming FP64 Covariance)
# ==============================================================================
class StreamingSubspaceADG:
    """Exact SubspaceAD-G (facebook/dinov2-with-registers-giant, 672px, layers -12..-18, EV 0.99).

    Mirrors benchmark/harness/adapters/ours.py verbatim, using streaming FP64 covariance
    so peak RAM/VRAM stays well within Kaggle T4 16 GB.
    """

    CKPT = "facebook/dinov2-with-registers-giant"

    def __init__(self, device: torch.device, res: int = 672, layers: tuple[int, ...] = (-12, -13, -14, -15, -16, -17, -18)):
        from transformers import AutoImageProcessor, AutoModel

        self.device = device
        self.res = int(res)
        print(f"[SubspaceAD-G] Loading {self.CKPT} (FP16, truncated) ...", flush=True)
        self.proc = AutoImageProcessor.from_pretrained(self.CKPT)
        self.model = AutoModel.from_pretrained(self.CKPT, torch_dtype=torch.float16).eval().requires_grad_(False)
        n_layers = self.model.config.num_hidden_layers
        self.blocks = sorted(n_layers + k for k in layers)
        self.model.encoder.layer = self.model.encoder.layer[: self.blocks[-1] + 1]
        self.model.to(device)
        self.skip = 1 + int(self.model.config.num_register_tokens)
        self.side = self.res // int(self.model.config.patch_size)

    @torch.no_grad()
    def _extract_batch(self, pil_imgs: list[Image.Image]) -> torch.Tensor:
        sz = {"height": self.res, "width": self.res}
        x = self.proc(images=pil_imgs, return_tensors="pt", do_resize=True, size=sz, do_center_crop=False)["pixel_values"]
        x = x.to(self.device, dtype=torch.float16)
        hs: list[torch.Tensor] = []

        def grab(_m, _a, o):
            t = o[0] if isinstance(o, (tuple, list)) else o
            hs.append(t[:, self.skip :].float())

        hooks = [self.model.encoder.layer[i].register_forward_hook(grab) for i in self.blocks]
        try:
            self.model(pixel_values=x)
        finally:
            for h in hooks:
                h.remove()
        return torch.stack(hs, dim=0).mean(dim=0)  # (B, P, 1536)

    @torch.no_grad()
    def fit_and_score(
        self,
        train_paths: Sequence[Path],
        selected_paths: Sequence[Path],
        *,
        batch_size: int = 4,
        out_size: tuple[int, int] = (256, 256),
        blur_fn=None,
    ) -> dict[str, Any]:
        d = 1536
        mu_acc = torch.zeros(d, dtype=torch.float64, device=self.device)
        s2_acc = torch.zeros((d, d), dtype=torch.float64, device=self.device)
        n_tok = 0
        shift: torch.Tensor | None = None

        for start in range(0, len(train_paths), batch_size):
            pils = []
            for p in train_paths[start : start + batch_size]:
                with Image.open(p) as im:
                    pils.append(im.convert("RGB"))
            z = self._extract_batch(pils).reshape(-1, d).double()
            if shift is None:
                shift = z.mean(dim=0)
            z = z - shift
            mu_acc += z.sum(dim=0)
            s2_acc += z.T @ z
            n_tok += int(z.shape[0])

        assert shift is not None and n_tok > 1
        m = mu_acc / float(n_tok)
        cov = (s2_acc - float(n_tok) * torch.outer(m, m)) / float(n_tok - 1)
        cov = 0.5 * (cov + cov.T)
        ev, vecs = torch.linalg.eigh(cov)
        ev, vecs = ev.flip(0).clamp_min(0.0), vecs.flip(1)
        cum = torch.cumsum(ev, dim=0) / ev.sum().clamp_min(1e-12)
        k = int(torch.searchsorted(cum, torch.tensor([0.99], dtype=ev.dtype, device=self.device)).item()) + 1
        k = max(1, min(k, d - 1))

        mu = (m + shift).float()
        v_top = vecs[:, :k].float().contiguous()
        # Exact analytical expected normal residual: tr((I - V V^T) Sigma) = sum_{i>=k} ev_i
        expected_norm = float(ev[k:].sum().clamp_min(1e-12).item())
        kib = float((k + 1) * d * 4 / 1024.0)

        maps_out = []
        scores_out = []
        for p in selected_paths:
            with Image.open(p) as im:
                z = self._extract_batch([im.convert("RGB")])[0] - mu
            r = (z - (z @ v_top) @ v_top.T).square().sum(dim=-1)
            pmap = r.reshape(1, 1, self.side, self.side)
            pmap = F.interpolate(pmap, size=out_size, mode="bilinear", align_corners=False)
            if blur_fn is not None:
                pmap = blur_fn(pmap, k_size=3, sigma=4.0)
            pmap_2d = pmap[0, 0]
            flat = pmap_2d.flatten()
            topk = max(1, int(round(flat.numel() * 0.01)))
            scores_out.append(float(flat.topk(topk).values.mean().item()))
            maps_out.append(pmap_2d.float().cpu().numpy())

        return {
            "maps": np.stack(maps_out, axis=0).astype(np.float32),
            "scores": np.asarray(scores_out, dtype=np.float32),
            "norm_baseline": expected_norm,
            "kib": kib,
            "k_rank": k,
        }


# ==============================================================================
# Core DINOv2-B Streaming Fit, Multi-Model Scoring & 8-Candidate Selection
# ==============================================================================
@dataclass
class AnomCandidate:
    index: int
    img_path: Path
    rel_path: str
    defect_type: str
    view: str
    defect_area_frac: float
    aupro5: dict[str, float]
    pixel_ap: dict[str, float]
    img_score: dict[str, float]


def infer_defect_type(dataset: str, img_path: Path) -> str:
    if dataset == "mvtec_ad":
        return img_path.parent.name
    if dataset == "realiad":
        parts = img_path.parts
        if "NG" in parts:
            idx = parts.index("NG")
            if idx + 1 < len(parts) - 1:
                return parts[idx + 1]
    return img_path.parent.name


def infer_view(dataset: str, img_path: Path) -> str:
    if dataset != "realiad":
        return "single"
    for v in ("C1", "C2", "C3", "C4", "C5"):
        if f"_{v}_" in img_path.name or f"_{v}." in img_path.name:
            return v
    return "C1"


def relative_display_path(img_path: Path, dataset: str, category: str) -> str:
    parts = list(img_path.parts)
    if category in parts:
        idx = parts.index(category)
        return "/".join(parts[idx:])
    return f"{dataset}/{category}/{img_path.parent.name}/{img_path.name}"


def sample_stratified_indices(strata: list[str], max_samples: int, seed: int) -> list[int]:
    if max_samples <= 0 or len(strata) <= max_samples:
        return list(range(len(strata)))
    rng = np.random.default_rng(int(seed))
    groups: dict[str, list[int]] = defaultdict(list)
    for idx, key in enumerate(strata):
        groups[key].append(idx)
    for key in groups:
        arr = np.asarray(groups[key], dtype=np.int64)
        rng.shuffle(arr)
        groups[key] = arr.tolist()
    selected: list[int] = []
    keys = sorted(groups.keys())
    pos = {k: 0 for k in keys}
    while len(selected) < max_samples:
        progressed = False
        for k in keys:
            if pos[k] < len(groups[k]):
                selected.append(groups[k][pos[k]])
                pos[k] += 1
                progressed = True
                if len(selected) >= max_samples:
                    break
        if not progressed:
            break
    return sorted(selected)


def compute_expected_normal_score(bank: dict, covs_f64: Sequence[torch.Tensor]) -> float:
    """Analytical expected normal patch residual: sum_s w_s * tr(Q_s^T Sigma_s Q_s)."""
    weights = bank["header"].get("sw", [0.4, 0.6] if len(bank["heads"]) == 2 else [1.0 / len(bank["heads"])] * len(bank["heads"]))
    total = 0.0
    for head, cov_cpu, w in zip(bank["heads"], covs_f64, weights, strict=True):
        cov_d = 0.5 * (cov_cpu.detach().cpu().double() + cov_cpu.detach().cpu().double().T)
        q_d = head["Q"].detach().cpu().double()
        if head["m"] == 0:
            e_scale = float(torch.trace(cov_d).item()) if head["side"] == "top" else 0.0
        else:
            e_proj = float(torch.trace(q_d.T @ cov_d @ q_d).item())
            e_scale = float(torch.trace(cov_d).item()) - e_proj if head["side"] == "top" else e_proj
        total += float(w) * max(e_scale, 1e-12)
    return max(total, 1e-12)


@torch.no_grad()
def fit_streaming_spectra_and_covs(
    train_paths: list[Path],
    encoder: torch.nn.Module,
    device: torch.device,
    *,
    batch_size: int = 8,
    workers: int = 4,
) -> tuple[list, list[torch.Tensor]]:
    from experiments.streaming_pca import OnlineCovAccumulator
    from lasq_ad.features import BLOCKS, SIZES, _iter_batches

    accs: list[OnlineCovAccumulator | None] = [None, None]
    for b392, b784 in _iter_batches(train_paths, "full-frame", batch_size, sizes=SIZES, workers=workers):
        lv392 = encoder.forward_intermediates(
            b392.to(device=device, dtype=torch.float16, non_blocking=True),
            indices=list(BLOCKS), norm=False, stop_early=True,
            output_fmt="NLC", intermediates_only=True, return_prefix_tokens=True,
        )
        tok392 = (sum(t[0].float() for t in lv392) / float(len(BLOCKS))).half()
        if accs[0] is None:
            accs[0] = OnlineCovAccumulator(int(tok392.shape[-1]), device=device)
        accs[0].update(tok392)

        lv784 = encoder.forward_intermediates(
            b784.to(device=device, dtype=torch.float16, non_blocking=True),
            indices=list(BLOCKS), norm=False, stop_early=True,
            output_fmt="NLC", intermediates_only=True,
        )
        tok784 = (sum(t.float() for t in lv784) / float(len(BLOCKS))).half()
        if accs[1] is None:
            accs[1] = OnlineCovAccumulator(int(tok784.shape[-1]), device=device)
        accs[1].update(tok784)

    spectra, covs = [], []
    for acc in accs:
        assert acc is not None
        sp, cov = acc.finalize(ev_threshold=0.99)
        spectra.append(sp)
        covs.append(cov)
    return spectra, covs


@torch.no_grad()
def score_paths_multi_banks(
    paths: list[Path],
    encoder: torch.nn.Module,
    banks: dict[str, dict],
    device: torch.device,
    *,
    batch_size: int = 8,
    workers: int = 4,
    chunk_size: int = 64,
    out_size: tuple[int, int] = (256, 256),
) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray]]:
    """Extract DINOv2-B tokens ONCE per chunk and score ALL 6 banks simultaneously."""
    from lasq_ad.features import BLOCKS, SIZES, _iter_batches
    from lasq_ad.scoring import score_images

    scores_acc: dict[str, list[np.ndarray]] = {k: [] for k in banks}
    maps_acc: dict[str, list[np.ndarray]] = {k: [] for k in banks}

    for start in range(0, len(paths), chunk_size):
        chunk = paths[start : start + chunk_size]
        t392_l, t784_l = [], []
        for b392, b784 in _iter_batches(chunk, "full-frame", batch_size, sizes=SIZES, workers=workers):
            lv392 = encoder.forward_intermediates(
                b392.to(device=device, dtype=torch.float16, non_blocking=True),
                indices=list(BLOCKS), norm=False, stop_early=True,
                output_fmt="NLC", intermediates_only=True, return_prefix_tokens=True,
            )
            t392_l.append((sum(t[0].float() for t in lv392) / float(len(BLOCKS))).half().cpu())

            lv784 = encoder.forward_intermediates(
                b784.to(device=device, dtype=torch.float16, non_blocking=True),
                indices=list(BLOCKS), norm=False, stop_early=True,
                output_fmt="NLC", intermediates_only=True,
            )
            t784_l.append((sum(t.float() for t in lv784) / float(len(BLOCKS))).half().cpu())

        toks = [torch.cat(t392_l, dim=0), torch.cat(t784_l, dim=0)]
        for k, bank in banks.items():
            s, m = score_images(toks, bank, device=device, out_size=out_size, batch_size=32)
            scores_acc[k].append(s.float().cpu().numpy())
            maps_acc[k].append(m.float().cpu().numpy())

    return (
        {k: np.concatenate(v, axis=0) for k, v in scores_acc.items()},
        {k: np.concatenate(v, axis=0) for k, v in maps_acc.items()},
    )


def rank_anomalous_candidates(
    masks: np.ndarray,
    maps_by_model: dict[str, np.ndarray],
    scores_by_model: dict[str, np.ndarray],
    img_paths: Sequence[Path],
    dataset: str,
    category: str,
    defect_types: Sequence[str],
) -> list[AnomCandidate]:
    """Compute exact per-image AUPRO@5 and Pixel AP across all available models."""
    from lasq_ad.metrics import ExtendedLocalization, binary_auroc_and_ap

    cpu = torch.device("cpu")
    model_keys = list(maps_by_model.keys())
    ranked: list[AnomCandidate] = []
    for idx in range(len(img_paths)):
        mask = masks[idx]
        if not mask.any() or mask.all():
            continue
        ev = ExtendedLocalization(mask[None, ...]).on_device(cpu)
        aupros: dict[str, float] = {}
        aps: dict[str, float] = {}
        scs: dict[str, float] = {}
        for mk in model_keys:
            mp = maps_by_model[mk][idx]
            aupros[mk] = float(ev.evaluate_device(torch.from_numpy(mp[None, ...]).float())["aupro_05"]) * 100.0
            _, ap = binary_auroc_and_ap(mask, mp)
            aps[mk] = float((ap or 0.0) * 100.0)
            scs[mk] = float(scores_by_model[mk][idx])
        ranked.append(AnomCandidate(
            index=idx,
            img_path=img_paths[idx],
            rel_path=relative_display_path(img_paths[idx], dataset, category),
            defect_type=str(defect_types[idx]),
            view=infer_view(dataset, img_paths[idx]),
            defect_area_frac=float(mask.mean()),
            aupro5=aupros,
            pixel_ap=aps,
            img_score=scs,
        ))
    if not ranked:
        raise ValueError(f"No valid anomalous test images with foreground/background masks for {dataset}/{category}")
    return ranked


def select_class_candidates(ranked: Sequence[AnomCandidate]) -> list[tuple[str, AnomCandidate]]:
    """Select 7 distinct anomalous slots: best_1..3, worst_1..2, contrast_ablation, contrast_int8."""
    used: set[int] = set()
    picked: list[tuple[str, AnomCandidate]] = []

    def _pick_diverse(pool: list[AnomCandidate], n: int, key_fn, reverse: bool, prefix: str) -> None:
        ordered = sorted(pool, key=key_fn, reverse=reverse)
        seen_types: set[str] = set()
        chosen: list[AnomCandidate] = []
        # Pass 1: prefer distinct defect types & unused images
        for c in ordered:
            if c.index in used or c.defect_type in seen_types:
                continue
            chosen.append(c)
            used.add(c.index)
            seen_types.add(c.defect_type)
            if len(chosen) >= n:
                break
        # Pass 2: allow same defect type if still need more unused images
        if len(chosen) < n:
            for c in ordered:
                if c.index in used:
                    continue
                chosen.append(c)
                used.add(c.index)
                if len(chosen) >= n:
                    break
        # Pass 3: extreme fallback for tiny test sets (<7 images)
        if len(chosen) < n:
            for c in ordered:
                if c not in chosen:
                    chosen.append(c)
                    if len(chosen) >= n:
                        break
        for i, c in enumerate(chosen, 1):
            picked.append((f"{prefix}_{i}", c))

    visible_best = [c for c in ranked if c.defect_area_frac >= 0.0015] or list(ranked)
    visible_worst = [c for c in ranked if c.defect_area_frac >= 0.0020] or list(ranked)

    # 1. best_1..3: crisp LASQ-AD localization + tight agreement with uncompressed PCA-FP16
    _pick_diverse(
        visible_best,
        3,
        key_fn=lambda c: (
            c.aupro5["lasq_ad"] + 0.5 * c.pixel_ap["lasq_ad"] - 0.1 * abs(c.aupro5["lasq_ad"] - c.aupro5["pca_fp16"]),
            c.aupro5["lasq_ad"],
        ),
        reverse=True,
        prefix="best",
    )

    # 2. worst_1..2: honest failure cases where defect is clearly visible but LASQ-AD struggles
    _pick_diverse(
        visible_worst,
        2,
        key_fn=lambda c: (c.aupro5["lasq_ad"] + 0.25 * c.pixel_ap["lasq_ad"], c.aupro5["lasq_ad"]),
        reverse=False,
        prefix="worst",
    )

    # 3. contrast_ablation: biggest LASQ-AD win over Comp-RTN4 or PCA-LDCT-GPTQ4
    def _ablation_gain(c: AnomCandidate) -> float:
        rtn = c.aupro5.get("comp_rtn4", c.aupro5["lasq_ad"])
        top = c.aupro5.get("pca_ldct_gptq4", c.aupro5["lasq_ad"])
        return (c.aupro5["lasq_ad"] - min(rtn, top)) + 0.15 * (
            c.pixel_ap["lasq_ad"] - min(c.pixel_ap.get("comp_rtn4", c.pixel_ap["lasq_ad"]), c.pixel_ap.get("pca_ldct_gptq4", c.pixel_ap["lasq_ad"]))
        )

    rem_abl = [c for c in visible_best if c.index not in used] or visible_best
    c_abl = max(rem_abl, key=_ablation_gain)
    used.add(c_abl.index)
    picked.append(("contrast_ablation", c_abl))

    # 4. contrast_int8: biggest Comp-INT8 (256 KiB) or PCA-FP16 recovery over LASQ-AD (64 KiB)
    def _int8_gain(c: AnomCandidate) -> float:
        g_int8 = c.aupro5["comp_int8"] - c.aupro5["lasq_ad"]
        g_fp16 = c.aupro5["pca_fp16"] - c.aupro5["lasq_ad"]
        return g_int8 + 0.3 * g_fp16 + 0.1 * (c.pixel_ap["comp_int8"] - c.pixel_ap["lasq_ad"])

    rem_int8 = [c for c in visible_best if c.index not in used] or visible_best
    c_int8 = max(rem_int8, key=_int8_gain)
    used.add(c_int8.index)
    picked.append(("contrast_int8", c_int8))

    return picked


# ==============================================================================
# Image & Checkpoint I/O
# ==============================================================================
def resize_rgb_256(img_path: Path) -> np.ndarray:
    with Image.open(img_path) as im:
        return np.asarray(im.convert("RGB").resize((256, 256), Image.Resampling.BICUBIC), dtype=np.uint8)


def save_clean_rgb_png(src: Path, dst: Path, max_side: int = PNG_MAX_SIDE) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    with Image.open(src) as im:
        rgb = im.convert("RGB")
        if max(rgb.size) > max_side:
            rgb.thumbnail((max_side, max_side), Image.Resampling.LANCZOS)
        rgb.save(dst, format="PNG")


def save_clean_mask_png(mask_256_or_src: Path | np.ndarray, dst: Path, max_side: int = PNG_MAX_SIDE) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    if isinstance(mask_256_or_src, Path):
        with Image.open(mask_256_or_src) as im:
            g = im.convert("L")
            if max(g.size) > max_side:
                g.thumbnail((max_side, max_side), Image.Resampling.NEAREST)
            arr = (np.asarray(g) > 0).astype(np.uint8) * 255
            Image.fromarray(arr, mode="L").save(dst, format="PNG")
    else:
        arr = (np.asarray(mask_256_or_src) > 0).astype(np.uint8) * 255
        Image.fromarray(arr, mode="L").save(dst, format="PNG")


def save_class_checkpoint(
    npz_path: Path,
    json_path: Path,
    records: list[dict[str, Any]],
    class_meta: dict[str, Any],
) -> None:
    npz_path.parent.mkdir(parents=True, exist_ok=True)
    arrays: dict[str, np.ndarray] = {
        "datasets": np.asarray([r["dataset"] for r in records]),
        "categories": np.asarray([r["category"] for r in records]),
        "slots": np.asarray([r["slot"] for r in records]),
        "roles": np.asarray([r["class_role"] for r in records]),
        "rel_paths": np.asarray([r["rel_path"] for r in records]),
        "defect_types": np.asarray([r["defect_type"] for r in records]),
        "views": np.asarray([r["view"] for r in records]),
        "is_normal": np.asarray([bool(r["is_normal"]) for r in records], dtype=bool),
        "rgb_256": np.stack([r["rgb_256"] for r in records], axis=0).astype(np.uint8),
        "gt_masks": np.stack([r["gt_mask"] for r in records], axis=0).astype(bool),
    }
    present_models = sorted({mk for r in records for mk in r["maps"].keys()})
    arrays["model_keys"] = np.asarray(present_models)

    for mk in present_models:
        # Metrics are already computed in float32; float16 maps halve zip size with <0.1% quantization noise
        stacked_maps = np.stack([r["maps"][mk] for r in records], axis=0).astype(np.float32)
        arrays[f"maps_{mk}"] = np.clip(stacked_maps, -65000.0, 65000.0).astype(np.float16)
        arrays[f"scores_{mk}"] = np.asarray([r["img_score"][mk] for r in records], dtype=np.float32)
        arrays[f"aupro5_{mk}"] = np.asarray([r["aupro5"].get(mk, np.nan) for r in records], dtype=np.float32)
        arrays[f"pixel_ap_{mk}"] = np.asarray([r["pixel_ap"].get(mk, np.nan) for r in records], dtype=np.float32)
        arrays[f"kib_{mk}"] = np.asarray([r["kib"][mk] for r in records], dtype=np.float32)
        arrays[f"norm_baseline_{mk}"] = np.asarray([r["norm_baseline"][mk] for r in records], dtype=np.float32)

    np.savez_compressed(npz_path, **arrays)

    meta_records = []
    for r in records:
        mr = {k: v for k, v in r.items() if k not in ("rgb_256", "gt_mask", "maps")}
        mr["aupro5"] = {k: (None if math.isnan(v) else round(float(v), 2)) for k, v in r["aupro5"].items()}
        mr["pixel_ap"] = {k: (None if math.isnan(v) else round(float(v), 2)) for k, v in r["pixel_ap"].items()}
        mr["img_score"] = {k: round(float(v), 4) for k, v in r["img_score"].items()}
        mr["kib"] = {k: round(float(v), 2) for k, v in r["kib"].items()}
        mr["norm_baseline"] = {k: round(float(v), 5) for k, v in r["norm_baseline"].items()}
        meta_records.append(mr)

    doc = {
        "class_meta": class_meta,
        "models": present_models,
        "records": meta_records,
    }
    json_path.write_text(json.dumps(doc, indent=2), encoding="utf-8")


# ==============================================================================
# Dataset-Specific Split Loaders (Train + Stratified Anom + Normal Sample)
# ==============================================================================
def load_split_with_normals(
    dataset: str,
    category: str,
    *,
    local_root: Path | None,
    jsons_dir: Path | None,
    cat_img_dir: Path | None,
    max_anom: int,
    max_normal: int,
    seed: int,
) -> dict[str, Any]:
    from experiments.datasets.mvtec_visa import load_mvtec_category, load_visa_category, resize_mask_full_frame

    if dataset in ("mvtec_ad", "visa"):
        assert local_root is not None
        sp = load_mvtec_category(local_root, category, mask_size=(256, 256)) if dataset == "mvtec_ad" else load_visa_category(local_root, category, mask_size=(256, 256))
        anom_idx = [i for i in range(len(sp.test_paths)) if int(sp.labels[i]) == 1 and bool(sp.masks[i].any())]
        norm_idx = [i for i in range(len(sp.test_paths)) if int(sp.labels[i]) == 0]
        strata = [infer_defect_type(dataset, sp.test_paths[i]) for i in anom_idx]
        picked_a = [anom_idx[p] for p in sample_stratified_indices(strata, max_anom, seed)]
        picked_n = norm_idx[:max_normal]

        # Resolve original mask paths for clean 512px PNG saving (optional fallback to 256px mask)
        return {
            "train_paths": sp.train_paths,
            "anom_paths": [sp.test_paths[i] for i in picked_a],
            "anom_masks": sp.masks[picked_a],
            "anom_types": [infer_defect_type(dataset, sp.test_paths[i]) for i in picked_a],
            "normal_paths": [sp.test_paths[i] for i in picked_n],
        }

    # Real-IAD
    from experiments.datasets.realiad import _find_json_file, _resolve_entry_path

    assert jsons_dir is not None and cat_img_dir is not None
    json_path = _find_json_file(jsons_dir, category)
    if json_path is None:
        raise FileNotFoundError(f"Missing Real-IAD split JSON for {category} in {jsons_dir}")
    doc = json.loads(json_path.read_text(encoding="utf-8"))
    meta = doc.get("meta", {})
    prefix = str(meta.get("prefix", ""))
    normal_class = str(meta.get("normal_class", "OK"))

    train_paths = [
        _resolve_entry_path(cat_img_dir, str(it["image_path"]), prefix)
        for it in doc.get("train", [])
        if str(it.get("anomaly_class", normal_class)) == normal_class
    ]
    anom_items, strata, norm_by_view = [], [], defaultdict(list)
    for it in doc.get("test", []):
        ac = str(it.get("anomaly_class", normal_class))
        if ac == normal_class:
            ip = _resolve_entry_path(cat_img_dir, str(it["image_path"]), prefix)
            vw = infer_view("realiad", ip)
            if len(norm_by_view[vw]) < max(3, max_normal // 5 + 1):
                norm_by_view[vw].append(ip)
        elif it.get("mask_path"):
            anom_items.append(it)
            strata.append(ac)

    picked_a = sample_stratified_indices(strata, max_anom, seed)
    anom_paths, anom_masks, anom_types, anom_mask_paths = [], [], [], []
    for i in picked_a:
        it = anom_items[i]
        ip = _resolve_entry_path(cat_img_dir, str(it["image_path"]), prefix)
        mp = _resolve_entry_path(cat_img_dir, str(it["mask_path"]), prefix)
        anom_paths.append(ip)
        anom_mask_paths.append(mp)
        anom_masks.append(resize_mask_full_frame(mp, (256, 256)))
        anom_types.append(str(it.get("anomaly_class", "NG")))

    normal_paths: list[Path] = []
    for vw in ("C1", "C2", "C3", "C4", "C5"):
        normal_paths.extend(norm_by_view.get(vw, []))
    normal_paths = normal_paths[: max(max_normal, 5)]

    return {
        "train_paths": train_paths,
        "anom_paths": anom_paths,
        "anom_mask_paths": anom_mask_paths,
        "anom_masks": np.stack(anom_masks, axis=0),
        "anom_types": anom_types,
        "normal_paths": normal_paths,
    }


# ==============================================================================
# Main Pipeline Execution
# ==============================================================================
def run_pipeline(args: argparse.Namespace) -> int:
    t0_all = time.perf_counter()
    ensure_packages()
    ensure_sc203_repo(Path(args.repo_dir) if args.repo_dir else None)

    from lasq_ad.bank import encode_bank, load_bank
    from lasq_ad.features import load_dinov2_encoder
    from lasq_ad.metrics import ExtendedLocalization, binary_auroc_and_ap
    from lasq_ad.scoring import gaussian_blur_separable

    datasets = list(args.datasets) if args.datasets else list(RUN_DATASETS)
    smoke = bool(args.smoke_test or SMOKE_TEST)
    run_pce = not args.no_patchcore_edge and RUN_PATCHCORE_EDGE
    run_subg = not args.no_subspacead_g and RUN_STAGE2_SUBSPACEAD_G
    out_root = Path(args.out_dir)
    work_tmp = Path(args.work_tmp)
    out_root.mkdir(parents=True, exist_ok=True)
    work_tmp.mkdir(parents=True, exist_ok=True)
    bundles_dir = out_root / "bundles"
    pngs_dir = out_root / "pngs"
    bundles_dir.mkdir(parents=True, exist_ok=True)
    pngs_dir.mkdir(parents=True, exist_ok=True)

    device = torch.device(args.device if args.device else ("cuda" if torch.cuda.is_available() else "cpu"))
    print(f"[qualitative_pool] device={device} datasets={datasets} smoke={smoke} patchcore_edge={run_pce} subg={run_subg}", flush=True)

    encoder = load_dinov2_encoder("b14", device, max_block=8)
    pce_runner = LightweightPatchCoreEdge(device=device, seed=0) if run_pce else None
    subg_runner: StreamingSubspaceADG | None = None

    summary_rows: list[dict[str, Any]] = []
    hf_token = get_hf_token(args.hf_token)

    for ds in datasets:
        specs = TARGET_CLASSES[ds]
        if smoke:
            keep = set(SMOKE_CLASSES[ds])
            specs = [s for s in specs if s["cat"] in keep]
        if args.categories:
            keep_cli = set(args.categories)
            specs = [s for s in specs if s["cat"] in keep_cli]
        if not specs:
            continue

        cats = [s["cat"] for s in specs]
        local_root: Path | None = None
        jsons_dir: Path | None = None
        cleanup_ds_root = False

        if ds == "mvtec_ad":
            local_root, cleanup_ds_root = prepare_mvtec_root(cats, work_tmp, Path(args.data_root) if args.data_root else None)
        elif ds == "visa":
            local_root, cleanup_ds_root = prepare_visa_root(cats, work_tmp, Path(args.data_root) if args.data_root else None)
        elif ds == "realiad":
            from experiments.datasets.realiad import ensure_realiad_jsons
            realiad_local = Path(args.data_root) if args.data_root else None
            if realiad_local is None:
                for d in iter_dirs_bounded(INPUT_ROOT, max_depth=3):
                    if (d / "realiad_jsons").is_dir():
                        realiad_local = d
                        break
            local_root = realiad_local
            jsons_dir = ensure_realiad_jsons(work_tmp / "realiad", local_root=local_root, hf_token=hf_token)

        try:
            for spec in specs:
                cat = spec["cat"]
                class_role = spec["role"]
                want_subg = run_subg and (((ds, cat) in FLAGSHIP_SUBG_CLASSES) or smoke)
                npz_path = bundles_dir / f"{ds}__{cat}.npz"
                json_path = bundles_dir / f"{ds}__{cat}.json"

                # Resume check
                if npz_path.is_file() and json_path.is_file() and not args.overwrite:
                    existing_meta = json.loads(json_path.read_text(encoding="utf-8"))
                    has_subg = "subspacead_g" in existing_meta.get("models", [])
                    if (not want_subg) or has_subg:
                        print(f"[SKIP resume] {ds}/{cat} already complete ({npz_path.name})", flush=True)
                        summary_rows.append(existing_meta["class_meta"])
                        continue

                t_cat = time.perf_counter()
                cat_img_dir: Path | None = None
                cleanup_realiad_cat = False
                try:
                    if ds == "realiad":
                        from experiments.datasets.realiad import prepare_realiad_category_images
                        cat_img_dir, cleanup_realiad_cat = prepare_realiad_category_images(
                            cat, work_tmp / "realiad", local_root=local_root, hf_token=hf_token
                        )

                    max_anom = 25 if smoke else (MAX_REALIAD_ANOM_TEST if ds == "realiad" else 0)
                    sp = load_split_with_normals(
                        ds, cat,
                        local_root=local_root,
                        jsons_dir=jsons_dir,
                        cat_img_dir=cat_img_dir,
                        max_anom=max_anom,
                        max_normal=5 if smoke else MAX_NORMAL_TEST,
                        seed=args.seed,
                    )
                    train_paths = sp["train_paths"][:32] if smoke else sp["train_paths"]
                    anom_paths: list[Path] = sp["anom_paths"]
                    anom_masks: np.ndarray = sp["anom_masks"]
                    anom_types: list[str] = sp["anom_types"]
                    normal_paths: list[Path] = sp["normal_paths"]
                    anom_mask_paths = sp.get("anom_mask_paths")

                    print(
                        f"\n[{ds}/{cat}] role={class_role} train={len(train_paths)} "
                        f"anom={len(anom_paths)} norm={len(normal_paths)} subg={want_subg}",
                        flush=True,
                    )

                    # 1. Fit streaming PCA+Cov ONCE on DINOv2-B/14
                    encoder.to(device)
                    spectra, covs = fit_streaming_spectra_and_covs(
                        train_paths, encoder, device, batch_size=args.batch_size, workers=args.workers
                    )

                    # 2. Encode all 6 same-feature banks
                    banks: dict[str, dict] = {}
                    kibs: dict[str, float] = {}
                    norm_baselines: dict[str, float] = {}
                    for mk, method_name, budget in SAME_FEATURE_MODELS:
                        enc_kwargs: dict[str, Any] = {"budget_kib": budget}
                        if method_name in ("Comp-LDCT-GPTQ4", "Comp-LDCT-RTN4", "PCA-LDCT-GPTQ4"):
                            enc_kwargs["covs"] = covs
                        enc = encode_bank(spectra, method_name, **enc_kwargs)
                        bank = load_bank(enc["payload"], device=device, compute_diagnostics=False)
                        banks[mk] = bank
                        kibs[mk] = float(len(enc["payload"]) / 1024.0)
                        norm_baselines[mk] = compute_expected_normal_score(bank, covs)

                    # 3. Score anomalous + normal test images across all 6 DINOv2-B banks
                    all_eval_paths = anom_paths + normal_paths
                    sc_all, mp_all = score_paths_multi_banks(
                        all_eval_paths, encoder, banks, device,
                        batch_size=args.batch_size, workers=args.workers,
                    )
                    n_anom = len(anom_paths)
                    scores_anom = {k: v[:n_anom] for k, v in sc_all.items()}
                    maps_anom = {k: v[:n_anom] for k, v in mp_all.items()}
                    scores_norm = {k: v[n_anom:] for k, v in sc_all.items()}
                    maps_norm = {k: v[n_anom:] for k, v in mp_all.items()}

                    # 4. External Edge Baseline: PatchCore-Edge (MobileNetV2 224px)
                    if pce_runner is not None:
                        kib_pce = pce_runner.fit(train_paths)
                        sc_pce, mp_pce = pce_runner.predict(all_eval_paths, out_size=(256, 256), blur_fn=gaussian_blur_separable)
                        kibs["patchcore_edge"] = kib_pce
                        scores_anom["patchcore_edge"] = sc_pce[:n_anom]
                        maps_anom["patchcore_edge"] = mp_pce[:n_anom]
                        scores_norm["patchcore_edge"] = sc_pce[n_anom:]
                        maps_norm["patchcore_edge"] = mp_pce[n_anom:]
                        # Normal baseline = mean pixel score on normal test batch
                        norm_baselines["patchcore_edge"] = max(float(np.mean(mp_pce[n_anom:])) if len(normal_paths) else float(np.percentile(mp_pce, 25)), 1e-6)
                        pce_runner.bank = None

                    # 5. Rank anomalous candidates & select 7 defective slots
                    ranked = rank_anomalous_candidates(
                        anom_masks, maps_anom, scores_anom, anom_paths, ds, cat, anom_types
                    )
                    selected_anom = select_class_candidates(ranked)

                    # Pick normal reference matching best_1 view (important for Real-IAD 5 views)
                    best1_view = selected_anom[0][1].view
                    norm_idx_pick = 0
                    for ni, np_path in enumerate(normal_paths):
                        if infer_view(ds, np_path) == best1_view:
                            norm_idx_pick = ni
                            break
                    norm_path_pick = normal_paths[norm_idx_pick]

                    # 6. Optional Stage 2: SubspaceAD-G (ViT-g/14 672px) ONLY on the 8 selected images!
                    subg_res: dict[str, Any] | None = None
                    if want_subg:
                        # Free DINOv2-B VRAM cleanly before loading ViT-g/14
                        encoder.cpu()
                        if pce_runner is not None:
                            pce_runner.backbone.cpu()
                        del banks
                        gc.collect()
                        if device.type == "cuda":
                            torch.cuda.empty_cache()

                        if subg_runner is None:
                            subg_runner = StreamingSubspaceADG(device=device)
                        else:
                            subg_runner.model.to(device)

                        sel_paths_8 = [norm_path_pick] + [c.img_path for _, c in selected_anom]
                        subg_res = subg_runner.fit_and_score(
                            train_paths, sel_paths_8,
                            batch_size=4, out_size=(256, 256), blur_fn=gaussian_blur_separable,
                        )
                        kibs["subspacead_g"] = subg_res["kib"]
                        norm_baselines["subspacead_g"] = subg_res["norm_baseline"]

                        # Move ViT-g to CPU so DINOv2-B runs comfortably on next class
                        subg_runner.model.cpu()
                        if pce_runner is not None:
                            pce_runner.backbone.to(device)
                        gc.collect()
                        if device.type == "cuda":
                            torch.cuda.empty_cache()

                    # 7. Assemble 8 records (normal + 7 defects) & export clean 512px PNGs
                    cat_png_dir = pngs_dir / ds / cat
                    records: list[dict[str, Any]] = []

                    # Record 0: normal
                    norm_maps = {mk: maps_norm[mk][norm_idx_pick] for mk in maps_norm}
                    norm_scores = {mk: float(scores_norm[mk][norm_idx_pick]) for mk in scores_norm}
                    if subg_res is not None:
                        norm_maps["subspacead_g"] = subg_res["maps"][0]
                        norm_scores["subspacead_g"] = float(subg_res["scores"][0])
                    save_clean_rgb_png(norm_path_pick, cat_png_dir / "normal_rgb.png")
                    records.append({
                        "dataset": ds,
                        "category": cat,
                        "class_role": class_role,
                        "slot": "normal",
                        "is_normal": True,
                        "rel_path": relative_display_path(norm_path_pick, ds, cat),
                        "defect_type": "normal",
                        "view": infer_view(ds, norm_path_pick),
                        "mask_area_pct": 0.0,
                        "rgb_256": resize_rgb_256(norm_path_pick),
                        "gt_mask": np.zeros((256, 256), dtype=bool),
                        "maps": norm_maps,
                        "img_score": norm_scores,
                        "aupro5": {mk: float("nan") for mk in norm_maps},
                        "pixel_ap": {mk: float("nan") for mk in norm_maps},
                        "kib": {mk: kibs[mk] for mk in norm_maps},
                        "norm_baseline": {mk: norm_baselines[mk] for mk in norm_maps},
                    })

                    # Records 1..7: selected defects
                    cpu_dev = torch.device("cpu")
                    for s_i, (slot_name, cand) in enumerate(selected_anom, start=1):
                        d_maps = {mk: maps_anom[mk][cand.index] for mk in maps_anom}
                        d_scores = dict(cand.img_score)
                        d_aupro5 = dict(cand.aupro5)
                        d_ap = dict(cand.pixel_ap)
                        gt_m = anom_masks[cand.index]
                        if subg_res is not None:
                            s_map = subg_res["maps"][s_i]
                            d_maps["subspacead_g"] = s_map
                            d_scores["subspacead_g"] = float(subg_res["scores"][s_i])
                            ev = ExtendedLocalization(gt_m[None, ...]).on_device(cpu_dev)
                            d_aupro5["subspacead_g"] = float(ev.evaluate_device(torch.from_numpy(s_map[None, ...]).float())["aupro_05"]) * 100.0
                            _, ap_sg = binary_auroc_and_ap(gt_m, s_map)
                            d_ap["subspacead_g"] = float((ap_sg or 0.0) * 100.0)

                        save_clean_rgb_png(cand.img_path, cat_png_dir / f"{slot_name}_rgb.png")
                        if anom_mask_paths is not None and cand.index < len(anom_mask_paths):
                            save_clean_mask_png(anom_mask_paths[cand.index], cat_png_dir / f"{slot_name}_mask.png")
                        else:
                            save_clean_mask_png(gt_m, cat_png_dir / f"{slot_name}_mask.png")

                        records.append({
                            "dataset": ds,
                            "category": cat,
                            "class_role": class_role,
                            "slot": slot_name,
                            "is_normal": False,
                            "rel_path": cand.rel_path,
                            "defect_type": cand.defect_type,
                            "view": cand.view,
                            "mask_area_pct": round(cand.defect_area_frac * 100.0, 3),
                            "rgb_256": resize_rgb_256(cand.img_path),
                            "gt_mask": gt_m,
                            "maps": d_maps,
                            "img_score": d_scores,
                            "aupro5": d_aupro5,
                            "pixel_ap": d_ap,
                            "kib": {mk: kibs[mk] for mk in d_maps},
                            "norm_baseline": {mk: norm_baselines[mk] for mk in d_maps},
                        })

                    elapsed = time.perf_counter() - t_cat
                    class_meta = {
                        "dataset": ds,
                        "category": cat,
                        "role": class_role,
                        "note": spec["note"],
                        "n_train": len(train_paths),
                        "n_anom_scored": len(anom_paths),
                        "n_candidates_saved": len(records),
                        "has_subspacead_g": subg_res is not None,
                        "elapsed_sec": round(elapsed, 1),
                    }
                    save_class_checkpoint(npz_path, json_path, records, class_meta)
                    summary_rows.append(class_meta)

                    b1 = next(r for r in records if r["slot"] == "best_1")
                    w1 = next(r for r in records if r["slot"] == "worst_1")
                    ca = next(r for r in records if r["slot"] == "contrast_ablation")
                    ci = next(r for r in records if r["slot"] == "contrast_int8")
                    print(
                        f"  [DONE {elapsed:.1f}s] {ds}/{cat} -> "
                        f"best_1 LASQ={b1['aupro5']['lasq_ad']:.1f} | "
                        f"worst_1 LASQ={w1['aupro5']['lasq_ad']:.1f} | "
                        f"ablation LASQ={ca['aupro5']['lasq_ad']:.1f} vs RTN4={ca['aupro5']['comp_rtn4']:.1f}/TOP4={ca['aupro5']['pca_ldct_gptq4']:.1f} | "
                        f"int8 INT8={ci['aupro5']['comp_int8']:.1f} vs LASQ={ci['aupro5']['lasq_ad']:.1f}",
                        flush=True,
                    )
                finally:
                    if cleanup_realiad_cat and not args.keep_cache:
                        from experiments.datasets.realiad import cleanup_realiad_category
                        cleanup_realiad_category(work_tmp / "realiad", cat)
                    gc.collect()
                    if device.type == "cuda":
                        torch.cuda.empty_cache()
        finally:
            if cleanup_ds_root and local_root is not None and not args.keep_cache:
                shutil.rmtree(local_root, ignore_errors=True)

    # Save master summary & zip archive
    summary_path = out_root / "summary.json"
    summary_path.write_text(
        json.dumps(
            {
                "datasets": datasets,
                "smoke_test": smoke,
                "total_elapsed_min": round((time.perf_counter() - t0_all) / 60.0, 2),
                "classes": summary_rows,
            },
            indent=2,
        ),
        encoding="utf-8",
    )

    tag = "smoke" if smoke else ("all" if len(datasets) == 3 else "_".join(datasets))
    out_zip = Path(args.out_zip) if args.out_zip else (WORK_ROOT / f"qualitative_pool_{tag}.zip")
    print(f"\n[pack] Creating {out_zip} ...", flush=True)
    with zipfile.ZipFile(out_zip, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for p in sorted(out_root.rglob("*")):
            if p.is_file():
                zf.write(p, p.relative_to(out_root))

    print(
        f"DONE! Total time: {(time.perf_counter() - t0_all) / 60.0:.1f} min | "
        f"Archive: {out_zip} ({out_zip.stat().st_size / 1e6:.2f} MB)",
        flush=True,
    )

    # 1-click download on Kaggle / Colab
    try:
        from google.colab import files
        files.download(str(out_zip))
    except Exception:
        try:
            from IPython.display import FileLink, display
            display(FileLink(str(out_zip.name)))
        except Exception:
            pass
    return 0


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="Extract 26-class x 8-candidate qualitative pool on Kaggle/Colab.")
    ap.add_argument("--datasets", nargs="+", choices=["mvtec_ad", "visa", "realiad"], default=None)
    ap.add_argument("--categories", nargs="+", default=None, help="Optional subset of category names")
    ap.add_argument("--smoke-test", action="store_true", help="Fast 1-class/dataset test (~3 min)")
    ap.add_argument("--no-patchcore-edge", action="store_true")
    ap.add_argument("--no-subspacead-g", action="store_true")
    ap.add_argument("--overwrite", action="store_true")
    ap.add_argument("--keep-cache", action="store_true")
    ap.add_argument("--repo-dir", type=str, default=None)
    ap.add_argument("--data-root", type=str, default=None)
    ap.add_argument("--work-tmp", type=str, default="/tmp/sc203_qualitative_tmp")
    ap.add_argument("--out-dir", type=str, default=str(WORK_ROOT / "qualitative_pool"))
    ap.add_argument("--out-zip", type=str, default=None)
    ap.add_argument("--hf-token", type=str, default=None)
    ap.add_argument("--batch-size", type=int, default=BATCH_SIZE)
    ap.add_argument("--workers", type=int, default=WORKERS)
    ap.add_argument("--seed", type=int, default=SEED)
    ap.add_argument("--device", type=str, default=None)
    return ap.parse_args(argv)


if __name__ == "__main__":
    raise SystemExit(run_pipeline(parse_args()))
