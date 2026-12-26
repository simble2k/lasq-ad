"""Download every pretrained weight / auxiliary dataset the baselines need. Re-runnable: finished items are skipped.
Writes weights/MANIFEST.json with source, pinned revision and SHA-256 of each file."""
import hashlib, json, os, sys, urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
W = Path(os.environ.get("BENCH_WEIGHTS") or ROOT / "weights")
LOCK = json.loads((ROOT / "weights.lock.json").read_text()) if (ROOT / "weights.lock.json").exists() else {}      # revisions and hashes of the first download
os.environ["HF_HOME"] = str(W / "hf")
os.environ["TORCH_HOME"] = str(W / "torch")
os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")
from huggingface_hub import snapshot_download  # noqa: E402

HF = {
    "timm/vit_base_patch14_reg4_dinov2.lvd142m": "ours, LocalSubspaceAD-B",
    "timm/vit_small_patch14_dinov2.lvd142m": "AnomalyDINO-S",
    "timm/vit_base_patch14_dinov2.lvd142m": "AnomalyDINO-B",
    "timm/vit_base_patch16_dinov3.lvd1689m": "RAD",
    "timm/wide_resnet50_2.tv_in1k": "PatchCore, SuperSimpleNet",
    "timm/wide_resnet50_2.racm_in1k": "PatchCore (anomalib default)",
    "timm/resnet18.a1_in1k": "STFPM-R18",
    "facebook/dinov2-with-registers-giant": "SubspaceAD (official), LocalSubspaceAD-G",
    "pietrobonazzi/TinyGLASS": "TinyGLASS released MVTec checkpoints (test-selected!)",
}
URLS = {
    "torch/hub/checkpoints/mobilenet_v2-b0353104.pth": "https://download.pytorch.org/models/mobilenet_v2-b0353104.pth",
    "torch/hub/checkpoints/mobilenet_v2-7ebf99e0.pth": "https://download.pytorch.org/models/mobilenet_v2-7ebf99e0.pth",
    "torch/hub/checkpoints/resnet18-f37072fd.pth": "https://download.pytorch.org/models/resnet18-f37072fd.pth",
    "torch/hub/checkpoints/dinov2_vitb14_pretrain.pth": "https://dl.fbaipublicfiles.com/dinov2/dinov2_vitb14/dinov2_vitb14_pretrain.pth",
    "torch/hub/checkpoints/dinov2_vitb14_reg4_pretrain.pth": "https://dl.fbaipublicfiles.com/dinov2/dinov2_vitb14/dinov2_vitb14_reg4_pretrain.pth",
    "efficientad_pretrained_weights.zip": "https://github.com/open-edge-platform/anomalib/releases/download/efficientad_pretrained_weights/efficientad_pretrained_weights.zip",
    "../data/imagenette/imagenette2.tgz": "https://s3.amazonaws.com/fast-ai-imageclas/imagenette2.tgz",
    "../data/dtd/dtd-r1.0.1.tar.gz": "https://www.robots.ox.ac.uk/~vgg/data/dtd/download/dtd-r1.0.1.tar.gz",
}


def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 22), b""):
            h.update(b)
    return h.hexdigest()


W.mkdir(parents=True, exist_ok=True)
man_p = W / "MANIFEST.json"
man = json.loads(man_p.read_text()) if man_p.exists() else {}
fail = 0
for rel, url in URLS.items():
    dst = (ROOT / rel[3:] if rel.startswith("../") else W / rel).resolve()
    if rel in man and dst.exists():
        continue
    try:
        dst.parent.mkdir(parents=True, exist_ok=True)
        tmp = dst.with_suffix(dst.suffix + ".part")
        urllib.request.urlretrieve(url, tmp)
        h = sha(tmp)
        assert h == LOCK.get(rel, {}).get("sha256", h), "file differs from the locked SHA-256"
        os.replace(tmp, dst)
        man[rel] = {"url": url, "bytes": dst.stat().st_size, "sha256": h}
        print("ok", rel, dst.stat().st_size, flush=True)
    except Exception as e:  # noqa: BLE001
        fail += 1
        print("FAIL", rel, repr(e), flush=True)
    man_p.write_text(json.dumps(man, indent=1))
for repo, use in HF.items():
    if repo in man:
        continue
    try:
        allow = None if "TinyGLASS" in repo else ["*.json", "*.safetensors"]
        d = Path(snapshot_download(repo, allow_patterns=allow, revision=LOCK.get(repo, {}).get("revision")))
        files = {str(f.relative_to(d)).replace("\\", "/"): {"bytes": f.stat().st_size, "sha256": sha(f)} for f in d.rglob("*") if f.is_file()}
        locked_files = LOCK.get(repo, {}).get("files", {})
        for rel_f, spec in locked_files.items():
            if rel_f in files:
                assert files[rel_f]["sha256"] == spec["sha256"], f"{repo}:{rel_f} differs from locked SHA-256"
        man[repo] = {"use": use, "revision": d.name, "files": files}
        print("ok", repo, d.name, sum(v["bytes"] for v in files.values()), flush=True)
    except Exception as e:  # noqa: BLE001
        fail += 1
        print("FAIL", repo, repr(e)[:300], flush=True)
    man_p.write_text(json.dumps(man, indent=1))
print("DONE fail=", fail)
sys.exit(fail > 0)
