"""Single metric implementation applied to every method: image AUROC/AP/F1max, pixel AUROC/AP/F1max, AUPRO@5/10/30%.

Definitions are the team's (sc203_bplus/metrics.py); tests/test_evaluate.py checks that both give the same numbers. The pixel part here needs one sort
and walks over the result in blocks, because a Real-IAD class has 250 million test pixels and the original needs 19 GB of VRAM for them."""
from __future__ import annotations

import sys

import numpy as np
import torch
import torch.nn.functional as F

from .paths import TEAM

sys.path.append(str(TEAM))
from sc203_bplus.metrics import ExtendedLocalization, binary_auroc_and_ap  # noqa: E402

CAPS = (0.05, 0.10, 0.30)


def f1max(y: torch.Tensor, s: torch.Tensor) -> float:
    """Exact max F1 over all distinct thresholds."""
    s, o = torch.sort(s.double(), descending=True)
    tp = y[o].double().cumsum(0)
    last = torch.cat([s[1:] != s[:-1], torch.ones(1, dtype=torch.bool, device=s.device)])
    n = torch.arange(1, len(s) + 1, device=s.device, dtype=torch.float64)
    return float((2 * tp / (n + tp[-1]))[last].max())


@torch.no_grad()
def pixel_metrics(masks: np.ndarray, maps: torch.Tensor, device, block: int = 1 << 24) -> dict:
    """masks (N,H,W) bool, maps (N,H,W). Exact: every distinct score is a threshold, tied scores enter together."""
    ev = ExtendedLocalization(masks)
    s = maps.to(device, torch.float32).reshape(-1)
    if not torch.isfinite(s).all():
        raise ValueError("Non-finite anomaly maps")
    s, order = torch.sort(s, descending=True)
    reg = torch.empty(len(s), dtype=torch.int32, device=device)
    ids = torch.as_tensor(ev.region_ids, device=device)
    for i in range(0, len(s), block):
        reg[i:i + block] = ids[order[i:i + block]]
    del order, ids
    w = torch.as_tensor(ev.weights, device=device)
    n, nneg = len(s), ev.background_count
    npos = n - nneg
    tp0 = fp0 = 0.0                                              # state at the last threshold of the previous block
    ov0, run_tp, run_ov = torch.zeros(3, dtype=torch.float64, device=device), 0.0, torch.zeros((3, 1), dtype=torch.float64, device=device)
    auroc = ap = f1 = 0.0
    area = torch.zeros((len(CAPS), 3), dtype=torch.float64, device=device)
    for a in range(0, n, block):
        b = min(a + block, n)
        r = reg[a:b].long()
        ctp = run_tp + (r > 0).double().cumsum(0)
        run_tp = float(ctp[-1])
        last = torch.ones(b - a, dtype=torch.bool, device=device)
        last[:-1] = s[a + 1:b] != s[a:b - 1]
        if b < n:
            last[-1] = bool(s[b] != s[b - 1])
        e = last.nonzero().flatten()
        need_pro = fp0 / nneg <= CAPS[-1]
        if need_pro:
            cov = run_ov + w[:, r].cumsum(1)
            run_ov = cov[:, -1:].clone()
            cov = cov[:, e]
        if not len(e):
            continue
        tp = ctp[e]
        cnt = (e + a + 1).double()
        fp = cnt - tp
        ptp, pfp = torch.cat((tp.new_tensor([tp0]), tp[:-1])), torch.cat((fp.new_tensor([fp0]), fp[:-1]))
        auroc += float(((fp - pfp) * (tp + ptp)).sum()) / 2
        ap += float(((tp - ptp) * tp / cnt).sum())
        f1 = max(f1, float((2 * tp / (cnt + npos)).max()))
        if need_pro:
            x1, x0 = fp / nneg, pfp / nneg
            y1, y0 = cov, torch.cat((ov0[:, None], cov[:, :-1]), 1)
            for k, cap in enumerate(CAPS):
                full = x1 <= cap
                area[k] += ((x1 - x0) * (y1 + y0))[:, full].sum(1) / 2
                cut = (~full & (x0 <= cap)).nonzero().flatten()           # the one segment that crosses the limit
                if len(cut):
                    j = cut[0]
                    d = cap - x0[j]
                    ye = y0[:, j] + (y1[:, j] - y0[:, j]) * d / (x1[j] - x0[j])
                    area[k] += d * (y0[:, j] + ye) / 2
            ov0 = cov[:, -1].clone()
        tp0, fp0 = float(tp[-1]), float(fp[-1])
    out = {"regions": ev.region_count, "eligible_regions": ev.eligible_count, "small_regions": ev.small_count, "small_frac_regions": ev.small_frac_count,
           "min_small_area": ev.min_small_area, "pixel_auroc": auroc / npos / nneg, "pixel_ap": ap / npos, "pixel_f1max": f1}
    for k, (cap, tag) in enumerate(zip(CAPS, ("05", "10", "30"))):
        v = (area[k] / cap).tolist()
        out[f"aupro_{tag}"] = v[0]
        out[f"small_aupro_{tag}"] = v[1] if ev.small_count else None
        if tag != "10":
            out[f"small_frac_aupro_{tag}"] = v[2] if ev.small_frac_count else None
    return out


def evaluate(labels: np.ndarray, masks: np.ndarray, scores: np.ndarray, maps: torch.Tensor, device="cuda") -> dict:
    device = torch.device(device)
    size = masks.shape[-1]
    if maps.shape[-1] != size:
        maps = torch.cat([F.interpolate(m[:, None].to(device).float(), (size, size), mode="bilinear", align_corners=False)[:, 0].cpu()
                          for m in maps.split(64)])
    scores = np.asarray(scores, dtype=np.float64).ravel()
    auroc, ap = binary_auroc_and_ap(labels, scores)
    r = {"image_auroc": auroc, "image_ap": ap, "image_f1max": f1max(torch.as_tensor(labels, device=device), torch.as_tensor(scores, device=device))}
    ok = ~((labels == 1) & ~masks.reshape(len(labels), -1).any(1))      # anomalous images without a mask cannot be scored per pixel
    r.update(pixel_metrics(masks, maps, device) if ok.all() else pixel_metrics(masks[ok], maps[torch.as_tensor(ok)], device))
    r["n_anom_without_mask"] = int((~ok).sum())
    return r
