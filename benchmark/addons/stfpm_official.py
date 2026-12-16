"""STFPM-MobileNetV2 trained like the original code (github.com/gdwang08/STFPM, main.py). It replaces `stfpm_mbv2`, which used anomalib's settings
(weight decay 1e-3 and a loss summed over the batch instead of averaged). This file is outside harness/, so the code id of all other results is unchanged.
python addons/stfpm_official.py --dataset mvtec_ad --cls pill      (same options as harness.run, without --method)"""
import hashlib
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from harness import paths  # noqa: E402,F401  isort: skip

import numpy as np  # noqa: E402
import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402

from harness import registry  # noqa: E402
from harness.base import DEV, Method, batches, module_bytes, module_params  # noqa: E402

NAME = "stfpm_mbv2_official"


class STFPMOfficial(Method):
    """As in the original: SGD 0.4 / momentum 0.9 / weight decay 1e-4, batch 32, 100 epochs, 20% of the normal training images pick the epoch, product of the
    layer maps at 64 px, image score = max. As in PaSTe: MobileNetV2 blocks 4, 7, 10 at 224 px."""

    name, tier, needs_training = NAME, "B", True
    size, epochs, bs, layers = 224, 100, 32, (4, 7, 10)

    def net(self, weights):
        from torchvision.models import mobilenet_v2
        return mobilenet_v2(weights=weights).features[:11].to(DEV)         # blocks after 10 are never used

    def feats(self, net, x):
        out = []
        for i, b in enumerate(net):
            x = b(x)
            if i in self.layers:
                out.append(F.normalize(x, dim=1))
        return out

    def tf(self, im):
        from torchvision.transforms import functional as T
        return T.normalize(T.to_tensor(T.resize(im, [self.size, self.size])), [0.485, 0.456, 0.406], [0.229, 0.224, 0.225])

    @torch.no_grad()
    def maps(self, x):
        m = 1.0
        for t, s in zip(self.feats(self.teacher, x), self.feats(self.student, x), strict=True):
            m = m * F.interpolate(((t - s) ** 2).sum(1, keepdim=True), (64, 64), mode="bilinear", align_corners=False)
        return m

    def fit(self, train, seed=0):
        torch.manual_seed(seed)
        self.teacher = self.net("IMAGENET1K_V1").eval().requires_grad_(False)
        self.student = self.net(None)
        x = torch.cat(list(batches(train, self.tf, 32)))                  # images are decoded once and stay in RAM
        idx = np.random.default_rng(seed).permutation(len(x))
        n_val = max(1, int(np.ceil(0.2 * len(x))))
        val, tr = x[idx[:n_val]], x[idx[n_val:]]
        opt = torch.optim.SGD(self.student.parameters(), 0.4, momentum=0.9, weight_decay=1e-4)
        g = torch.Generator().manual_seed(seed)
        best, self.global_step = (float("inf"), None, None), 0
        for ep in range(2 if self.smoke else self.epochs):
            self.student.train()
            for b in torch.randperm(len(tr), generator=g).split(self.bs):
                xb = tr[b].to(DEV)
                with torch.no_grad():
                    t = self.feats(self.teacher, xb)
                loss = sum(((a - s) ** 2).sum(1).mean() for a, s in zip(t, self.feats(self.student, xb), strict=True))
                opt.zero_grad()
                loss.backward()
                opt.step()
                self.global_step += 1
            self.student.eval()
            err = float(np.mean([self.maps(v.to(DEV)).mean((1, 2, 3)).cpu().numpy().mean() * len(v) for v in val.split(32)]) )
            if err < best[0]:
                best = (err, ep, {k: v.detach().clone() for k, v in self.student.state_dict().items()})
        assert best[2] is not None, "validation error was never finite"
        self.student.load_state_dict(best[2])
        self.student.eval()
        self.deviations = (f"best epoch {best[1] + 1}/{self.epochs}", "addon sha256 " + hashlib.sha256(Path(__file__).read_bytes().replace(b"\r\n", b"\n")).hexdigest()[:12])

    def predict(self, paths):
        s, m = [], []
        for x in batches(paths, self.tf, 4):
            a = self.maps(x.to(DEV))
            s.append(a.amax((1, 2, 3)).cpu())
            m.append(a[:, 0].cpu())
        return torch.cat(s).numpy(), F.interpolate(torch.cat(m)[:, None], (256, 256), mode="bilinear", align_corners=False)[:, 0]

    def memory(self):
        return {"shared_bytes": module_bytes(self.teacher), "shared_params": module_params(self.teacher), "class_bytes": module_bytes(self.student), "class_state": "student network fp32"}


registry.METHODS[NAME] = (None, None)
_get = registry.get
registry.get = lambda n: STFPMOfficial if n == NAME else _get(n)

if __name__ == "__main__":
    from harness import run
    run.get = registry.get
    sys.argv[1:1] = ["--method", NAME]
    run.main()
