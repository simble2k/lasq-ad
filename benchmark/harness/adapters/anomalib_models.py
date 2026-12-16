"""Baselines run through anomalib 2.9.1's model code with our own splits: no test image ever reaches fit or validation."""
import time

import numpy as np
import torch
import torch.nn.functional as F

from ..base import DEV, Method, batches, module_bytes, module_params, rgb
from ..paths import IMAGENETTE, ROOT, WEIGHTS
from ..spill import DiskList

OFF = dict(post_processor=False, evaluator=False, visualizer=False)


class _AL(Method):
    size = 256            # full-frame input side
    train_bs = 8
    test_bs = 4
    epochs = 1
    steps = None
    smoke_steps = 20
    val_frac = 0.0        # share of the NORMAL TRAINING images held out when the method needs validation data
    precision = "32-true"

    def build(self): ...

    def _pre(self, cls):
        return cls.configure_pre_processor(image_size=(self.size, self.size))

    def _loader(self, paths, bs, train, seed=0):
        from anomalib.data import ImageBatch
        from torchvision.transforms.functional import to_tensor
        tf = self.tf
        cache = {}                     # the transform is deterministic, so each training image is decoded only once

        class DS(torch.utils.data.Dataset):
            def __len__(self):
                return len(paths)

            def __getitem__(self, i):
                if i not in cache:
                    x = tf(to_tensor(rgb(paths[i])))
                    if not train:
                        return x
                    cache[i] = x
                return cache[i].clone()

        def collate(xs):
            return ImageBatch(image=torch.stack(xs), gt_label=torch.zeros(len(xs), dtype=torch.long))
        return torch.utils.data.DataLoader(DS(), batch_size=bs, shuffle=train, collate_fn=collate, num_workers=0, drop_last=train and len(paths) >= bs,
                                           generator=torch.Generator().manual_seed(seed))

    def fit(self, train, seed=0):
        import lightning.pytorch as pl
        pl.seed_everything(seed, verbose=False)
        self.model = self.build()
        self.tf = self.model.pre_processor.transform
        # Resizing happens in our loader (image sizes may differ inside a class), so the pre-processor callback must not run a second time.
        for h in ("on_train_batch_start", "on_validation_batch_start", "on_test_batch_start", "on_predict_batch_start"):
            object.__setattr__(self.model.pre_processor, h, lambda *a, **k: None)
        idx = np.random.default_rng(seed).permutation(len(train))
        n_val = max(1, round(self.val_frac * len(train))) if self.val_frac else 0
        val = [train[i] for i in sorted(idx[:n_val])] or train[:1]    # else: one normal TRAIN image, only to trigger memory-bank building
        tr = [train[i] for i in sorted(idx[n_val:])]
        outer = self

        class DM(pl.LightningDataModule):
            train_batch_size = outer.train_bs

            def train_dataloader(self):
                return outer._loader(tr, outer.train_bs, outer.needs_training, seed)

            def val_dataloader(self):
                return outer._loader(val, 1, False)

        kw = {"num_sanity_val_steps": 0, "precision": self.precision, **self.model.trainer_arguments}
        for k in ("max_steps", "max_epochs", "devices", "accelerator"):
            kw.pop(k, None)
        per_epoch = max(1, len(tr) // self.train_bs)
        if self.needs_training:
            total = self.smoke_steps if self.smoke else (self.steps or self.epochs * per_epoch)
            kw.update(max_steps=total, max_epochs=-1, check_val_every_n_epoch=None, val_check_interval=total)     # one validation, at the very end
            if self.epochs_attr:
                kw["max_epochs"] = max(1, -(-total // per_epoch))
        else:
            kw["max_epochs"] = 1
        stamps = []

        class Clock(pl.Callback):
            def on_train_batch_end(self, *a, **k):
                stamps.append(time.perf_counter())
        t = pl.Trainer(callbacks=[Clock()], accelerator="gpu", devices=1, logger=False, enable_checkpointing=False, enable_progress_bar=False, enable_model_summary=False,
                       default_root_dir=str(ROOT / "results" / "lightning"), **kw)
        t.fit(self.model, datamodule=DM())
        self.global_step = t.global_step
        if self.needs_training and len(stamps) > 9:               # second half only: images are cached by then
            h = len(stamps) // 2
            self.est_full_train_min = (stamps[-1] - stamps[h]) / (len(stamps) - 1 - h) * (self.steps or self.epochs * per_epoch) / 60
        self.model.to(DEV).eval()

    epochs_attr = False   # the model's scheduler reads trainer.max_epochs

    @torch.no_grad()
    def predict(self, paths):
        from torchvision.transforms.functional import to_tensor
        s, m = [], []
        for x in batches(paths, lambda im: self.tf(to_tensor(im)), self.test_bs):
            with torch.autocast("cuda", dtype=torch.float16, enabled=self.precision != "32-true"):
                o = self.model.model(x.to(DEV))
            s.append(o.pred_score.reshape(-1).float().cpu())
            a = o.anomaly_map.float()
            a = a.reshape(len(x), 1, *a.shape[-2:])
            m.append(F.interpolate(a, (256, 256), mode="bilinear", align_corners=False)[:, 0].cpu() if a.shape[-1] > 256 else a[:, 0].cpu())
        return torch.cat(s).numpy(), torch.cat(m)


class _Bank(_AL):
    tier = "A"
    backbone_attr = "feature_extractor"

    def memory(self):
        net = getattr(self.model.model, self.backbone_attr)
        banks = {k: v for k, v in self.model.model.named_buffers() if not k.startswith(self.backbone_attr) and v.numel() > 1000}
        assert banks, "no memory bank buffer found"
        return {"shared_bytes": module_bytes(net), "shared_params": module_params(net), "class_bytes": int(sum(v.numel() * v.element_size() for v in banks.values())),
                "class_bytes_fp16": int(sum(v.numel() * 2 for v in banks.values())), "class_state": ", ".join(f"{k}{tuple(v.shape)} {v.dtype}" for k, v in banks.items())}


class PatchCore(_Bank):
    """WideResNet-50 layer2+3, 256 px, 1% coreset."""

    name = "patchcore_wrn50_1pct"
    ratio = 0.01

    def build(self):
        from anomalib.models import Patchcore as M
        m = M(backbone="wide_resnet50_2", layers=("layer2", "layer3"), coreset_sampling_ratio=self.ratio, num_neighbors=9, pre_processor=self._pre(M), **OFF)
        net = m.model
        net.embedding_store = DiskList()

        def subsample(sampling_ratio, embeddings=None):               # PatchcoreModel.subsample_embedding without its torch.vstack double copy
            from anomalib.models.components import KCenterGreedy
            assert embeddings is None and len(net.embedding_store)
            net.memory_bank = net.embedding_store.vstack(DEV)
            net.memory_bank = KCenterGreedy(embedding=net.memory_bank, sampling_ratio=sampling_ratio).sample_coreset()
        object.__setattr__(net, "subsample_embedding", subsample)
        return m


class PatchCore10(PatchCore):
    name = "patchcore_wrn50_10pct"
    ratio = 0.1


class AnomalyDINO(_Bank):
    """Full-shot AnomalyDINO, DINOv2-S/14 at 448 px, complete patch bank, no masking."""

    name = "anomalydino_s"
    size = 448
    test_bs = 1                       # the full bank needs ~1 GB of distances per image
    backbone_attr = "feature_encoder"

    def build(self):
        from anomalib.models import AnomalyDINO as M
        m = M(encoder_name="vit_small_patch14_dinov2", masking=False, coreset_subsampling=False, pre_processor=self._pre(M), **OFF)
        net = m.model
        assert net.num_neighbours == 1 and not net.masking
        original = net.forward

        def forward(x):                    # same scores as AnomalyDINOModel.forward; it keeps 3 full query x bank matrices (14 GB on Real-IAD), this one a slice
            if net.training:
                return original(x)
            from anomalib.data import InferenceBatch
            (b, _, h, w), q = x.shape, F.normalize(net.extract_features(x).flatten(0, 1), p=2, dim=1)
            d = torch.cat([(1 - (c @ net.memory_bank.T).amax(1)).clamp(0.0, 2.0) for c in q.split(128)]).view(b, -1)
            return InferenceBatch(pred_score=net.mean_top1p(d), anomaly_map=net.anomaly_map_generator(d.view(b, 1, h // 14, w // 14), (h, w)))
        object.__setattr__(net, "forward", forward)
        return m


class RAD(_Bank):
    """DINOv3-B/16, k_image=150; 512->448 crop in native mode, 448 full frame otherwise."""

    name = "rad"
    test_bs = 1

    def _pre(self, cls):
        big = 512 if self.frame == "native" else 448
        self.crop = 448 / big
        return cls.configure_pre_processor(image_size=(big, big), center_crop_size=(448, 448))

    def build(self):
        from anomalib.models.image.rad import Rad as M
        kw = {}
        if self.cfg.get("dataset") == "realiad":                      # ~1 200 training images per class: 11 GB in fp32
            kw["bank_dtype"] = torch.float16
            self.deviations = ("feature bank kept in fp16 instead of fp32 on Real-IAD",)
        m = M(**kw, pre_processor=self._pre(M), **OFF)
        m.model._patch_store = [DiskList() for _ in m.model._patch_store]      # 12 GB of RAM per Real-IAD class otherwise
        return m


class _Net(_AL):
    """Trained networks. `frozen` = parts that are identical for every class."""

    needs_training = True
    tier = "B"
    frozen: tuple[str, ...] = ()

    def memory(self):
        net = self.model.model
        sh = [getattr(net, a) for a in self.frozen]
        s = sum(module_bytes(x) for x in sh)
        return {"shared_bytes": s, "shared_params": sum(module_params(x) for x in sh), "class_bytes": module_bytes(net) - s, "class_state": "fp32 trained weights and buffers"}


class EfficientAD(_Net):
    """EfficientAD-S, 70 000 steps, batch 1, 256 px; 10% of the normal TRAINING images held out for map normalisation, as in the paper."""

    name = "efficientad_s"
    train_bs = 1
    steps = 70_000
    val_frac = 0.1
    frozen = ("teacher",)
    msize = "small"

    def build(self):
        from anomalib.models import EfficientAd as M
        import anomalib.models.image.efficient_ad.lightning_model as lm
        lm.get_pretrained_weights_dir = lambda: WEIGHTS / "pre_trained"   # use the copy recorded in weights/MANIFEST.json
        return M(imagenet_dir=IMAGENETTE, model_size=self.msize, pre_processor=self._pre(M), **OFF)


class EfficientADM(EfficientAD):
    name = "efficientad_m"
    msize = "medium"


class STFPMEdge(_Net):
    """STFPM with MobileNetV2 layers 4,7,10 at 224 px, 100 epochs (best layer set in the PaSTe tables)."""

    name = "stfpm_mbv2"
    size = 224
    epochs = 100
    train_bs = 32
    frozen = ("teacher_model",)

    def build(self):
        from anomalib.models import Stfpm as M
        from anomalib.models.components.feature_extractors import TimmFeatureExtractor as Fx
        from torchvision.models import mobilenet_v2

        class Trunk(torch.nn.Module):                                 # layers after features.10 are never used
            def __init__(self, w):
                super().__init__()
                self.features = mobilenet_v2(weights=w).features[:11]

            def forward(self, x):
                return self.features(x)
        lay = ("features.4", "features.7", "features.10")
        m = M(backbone="resnet18", layers=("layer1",), pre_processor=self._pre(M), **OFF)
        # anomalib's timm route cannot address torchvision's block indices, so both networks are put in place directly
        m.model.teacher_model = Fx(Trunk("IMAGENET1K_V1"), lay).eval().requires_grad_(False)
        m.model.student_model = Fx(Trunk(None), lay, requires_grad=True)
        return m


class SuperSimpleNet(_Net):
    """Unsupervised SuperSimpleNet, WRN-50 (tv weights), 256 px, 300 epochs, batch 32. Needs more than 8 GB of VRAM: run it on Colab."""

    name = "supersimplenet"
    epochs = 300
    train_bs = 32
    frozen = ("feature_extractor",)
    epochs_attr = True

    def build(self):
        from anomalib.models import Supersimplenet as M
        return M(pre_processor=self._pre(M), **OFF)


class Dinomaly(_Net):
    """Dinomaly-B, 5 000 iterations (the authors' one-class setting), batch 16, 448->392 crop in native mode."""

    name = "dinomaly_b"
    tier = "C"
    train_bs = 16
    steps = 5_000
    smoke_steps = 30
    precision = "16-mixed"
    frozen = ("encoder",)

    def _pre(self, cls):
        big = 448 if self.frame == "native" else 392
        self.crop = 392 / big
        return cls.configure_pre_processor(image_size=(big, big), crop_size=392)

    def build(self):
        from anomalib.models import Dinomaly as M
        return M(pre_processor=self._pre(M), **OFF)


class INPFormer(Dinomaly):
    """INP-Former-B, 200 epochs, batch 16, same crop rule."""

    name = "inp_former_b"
    precision = "32-true"             # its gradient hook fails under fp16 autocast
    steps = None
    epochs = 200

    def build(self):
        from anomalib.models import InpFormer as M
        return M(pre_processor=self._pre(M), **OFF)
