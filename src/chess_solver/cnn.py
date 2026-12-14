"""ResNet-18 square classifier (the main model).

Input patches: (N, H, W, 3) uint8 RGB (patches.extract_patches, 128x64). The network sees them resized to
INPUT_SIZE = (224, 112) (H, W), scaled to [0, 1] and ImageNet-normalised. Output labels are class indices 0..12.
"""
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn
from torch.utils.data import DataLoader, Dataset
from torchvision import models
from torchvision.transforms import v2

from chess_solver.metrics import square_metrics
from chess_solver.position import CLASSES

INPUT_SIZE = (224, 112)
_MEAN = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
_STD = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)


def build_model(num_classes: int = 13, pretrained: bool = True) -> nn.Module:
    """torchvision ResNet-18 (ImageNet weights if pretrained) with a new fc of num_classes outputs."""
    model = models.resnet18(weights=models.ResNet18_Weights.IMAGENET1K_V1 if pretrained else None)
    model.fc = nn.Linear(model.fc.in_features, num_classes)
    return model


def prep(x: torch.Tensor) -> torch.Tensor:
    """(N, 3, h, w) uint8 -> (N, 3, 224, 112) float32 ImageNet-normalised. Shared by training and inference."""
    x = F.interpolate(x.float() / 255, size=INPUT_SIZE, mode="bilinear", align_corners=False)
    return (x - _MEAN.to(x.device)) / _STD.to(x.device)


_AUGMENT = v2.Compose([
    v2.ColorJitter(brightness=0.3, contrast=0.3, saturation=0.3, hue=0.03),
    v2.RandomAffine(degrees=5, translate=(0.05, 0.05), scale=(0.9, 1.1)),
    v2.RandomHorizontalFlip(),
    v2.RandomApply([v2.GaussianBlur(3, sigma=(0.1, 1.5))], p=0.2),
])


class PatchDataset(Dataset):
    """Patches (N, H, W, 3) uint8 + labels (N,) -> (tensor (3, 224, 112) float32, int label).

    train=True applies random colour jitter, small affine, horizontal flip and occasional blur before `prep`.
    """

    def __init__(self, patches: np.ndarray, labels: np.ndarray, train: bool):
        self.patches, self.labels, self.train = patches, np.asarray(labels), train

    def __len__(self) -> int:
        return len(self.labels)

    def __getstate__(self) -> dict:
        # DataLoader workers (spawn on Windows) re-open a memmap instead of receiving a pickled 2.3 GB copy
        state = self.__dict__.copy()
        p = self.patches
        if isinstance(p, np.memmap) and p.filename:
            state["patches"] = (p.filename, p.offset, p.shape, p.dtype)
        return state

    def __setstate__(self, state: dict) -> None:
        if isinstance(state["patches"], tuple):
            fn, off, shape, dtype = state["patches"]
            state["patches"] = np.memmap(fn, dtype=dtype, mode="r", offset=off, shape=shape)
        self.__dict__.update(state)

    def __getitem__(self, i: int) -> tuple[torch.Tensor, int]:
        x = torch.from_numpy(np.ascontiguousarray(self.patches[i])).permute(2, 0, 1)
        if self.train:
            x = _AUGMENT(x)
        return prep(x[None])[0], int(self.labels[i])


class CnnClassifier:
    """Wraps a trained model for inference: predict / predict_proba on raw uint8 patches, batched."""

    def __init__(self, model: nn.Module, device: str, batch_size: int = 256):
        self.device, self.batch_size = device, batch_size
        self.model = model.to(device).eval()

    @torch.no_grad()
    def predict_proba(self, patches: np.ndarray) -> np.ndarray:
        """(N, H, W, 3) uint8 -> (N, 13) softmax probabilities (rows sum to 1)."""
        self.model.eval()  # train_model scores val between training epochs with this same model
        out = []
        for s in range(0, len(patches), self.batch_size):
            x = torch.from_numpy(np.ascontiguousarray(patches[s:s + self.batch_size])).to(self.device)
            out.append(F.softmax(self.model(prep(x.permute(0, 3, 1, 2))).float(), dim=1).cpu().numpy())
        return np.concatenate(out) if out else np.zeros((0, len(CLASSES)), np.float32)

    def predict(self, patches: np.ndarray) -> np.ndarray:
        """(N, H, W, 3) uint8 -> labels (N,) int64."""
        return self.predict_proba(patches).argmax(axis=1).astype(np.int64)

    def save(self, path: str | Path) -> None:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        torch.save({"state_dict": self.model.state_dict(), "classes": CLASSES, "input_size": list(INPUT_SIZE)}, path)

    @classmethod
    def load(cls, path: str | Path, device: str | None = None) -> "CnnClassifier":
        device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        ckpt = torch.load(path, map_location=device, weights_only=True)
        if ckpt["classes"] != CLASSES:
            raise ValueError(f"{path}: classes {ckpt['classes']} differ from {CLASSES}")
        model = build_model(len(CLASSES), pretrained=False)
        model.load_state_dict(ckpt["state_dict"])
        return cls(model, device)


def train_model(model: nn.Module, train_ds: Dataset, val_ds: PatchDataset, *, epochs: int, lr: float,
                batch_size: int, class_weights: torch.Tensor | None, device: str, out_path: Path,
                num_workers: int = 0, seed: int = 42) -> dict:
    """AdamW + per-step cosine schedule, mixed precision on CUDA. Scores val macro-F1 after every epoch and saves the
    best checkpoint (CnnClassifier.save format) to out_path. Returns the per-epoch history and best_epoch (0-based index)."""
    torch.manual_seed(seed)
    model = model.to(device)
    loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, num_workers=num_workers, drop_last=True,
                        pin_memory=device == "cuda", persistent_workers=num_workers > 0,
                        generator=torch.Generator().manual_seed(seed))
    opt = torch.optim.AdamW(model.parameters(), lr=lr)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs * len(loader))
    amp = device == "cuda"
    scaler = torch.amp.GradScaler(enabled=amp)
    loss_fn = nn.CrossEntropyLoss(weight=None if class_weights is None else class_weights.to(device))
    clf = CnnClassifier(model, device)
    hist = {"train_loss": [], "val_macro_f1": [], "val_acc": [], "epoch_s": [], "best_epoch": None}
    for epoch in range(epochs):
        t = time.perf_counter()
        model.train()
        total, n = 0.0, 0
        for x, y in loader:
            x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
            with torch.autocast("cuda", enabled=amp):
                loss = loss_fn(model(x), y)
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            sched.step()
            total, n = total + loss.item() * len(y), n + len(y)
        m = square_metrics(val_ds.labels, clf.predict(val_ds.patches))  # predict_proba switches to eval mode
        hist["train_loss"].append(total / n)
        hist["val_macro_f1"].append(m["macro_f1"])
        hist["val_acc"].append(m["per_square_acc"])
        hist["epoch_s"].append(round(time.perf_counter() - t, 1))
        if hist["best_epoch"] is None or m["macro_f1"] > hist["val_macro_f1"][hist["best_epoch"]]:
            hist["best_epoch"] = epoch
            clf.save(out_path)
        print(f"epoch {epoch + 1}/{epochs} loss {total / n:.4f} val macro-F1 {m['macro_f1']:.4f} "
              f"acc {m['per_square_acc']:.4f} ({hist['epoch_s'][-1]:.0f} s)", flush=True)
    return hist
