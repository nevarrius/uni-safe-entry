"""Benchmark 5 pretrained CNN/ViT models on binary clothing classification.

Expected data layout (one folder per clothing item, each with False/True):

    data/
      Czapka/
        False/  *.jpg|*.png|...
        True/   *.jpg|*.png|...
      Kurtka/
        False/
        True/

Each clothing item is a separate binary task (is the item present: True/False).
Every model is fine-tuned on every item and evaluated on a held-out test split.

Usage:
    uv run benchmark.py                          # all items, all 5 models
    uv run benchmark.py --categories Czapka --epochs 5
    uv run benchmark.py --models resnet50 mobilenet_v3_large
"""

from __future__ import annotations

import argparse
import copy
import json
import random
import time
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from PIL import Image
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split
from torch import nn
from torch.utils.data import DataLoader, Dataset
from torchvision import models, transforms
from tqdm import tqdm

IMG_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff"}
LABEL_DIRS = {"false": 0, "true": 1}
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


# --------------------------------------------------------------------------- #
# Models
# --------------------------------------------------------------------------- #
def _replace_head(model: nn.Module, attr_path: str, num_classes: int) -> nn.Module:
    """Replace the final Linear layer found at `attr_path` (e.g. 'classifier.1')."""
    parent = model
    *parents, last = attr_path.split(".")
    for p in parents:
        parent = parent[int(p)] if p.isdigit() else getattr(parent, p)
    old = parent[int(last)] if last.isdigit() else getattr(parent, last)
    new = nn.Linear(old.in_features, num_classes)
    if last.isdigit():
        parent[int(last)] = new
    else:
        setattr(parent, last, new)
    return model


# name -> (constructor, weights enum, path to final Linear layer)
MODEL_ZOO = {
    "resnet50": (models.resnet50, models.ResNet50_Weights.IMAGENET1K_V2, "fc"),
    "efficientnet_b0": (models.efficientnet_b0, models.EfficientNet_B0_Weights.IMAGENET1K_V1, "classifier.1"),
    "mobilenet_v3_large": (models.mobilenet_v3_large, models.MobileNet_V3_Large_Weights.IMAGENET1K_V2, "classifier.3"),
    "convnext_tiny": (models.convnext_tiny, models.ConvNeXt_Tiny_Weights.IMAGENET1K_V1, "classifier.2"),
    "vit_b_16": (models.vit_b_16, models.ViT_B_16_Weights.IMAGENET1K_V1, "heads.head"),
}


def build_model(name: str, num_classes: int = 2, freeze_backbone: bool = False) -> nn.Module:
    ctor, weights, head_path = MODEL_ZOO[name]
    model = ctor(weights=weights)
    if freeze_backbone:
        for p in model.parameters():
            p.requires_grad = False
    return _replace_head(model, head_path, num_classes)  # new head is trainable


# --------------------------------------------------------------------------- #
# Data
# --------------------------------------------------------------------------- #
class ImageListDataset(Dataset):
    def __init__(self, samples: list[tuple[Path, int]], transform):
        self.samples = samples
        self.transform = transform

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int):
        path, label = self.samples[idx]
        with Image.open(path) as img:
            img = img.convert("RGB")
        return self.transform(img), label


def find_categories(data_dir: Path) -> list[str]:
    cats = []
    for d in sorted(p for p in data_dir.iterdir() if p.is_dir()):
        sub = {c.name.lower() for c in d.iterdir() if c.is_dir()}
        if set(LABEL_DIRS) <= sub:
            cats.append(d.name)
    return cats


def collect_samples(category_dir: Path) -> list[tuple[Path, int]]:
    samples = []
    for sub in category_dir.iterdir():
        label = LABEL_DIRS.get(sub.name.lower())
        if label is None or not sub.is_dir():
            continue
        samples += [(f, label) for f in sorted(sub.rglob("*")) if f.suffix.lower() in IMG_EXTS]
    return samples


def split_samples(samples, val_size: float, test_size: float, seed: int):
    labels = [s[1] for s in samples]
    train_val, test = train_test_split(samples, test_size=test_size, stratify=labels, random_state=seed)
    tv_labels = [s[1] for s in train_val]
    rel_val = val_size / (1 - test_size)
    train, val = train_test_split(train_val, test_size=rel_val, stratify=tv_labels, random_state=seed)
    return train, val, test


def make_transforms(img_size: int):
    train_tf = transforms.Compose([
        transforms.RandomResizedCrop(img_size, scale=(0.7, 1.0)),
        transforms.RandomHorizontalFlip(),
        transforms.ColorJitter(0.2, 0.2, 0.2),
        transforms.ToTensor(),
        transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
    ])
    eval_tf = transforms.Compose([
        transforms.Resize(int(img_size * 1.14)),
        transforms.CenterCrop(img_size),
        transforms.ToTensor(),
        transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
    ])
    return train_tf, eval_tf


# --------------------------------------------------------------------------- #
# Train / eval
# --------------------------------------------------------------------------- #
def pick_device(requested: str | None) -> torch.device:
    if requested:
        return torch.device(requested)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


@torch.no_grad()
def predict(model, loader, device):
    model.eval()
    probs, ys = [], []
    for x, y in loader:
        logits = model(x.to(device))
        probs.append(torch.softmax(logits, 1)[:, 1].cpu())
        ys.append(y)
    return torch.cat(ys).numpy(), torch.cat(probs).numpy()


def compute_metrics(y_true, y_prob, threshold: float = 0.5) -> dict:
    y_pred = (y_prob >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    try:
        auc = roc_auc_score(y_true, y_prob)
    except ValueError:  # only one class present
        auc = float("nan")
    return {
        "accuracy": accuracy_score(y_true, y_pred),
        "precision": precision_score(y_true, y_pred, zero_division=0),
        "recall": recall_score(y_true, y_pred, zero_division=0),
        "f1": f1_score(y_true, y_pred, zero_division=0),
        "roc_auc": auc,
        "tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp),
    }


@torch.no_grad()
def measure_latency(model, device, img_size: int, runs: int = 30) -> float:
    """Average single-image inference time in milliseconds."""
    model.eval()
    x = torch.randn(1, 3, img_size, img_size, device=device)
    sync = {"cuda": torch.cuda.synchronize, "mps": torch.mps.synchronize}.get(device.type, lambda: None)
    for _ in range(5):
        model(x)
    sync()
    t0 = time.perf_counter()
    for _ in range(runs):
        model(x)
    sync()
    return (time.perf_counter() - t0) / runs * 1000


@dataclass
class TrainConfig:
    epochs: int
    lr: float
    weight_decay: float
    patience: int
    freeze_backbone: bool


def train_one(model, train_loader, val_loader, class_weights, device, cfg: TrainConfig, desc: str):
    criterion = nn.CrossEntropyLoss(weight=class_weights.to(device))
    params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(params, lr=cfg.lr, weight_decay=cfg.weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=cfg.epochs)

    best_f1, best_state, best_epoch, bad_epochs = -1.0, None, 0, 0
    history = []
    for epoch in range(1, cfg.epochs + 1):
        model.train()
        running, n = 0.0, 0
        for x, y in tqdm(train_loader, desc=f"{desc} ep{epoch}", leave=False):
            x, y = x.to(device), y.to(device)
            optimizer.zero_grad()
            loss = criterion(model(x), y)
            loss.backward()
            optimizer.step()
            running += loss.item() * len(y)
            n += len(y)
        scheduler.step()

        y_val, p_val = predict(model, val_loader, device)
        val_m = compute_metrics(y_val, p_val)
        history.append({"epoch": epoch, "train_loss": running / n, **{f"val_{k}": v for k, v in val_m.items()}})
        print(f"  {desc} ep{epoch:02d}  loss={running / n:.4f}  val_acc={val_m['accuracy']:.3f}  val_f1={val_m['f1']:.3f}")

        if val_m["f1"] > best_f1:
            best_f1, best_epoch, bad_epochs = val_m["f1"], epoch, 0
            best_state = copy.deepcopy(model.state_dict())
        else:
            bad_epochs += 1
            if bad_epochs >= cfg.patience:
                print(f"  {desc} early stop (no val F1 improvement for {cfg.patience} epochs)")
                break

    model.load_state_dict(best_state)
    return model, best_epoch, history


# --------------------------------------------------------------------------- #
# Main
# --------------------------------------------------------------------------- #
def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data-dir", type=Path, default=Path("data"))
    p.add_argument("--out-dir", type=Path, default=Path("results"))
    p.add_argument("--categories", nargs="*", help="Clothing items to run (default: all found)")
    p.add_argument("--models", nargs="*", default=list(MODEL_ZOO), choices=list(MODEL_ZOO))
    p.add_argument("--epochs", type=int, default=15)
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--img-size", type=int, default=224)
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--weight-decay", type=float, default=1e-4)
    p.add_argument("--patience", type=int, default=4, help="Early stopping patience (epochs)")
    p.add_argument("--val-size", type=float, default=0.15)
    p.add_argument("--test-size", type=float, default=0.15)
    p.add_argument("--freeze-backbone", action="store_true", help="Train only the classification head")
    p.add_argument("--num-workers", type=int, default=2)
    p.add_argument("--device", default=None, help="cuda / mps / cpu (default: auto)")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--save-weights", action="store_true", help="Save best weights per model/category")
    return p.parse_args()


def main():
    args = parse_args()
    device = pick_device(args.device)
    if not args.data_dir.is_dir():
        raise SystemExit(f"Data dir not found: {args.data_dir.resolve()}")

    categories = args.categories or find_categories(args.data_dir)
    if not categories:
        raise SystemExit(f"No <item>/False + <item>/True folders found in {args.data_dir}")

    run_dir = args.out_dir / datetime.now().strftime("%Y%m%d_%H%M%S")
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "config.json").write_text(json.dumps({**vars(args), "device": str(device)}, default=str, indent=2))
    print(f"Device: {device} | categories: {categories} | models: {args.models}\nOutput: {run_dir}\n")

    train_tf, eval_tf = make_transforms(args.img_size)
    cfg = TrainConfig(args.epochs, args.lr, args.weight_decay, args.patience, args.freeze_backbone)
    results, histories = [], []

    for cat in categories:
        samples = collect_samples(args.data_dir / cat)
        counts = np.bincount([s[1] for s in samples], minlength=2)
        print(f"=== {cat}: {len(samples)} images (False={counts[0]}, True={counts[1]}) ===")
        if counts.min() < 3:
            print(f"  skipping {cat}: need at least 3 images per class\n")
            continue

        train, val, test = split_samples(samples, args.val_size, args.test_size, args.seed)
        train_counts = np.bincount([s[1] for s in train], minlength=2)
        class_weights = torch.tensor(len(train) / (2 * train_counts), dtype=torch.float32)
        loader_kw = dict(batch_size=args.batch_size, num_workers=args.num_workers,
                         pin_memory=device.type == "cuda")
        g = torch.Generator().manual_seed(args.seed)
        train_loader = DataLoader(ImageListDataset(train, train_tf), shuffle=True, generator=g, **loader_kw)
        val_loader = DataLoader(ImageListDataset(val, eval_tf), **loader_kw)
        test_loader = DataLoader(ImageListDataset(test, eval_tf), **loader_kw)
        print(f"  split: train={len(train)} val={len(val)} test={len(test)}")

        for name in args.models:
            set_seed(args.seed)
            model = build_model(name, freeze_backbone=args.freeze_backbone).to(device)
            n_params = sum(p.numel() for p in model.parameters())

            t0 = time.perf_counter()
            model, best_epoch, hist = train_one(model, train_loader, val_loader, class_weights,
                                                device, cfg, desc=f"{cat}/{name}")
            train_time = time.perf_counter() - t0

            y_test, p_test = predict(model, test_loader, device)
            m = compute_metrics(y_test, p_test)
            latency = measure_latency(model, device, args.img_size)

            row = {"category": cat, "model": name, **m, "best_epoch": best_epoch,
                   "train_time_s": round(train_time, 1), "latency_ms": round(latency, 2),
                   "params_m": round(n_params / 1e6, 2)}
            results.append(row)
            histories += [{"category": cat, "model": name, **h} for h in hist]
            print(f"  -> {name}: test acc={m['accuracy']:.3f} f1={m['f1']:.3f} auc={m['roc_auc']:.3f} "
                  f"| {train_time:.0f}s train, {latency:.1f} ms/img\n")

            if args.save_weights:
                wdir = run_dir / "weights" / cat
                wdir.mkdir(parents=True, exist_ok=True)
                torch.save(model.state_dict(), wdir / f"{name}.pt")

            # save incrementally so a crash/interrupt keeps finished results
            pd.DataFrame(results).to_csv(run_dir / "results.csv", index=False)
            pd.DataFrame(histories).to_csv(run_dir / "history.csv", index=False)

            del model
            if device.type == "cuda":
                torch.cuda.empty_cache()
            elif device.type == "mps":
                torch.mps.empty_cache()

    if not results:
        raise SystemExit("No results produced.")

    df = pd.DataFrame(results)
    cols = ["category", "model", "accuracy", "precision", "recall", "f1", "roc_auc",
            "train_time_s", "latency_ms", "params_m"]
    print("\n===== RESULTS (test split) =====")
    print(df[cols].sort_values(["category", "f1"], ascending=[True, False]).to_string(index=False, float_format="%.3f"))

    summary = (df.groupby("model")[["accuracy", "f1", "roc_auc", "train_time_s", "latency_ms", "params_m"]]
               .mean().sort_values("f1", ascending=False))
    summary.to_csv(run_dir / "summary.csv")
    print("\n===== MEAN OVER CATEGORIES =====")
    print(summary.to_string(float_format="%.3f"))
    print(f"\nSaved to {run_dir}")


if __name__ == "__main__":
    main()
