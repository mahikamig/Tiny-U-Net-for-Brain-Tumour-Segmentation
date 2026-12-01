from __future__ import annotations

import argparse
import copy
import math
import os
import random
import re
import time
from pathlib import Path

import albumentations as A
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm

# ----------------------------------------------------------------------------
# Configuration
# ----------------------------------------------------------------------------
CHANNELS = (8, 12, 16, 24, 24)   # width per U-Net level (full, 1/2, 1/4, 1/8, 1/16 res)
IMG_SIZE = 256                   # network input size (data are 512 x 512)
SEED = 7
VAL_FRACTION = 0.1
THRESHOLDS = (0.3, 0.4, 0.5, 0.6, 0.7)
EMA_DECAY = 0.999
LOVASZ_WEIGHT = 0.5
IMG_EXTS = {".png", ".jpg", ".jpeg", ".tif", ".tiff", ".bmp"}


# ----------------------------------------------------------------------------
# Model
# ----------------------------------------------------------------------------
class DSConv(nn.Module):
    """3x3 depthwise conv -> 1x1 pointwise conv -> BatchNorm -> ReLU."""

    def __init__(self, cin: int, cout: int, dilation: int = 1):
        super().__init__()
        self.dw = nn.Conv2d(cin, cin, 3, padding=dilation, dilation=dilation,
                            groups=cin, bias=False)
        self.pw = nn.Conv2d(cin, cout, 1, bias=False)
        self.bn = nn.BatchNorm2d(cout)
        self.act = nn.ReLU(inplace=True)

    def forward(self, x):
        return self.act(self.bn(self.pw(self.dw(x))))


class SharedDSPair(nn.Module):
    """Two DSConvs (dilation d1 then d2) that share ONE set of conv weights; each application
    keeps its own BatchNorm. Same work as two DSConvs for about half the parameters."""

    def __init__(self, c: int, d1: int, d2: int):
        super().__init__()
        self.dw = nn.Conv2d(c, c, 3, padding=d1, dilation=d1, groups=c, bias=False)
        self.pw = nn.Conv2d(c, c, 1, bias=False)
        self.bns = nn.ModuleList([nn.BatchNorm2d(c), nn.BatchNorm2d(c)])
        self.dilations = (d1, d2)

    def forward(self, x):
        for d, bn in zip(self.dilations, self.bns):
            x = F.conv2d(x, self.dw.weight, padding=d, dilation=d, groups=x.shape[1])
            x = F.relu(bn(self.pw(x)))
        return x


class MyCustomModel(nn.Module):
    """Tiny U-Net with depthwise-separable convolutions (6,733 trainable parameters)."""

    def __init__(self, channels=CHANNELS):
        super().__init__()
        ch = list(channels)
        n = len(ch)

        self.stem = nn.Sequential(
            nn.Conv2d(1, ch[0], 3, padding=1, bias=False),
            nn.BatchNorm2d(ch[0]),
            nn.ReLU(inplace=True),
        )

        # Encoder: level 0 at input resolution, every further level after a 2x max-pool.
        self.enc = nn.ModuleList([DSConv(ch[0], ch[0])])
        for i in range(1, n):
            # Dilation enlarges the receptive field at zero parameter cost:
            # bottleneck (1/16 res) uses dilation 2 then 4, the level above 1 then 2.
            d1, d2 = {n - 1: (2, 4), n - 2: (1, 2)}.get(i, (1, 1))
            if i == n - 1 and ch[i - 1] == ch[i]:
                # Bottleneck: two DSConvs (dilation 2, 4) that share one set of weights.
                self.enc.append(SharedDSPair(ch[i], d1, d2))
            else:
                self.enc.append(nn.Sequential(
                    DSConv(ch[i - 1], ch[i], dilation=d1),
                    DSConv(ch[i], ch[i], dilation=d2),
                ))

        # Decoder: 1x1 reduce -> bilinear upsample -> add skip -> DSConv
        self.reduce = nn.ModuleList(
            [nn.Conv2d(ch[i], ch[i - 1], 1, bias=False) for i in range(n - 1, 0, -1)])
        self.dec = nn.ModuleList([DSConv(ch[i - 1], ch[i - 1]) for i in range(n - 1, 0, -1)])

        self.head = nn.Conv2d(ch[0], 1, 1)

    def forward(self, x):
        x = self.stem(x)
        skips = []
        for i, block in enumerate(self.enc):
            if i > 0:
                x = F.max_pool2d(x, 2)
            x = block(x)
            skips.append(x)

        x = skips.pop()                              # bottleneck
        x = x + x.mean(dim=(2, 3), keepdim=True)     # global image context, no parameters
        for reduce, dec in zip(self.reduce, self.dec):
            skip = skips.pop()
            x = F.interpolate(reduce(x), size=skip.shape[-2:], mode="bilinear",
                              align_corners=False)
            x = dec(x + skip)
        return self.head(x)                          # logits, shape (B, 1, H, W)


def count_params(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


# ----------------------------------------------------------------------------
# Data
# ----------------------------------------------------------------------------
def list_images(folder) -> list[Path]:
    return sorted(p for p in Path(folder).iterdir() if p.suffix.lower() in IMG_EXTS)


def _num_key(stem: str):
    nums = re.findall(r"\d+", stem)
    return nums[-1] if nums else None


def build_mask_index(mask_dir) -> dict:
    masks = list_images(mask_dir)
    by_num: dict = {}
    for p in masks:
        by_num.setdefault(_num_key(p.stem), []).append(p)
    return {"all": masks,
            "name": {p.name: p for p in masks},
            "stem": {p.stem: p for p in masks},
            "num": by_num}


def find_mask(img: Path, index: dict):
    """Match an image to its mask: same name / same stem / 'mri'->'mask' / same number
    (e.g. train_mri_12.jpg <-> train_mask_12.png)."""
    m = (index["name"].get(img.name) or index["stem"].get(img.stem)
         or index["stem"].get(img.stem + "_mask")
         or index["stem"].get(img.stem.replace("mri", "mask")))
    if m is None:
        cands = index["num"].get(_num_key(img.stem), [])
        if len(cands) == 1:
            m = cands[0]
    return m


def match_masks(image_paths, mask_dir):
    index = build_mask_index(mask_dir)
    pairs = []
    for img in image_paths:
        m = find_mask(img, index)
        if m is None:
            raise FileNotFoundError(f"No mask found for {img.name} in {mask_dir}")
        pairs.append((img, m))
    if pairs:
        print(f"Example pair: {pairs[0][0].name} <-> {pairs[0][1].name}")
    return pairs


def load_gray(path, size: int | None = None) -> np.ndarray:
    """Grayscale uint8 image, optionally resized to size x size (bilinear).
    test.py uses this same function, so train and test preprocessing are identical."""
    im = Image.open(path).convert("L")
    if size and im.size != (size, size):
        im = im.resize((size, size), Image.BILINEAR)
    return np.array(im, dtype=np.uint8)


def load_mask(path, size: int | None = None) -> np.ndarray:
    m = load_gray(path)
    thr = 0 if m.max() <= 1 else 127  # works for 0/1 and 0/255 masks
    m = (m > thr).astype(np.uint8)
    if size and m.shape != (size, size):
        m = (np.array(Image.fromarray(m * 255).resize((size, size), Image.BILINEAR)) > 127)
        m = m.astype(np.uint8)
    return m


class SegDataset(Dataset):
    def __init__(self, images, masks, transform=None):
        self.images, self.masks, self.transform = images, masks, transform

    def __len__(self):
        return len(self.images)

    def __getitem__(self, i):
        img, mask = self.images[i], self.masks[i]
        if self.transform is not None:
            out = self.transform(image=img, mask=mask)
            img, mask = out["image"], out["mask"]
        img = np.ascontiguousarray(img).reshape(img.shape[0], img.shape[1])
        mask = np.ascontiguousarray(mask).reshape(mask.shape[0], mask.shape[1])
        img = torch.from_numpy(img).float().div_(255.0).unsqueeze(0)
        mask = torch.from_numpy(mask).float().unsqueeze(0)
        return img, mask


def train_transform():
    return A.Compose([
        A.HorizontalFlip(p=0.5),
        A.Affine(scale=(0.8, 1.2), translate_percent=(-0.08, 0.08), rotate=(-25, 25), p=0.7),
        A.RandomBrightnessContrast(brightness_limit=0.25, contrast_limit=0.25, p=0.6),
        A.RandomGamma(gamma_limit=(70, 140), p=0.4),
    ])


# ----------------------------------------------------------------------------
# Loss
# ----------------------------------------------------------------------------
def bce_dice_loss(logits, target):
    """BCE + soft Dice computed per image then averaged (matches the per-image mean IoU
    metric: a missed small tumour costs as much as a missed large one)."""
    bce = F.binary_cross_entropy_with_logits(logits, target)
    probs = torch.sigmoid(logits)
    dims = (1, 2, 3)
    inter = (probs * target).sum(dims)
    denom = probs.sum(dims) + target.sum(dims)
    dice = 1 - (2 * inter + 1) / (denom + 1)
    return bce + dice.mean()


def _lovasz_grad(gt_sorted):
    gts = gt_sorted.sum()
    intersection = gts - gt_sorted.cumsum(0)
    union = gts + (1 - gt_sorted).cumsum(0)
    jaccard = 1.0 - intersection / union
    jaccard[1:] = jaccard[1:] - jaccard[:-1]
    return jaccard


def lovasz_hinge(logits, target):
    """Lovasz hinge loss (Berman et al., CVPR 2018), per image, averaged."""
    losses = []
    for lg, gt in zip(logits.float(), target.float()):
        lg, gt = lg.flatten(), gt.flatten()
        signs = 2.0 * gt - 1.0
        errors = 1.0 - lg * signs
        errors_sorted, perm = torch.sort(errors, descending=True)
        losses.append(torch.dot(F.relu(errors_sorted), _lovasz_grad(gt[perm])))
    return torch.stack(losses).mean()


def loss_fn(logits, target):
    return bce_dice_loss(logits, target) + LOVASZ_WEIGHT * lovasz_hinge(logits, target)


# ----------------------------------------------------------------------------
# EMA, prediction helpers, metric
# ----------------------------------------------------------------------------
class EMA:
    """Exponential moving average of the weights; the averaged copy is validated and saved.
    Same architecture, so it adds no parameters to the submitted model."""

    def __init__(self, model: nn.Module, decay: float):
        self.decay = decay
        self.shadow = copy.deepcopy(model).eval()
        for p in self.shadow.parameters():
            p.requires_grad_(False)

    @torch.no_grad()
    def update(self, model: nn.Module, step: int):
        d = min(self.decay, (1 + step) / (10 + step))  # shorter memory at the start
        for e, m in zip(self.shadow.state_dict().values(), model.state_dict().values()):
            if e.dtype.is_floating_point:
                e.mul_(d).add_(m.detach(), alpha=1 - d)
            else:
                e.copy_(m)


def binarize(probs: torch.Tensor, thr: float, fallback: float = 0.5) -> torch.Tensor:
    """probs: (B,1,H,W). Threshold at `thr`. Every image in this dataset contains a tumour,
    so an empty prediction is guaranteed IoU 0: for such an image keep the pixels
    >= fallback * (its max probability) instead."""
    pred = probs > thr
    empty = ~pred.flatten(1).any(1)
    if empty.any():
        pmax = probs.flatten(1).amax(1).view(-1, 1, 1, 1)
        pred = torch.where(empty.view(-1, 1, 1, 1), probs >= fallback * pmax, pred)
    return pred


@torch.no_grad()
def predict_probs(model, x, tta: bool = True):
    """Sigmoid probabilities; with tta=True averaged with the horizontally flipped input."""
    p = torch.sigmoid(model(x).float())
    if tta:
        p_flip = torch.sigmoid(model(torch.flip(x, dims=[-1])).float())
        p = (p + torch.flip(p_flip, dims=[-1])) / 2
    return p


def per_image_iou(pred: torch.Tensor, gt: torch.Tensor) -> torch.Tensor:
    """pred, gt: bool (B,1,H,W). Same per-image IoU as checker.py (both empty -> 1)."""
    inter = (pred & gt).flatten(1).sum(1).float()
    union = (pred | gt).flatten(1).sum(1).float()
    return torch.where(union > 0, inter / union.clamp(min=1), torch.ones_like(union))


@torch.no_grad()
def validate(model, loader, device, use_amp) -> dict:
    """Mean per-image IoU for each threshold, measured at the full mask resolution."""
    model.eval()
    sums = {t: 0.0 for t in THRESHOLDS}
    n = 0
    for x, y in loader:
        x = x.to(device, non_blocking=True)
        y = y.to(device, non_blocking=True).bool()
        with torch.autocast(device_type=device.type, enabled=use_amp):
            probs = predict_probs(model, x)
        if probs.shape[-2:] != y.shape[-2:]:
            probs = F.interpolate(probs, size=y.shape[-2:], mode="bilinear", align_corners=False)
        for t in THRESHOLDS:
            sums[t] += per_image_iou(binarize(probs, t), y).sum().item()
        n += x.size(0)
    return {t: s / max(n, 1) for t, s in sums.items()}


# ----------------------------------------------------------------------------
# Training
# ----------------------------------------------------------------------------
def seed_everything(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def worker_init(_):
    np.random.seed(torch.initial_seed() % 2**32)


def lr_at(progress: float, base_lr: float, min_lr: float = 1e-5, warm: float = 0.03) -> float:
    """Linear warm-up for the first 3 % of the budget, then cosine decay to min_lr."""
    if progress < warm:
        return base_lr * max(progress / warm, 0.01)
    p = min((progress - warm) / (1 - warm), 1.0)
    return min_lr + (base_lr - min_lr) * 0.5 * (1 + math.cos(math.pi * p))


def save_atomic(obj, path: Path):
    """Write to a temporary file, then rename, so a checkpoint is never half-written."""
    tmp = path.with_name(path.name + ".tmp")
    torch.save(obj, tmp)
    os.replace(tmp, path)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--train_images", type=Path, required=True)
    parser.add_argument("--train_masks", type=Path, required=True)
    parser.add_argument("--output_weight", type=Path, required=True)
    # Optional (the defaults are used for the submitted model)
    parser.add_argument("--time_budget_min", type=float, default=100.0,
                        help="Wall-clock budget for the whole script, in minutes.")
    parser.add_argument("--epochs", type=int, default=0,
                        help="Stop after this many epochs (0 = use the time budget only).")
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=3e-3)
    parser.add_argument("--num_workers", type=int, default=None)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    t0 = time.time()
    seed_everything(SEED)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_amp = device.type == "cuda"
    print(f"Device: {device}")

    # ---- load all data into RAM once (images at IMG_SIZE) ----
    pairs = match_masks(list_images(args.train_images), args.train_masks)
    images, masks = [], []
    for ip, mp in tqdm(pairs, desc="Loading data"):
        images.append(load_gray(ip, IMG_SIZE))
        masks.append(load_mask(mp, IMG_SIZE))
    has = np.array([m.any() for m in masks])
    print(f"{len(images)} images | {has.sum()} with tumour | {(~has).sum()} empty")

    # ---- stratified 90/10 train/validation split ----
    rng = np.random.default_rng(SEED)
    val_idx = []
    for flag in (True, False):
        idx = np.where(has == flag)[0]
        rng.shuffle(idx)
        val_idx.extend(idx[: int(round(len(idx) * VAL_FRACTION))].tolist())
    val_set = set(val_idx)
    train_idx = [i for i in range(len(images)) if i not in val_set]
    print(f"Train: {len(train_idx)} | Val: {len(val_idx)}")

    if args.num_workers is not None:
        num_workers = args.num_workers
    else:
        num_workers = 0 if os.name == "nt" else min(4, os.cpu_count() or 1)

    train_ds = SegDataset([images[i] for i in train_idx], [masks[i] for i in train_idx],
                          train_transform())
    # Validation masks are kept at full resolution so val IoU is measured like checker.py.
    val_ds = SegDataset([images[i] for i in val_idx], [load_mask(pairs[i][1]) for i in val_idx])
    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True,
                              num_workers=num_workers, pin_memory=True, drop_last=True,
                              persistent_workers=num_workers > 0, worker_init_fn=worker_init)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False,
                            num_workers=num_workers, pin_memory=True,
                            persistent_workers=num_workers > 0)

    # ---- model / optimiser ----
    model = MyCustomModel().to(device)
    print(f"Trainable parameters: {count_params(model):,} (channels {CHANNELS})")
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    try:
        scaler = torch.amp.GradScaler("cuda", enabled=use_amp)
    except (AttributeError, TypeError):
        scaler = torch.cuda.amp.GradScaler(enabled=use_amp)
    ema = EMA(model, EMA_DECAY)

    args.output_weight.parent.mkdir(parents=True, exist_ok=True)
    train_start = time.time()
    train_budget = max(t0 + args.time_budget_min * 60 - train_start, 1.0)
    total_steps = args.epochs * len(train_loader) if args.epochs else None
    step, epoch, best = 0, 0, -1.0
    done = False

    while not done:
        epoch += 1
        model.train()
        running, seen = 0.0, 0
        pbar = tqdm(train_loader, desc=f"Epoch {epoch}", leave=False)
        for x, y in pbar:
            progress = (time.time() - train_start) / train_budget
            if total_steps:
                progress = max(progress, step / total_steps)
            if progress >= 1.0:
                done = True
                break
            lr = lr_at(progress, args.lr)
            for g in opt.param_groups:
                g["lr"] = lr

            x = x.to(device, non_blocking=True)
            y = y.to(device, non_blocking=True)
            with torch.autocast(device_type=device.type, enabled=use_amp):
                logits = model(x)
            loss = loss_fn(logits.float(), y)

            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            ema.update(model, step)

            step += 1
            running += loss.item() * x.size(0)
            seen += x.size(0)
            pbar.set_postfix(loss=f"{running / seen:.4f}", lr=f"{lr:.2e}")

        if seen == 0:
            break

        scores = validate(ema.shadow, val_loader, device, use_amp)
        t_best = max(scores, key=scores.get)
        print(f"Epoch {epoch:3d} | loss {running / seen:.4f} | val IoU@0.5 {scores[0.5]:.4f} | "
              f"best thr {t_best} -> {scores[t_best]:.4f} | "
              f"{(time.time() - t0) / 60:.1f} min")

        if scores[t_best] > best:
            best = scores[t_best]
            save_atomic({"model": ema.shadow.state_dict(), "threshold": float(t_best),
                         "val_iou": float(best), "epoch": epoch,
                         "channels": list(CHANNELS), "img_size": IMG_SIZE},
                        args.output_weight)
            print(f"  -> saved best checkpoint (val IoU {best:.4f}, thr {t_best})")

        if args.epochs and epoch >= args.epochs:
            done = True

    print(f"Done in {(time.time() - t0) / 60:.1f} min. Best val IoU: {best:.4f}")


if __name__ == "__main__":
    main()