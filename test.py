from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from tqdm import tqdm

# test.py must sit next to train.py: the model and helpers are imported from it.
sys.path.insert(0, str(Path(__file__).resolve().parent))
from train import (CHANNELS, IMG_SIZE, MyCustomModel, binarize,  # noqa: E402
                   build_mask_index, count_params, find_mask, list_images, load_gray,
                   predict_probs)

TTA_SCALES = (0.875, 1.0, 1.125)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--test_images", type=Path, required=True)
    parser.add_argument("--test_masks", type=Path, default=None,
                        help="Ground-truth masks; used only to copy file names and sizes.")
    parser.add_argument("--model_weight", type=Path, required=True)
    parser.add_argument("--output_path", type=Path, required=True)
    return parser.parse_args()


@torch.no_grad()
def predict_tta(model, x):
    """Average of flip-TTA predictions at several input scales, at the input's size."""
    h, w = x.shape[-2:]
    acc = 0.0
    for s in TTA_SCALES:
        xs = x if s == 1.0 else F.interpolate(x, scale_factor=s, mode="bilinear",
                                              align_corners=False)
        p = predict_probs(model, xs, tta=True)
        if s != 1.0:
            p = F.interpolate(p, size=(h, w), mode="bilinear", align_corners=False)
        acc = acc + p
    return acc / len(TTA_SCALES)


def main() -> None:
    args = parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_amp = device.type == "cuda"

    ckpt = torch.load(args.model_weight, map_location=device)
    if not (isinstance(ckpt, dict) and "model" in ckpt):
        ckpt = {"model": ckpt}  # a plain state_dict
    threshold = float(ckpt.get("threshold", 0.5))
    img_size = int(ckpt.get("img_size", IMG_SIZE))

    model = MyCustomModel(tuple(ckpt.get("channels", CHANNELS))).to(device)
    model.load_state_dict(ckpt["model"])
    model.eval()
    print(f"Trainable parameters: {count_params(model):,} | img_size {img_size} | "
          f"threshold {threshold}")

    index = build_mask_index(args.test_masks) if args.test_masks and args.test_masks.is_dir() \
        else None
    args.output_path.mkdir(parents=True, exist_ok=True)

    for ip in tqdm(list_images(args.test_images), desc="Predicting"):
        full = load_gray(ip)                 # original resolution (512 x 512)
        small = load_gray(ip, img_size)      # what the network sees
        x = torch.from_numpy(small).float().div(255.0)[None, None].to(device)
        with torch.autocast(device_type=device.type, enabled=use_amp):
            probs = predict_tta(model, x)
        probs = F.interpolate(probs.float(), size=full.shape, mode="bilinear",
                              align_corners=False)
        pred = binarize(probs, threshold)[0, 0].cpu().numpy()

        # Save under the ground-truth mask's name and size (e.g. test_mask_12.png).
        mp = find_mask(ip, index) if index is not None else None
        if mp is not None:
            with Image.open(mp) as gt:
                size, out_name = gt.size, Path(mp.name).with_suffix(".png").name
        else:
            size, out_name = (full.shape[1], full.shape[0]), ip.stem + ".png"

        out = Image.fromarray((pred * 255).astype(np.uint8))
        if out.size != size:
            out = out.resize(size, Image.NEAREST)
        out.save(args.output_path / out_name)

    print(f"Saved predictions to {args.output_path}")


if __name__ == "__main__":
    main()