"""Train SegFormer-B0 (5-class scientific plot parser) and export to CPU-ready ONNX.

Classes (from dotstealer.core.ml_constants):
  0: background   1: data_curve   2: data_bar   3: text_legend   4: ref_line

Usage (Google Colab / GPU):
  python ml/train_segformer.py --data data/seg_dataset --out runs/seg --epochs 35 --batch 16
"""

from __future__ import annotations

import argparse
import glob
import os
from pathlib import Path
import random
import sys
import time
import numpy as np
from PIL import Image, ImageEnhance

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from dotstealer.core.ml_constants import (
    IMAGENET_MEAN,
    IMAGENET_STD,
    SEG_CLASS_NAMES,
    SEG_INPUT_SIZE,
    SEG_NUM_CLASSES,
)


class PlotSegDataset(Dataset):
    def __init__(self, pairs: list[tuple[str, str]], img_size: int = SEG_INPUT_SIZE, augment: bool = True):
        self.pairs = pairs
        self.img_size = img_size
        self.augment = augment

    def __len__(self) -> int:
        return len(self.pairs)

    def __getitem__(self, idx: int):
        img_path, msk_path = self.pairs[idx]
        im = Image.open(img_path).convert("RGB")
        mk = Image.open(msk_path).convert("L")

        # Light geometry/photometric augmentation (NO horizontal flip so text orientation stays natural!)
        if self.augment:
            if random.random() < 0.35:
                # Slight random crop (92..100%) to handle slight spine-bbox offset
                w, h = im.size
                cw = int(w * random.uniform(0.92, 1.0))
                ch = int(h * random.uniform(0.92, 1.0))
                x0 = random.randint(0, max(0, w - cw))
                y0 = random.randint(0, max(0, h - ch))
                im = im.crop((x0, y0, x0 + cw, y0 + ch))
                mk = mk.crop((x0, y0, x0 + cw, y0 + ch))
            if random.random() < 0.40:
                im = ImageEnhance.Brightness(im).enhance(random.uniform(0.86, 1.12))
                im = ImageEnhance.Contrast(im).enhance(random.uniform(0.86, 1.18))

        im = im.resize((self.img_size, self.img_size), Image.Resampling.BILINEAR)
        mk = mk.resize((self.img_size, self.img_size), Image.Resampling.NEAREST)

        arr = np.asarray(im, dtype=np.float32) / 255.0
        arr = (arr - IMAGENET_MEAN) / IMAGENET_STD
        x = torch.from_numpy(np.transpose(arr, (2, 0, 1)).copy())
        y = torch.from_numpy(np.asarray(mk, dtype=np.int64).copy())
        return x, y


class SegFormerExportWrapper(nn.Module):
    """Wraps HuggingFace SegformerForSemanticSegmentation with built-in upsampling to 512x512."""

    def __init__(self, hf_model: nn.Module, out_size: int = SEG_INPUT_SIZE):
        super().__init__()
        self.model = hf_model
        self.out_size = out_size

    def forward(self, pixel_values: torch.Tensor) -> torch.Tensor:
        out = self.model(pixel_values=pixel_values)
        logits = out.logits  # (B, C, H/4, W/4)
        return F.interpolate(
            logits,
            size=(self.out_size, self.out_size),
            mode="bilinear",
            align_corners=False,
        )


def soft_dice_loss(logits: torch.Tensor, targets: torch.Tensor, eps: float = 1e-5) -> torch.Tensor:
    probs = F.softmax(logits, dim=1)
    oh = F.one_hot(targets.clamp(0, SEG_NUM_CLASSES - 1), num_classes=SEG_NUM_CLASSES)
    oh = oh.permute(0, 3, 1, 2).float()
    # Emphasize foreground classes 1..4 so thin curves/text/ref-lines converge crisply
    probs_fg = probs[:, 1:]
    oh_fg = oh[:, 1:]
    inter = (probs_fg * oh_fg).sum(dim=(0, 2, 3))
    denom = probs_fg.sum(dim=(0, 2, 3)) + oh_fg.sum(dim=(0, 2, 3))
    dice = (2.0 * inter + eps) / (denom + eps)
    return 1.0 - dice.mean()


@torch.no_grad()
def evaluate_miou(model: nn.Module, loader: DataLoader, device: torch.device) -> tuple[float, dict[int, float]]:
    model.eval()
    inter = np.zeros(SEG_NUM_CLASSES, dtype=np.float64)
    union = np.zeros(SEG_NUM_CLASSES, dtype=np.float64)
    for x, y in loader:
        x = x.to(device, non_blocking=True)
        logits = model(x)
        pred = torch.argmax(logits, dim=1).cpu().numpy()
        gt = y.numpy()
        for c in range(SEG_NUM_CLASSES):
            p_c = pred == c
            g_c = gt == c
            inter[c] += np.logical_and(p_c, g_c).sum()
            union[c] += np.logical_or(p_c, g_c).sum()
    ious = {c: float(inter[c] / max(1.0, union[c])) for c in range(SEG_NUM_CLASSES)}
    miou = float(np.mean(list(ious.values())))
    return miou, ious


def export_onnx(model: nn.Module, onnx_path: str, img_size: int = SEG_INPUT_SIZE) -> None:
    import inspect
    model_cpu = model.eval().cpu()
    dummy = torch.randn(1, 3, img_size, img_size, dtype=torch.float32)
    os.makedirs(os.path.dirname(os.path.abspath(onnx_path)), exist_ok=True)

    kw = dict(
        input_names=["image"],
        output_names=["logits"],
        opset_version=17,
        do_constant_folding=True,
    )
    if "dynamo" in inspect.signature(torch.onnx.export).parameters:
        kw["dynamo"] = False
    torch.onnx.export(model_cpu, dummy, onnx_path, **kw)
    size_mb = os.path.getsize(onnx_path) / (1024 * 1024)
    print(f"[seg_export] Exported FP32 ONNX: {onnx_path} ({size_mb:.2f} MB)")

    # Verify numerical parity and CPU latency with onnxruntime
    try:
        import onnxruntime as ort
        sess = ort.InferenceSession(onnx_path, providers=["CPUExecutionProvider"])
        with torch.no_grad():
            pt_out = model_cpu(dummy).numpy()
        t0 = time.time()
        ort_out = sess.run(None, {"image": dummy.numpy()})[0]
        dt_ms = (time.time() - t0) * 1000.0
        max_diff = float(np.max(np.abs(pt_out - ort_out)))
        print(f"[seg_export] ONNX Runtime CPU check: max_diff={max_diff:.6f} | cpu_latency={dt_ms:.1f} ms")
    except Exception as e:
        print(f"[seg_export] Warning: ONNX parity check skipped ({e})")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", type=str, required=True, help="Dataset dir containing images/ and masks/")
    ap.add_argument("--out", type=str, required=True, help="Output dir for checkpoints and plot_seg.onnx")
    ap.add_argument("--epochs", type=int, default=35)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--lr", type=float, default=6e-4)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--backbone", type=str, default="nvidia/mit-b0")
    ap.add_argument("--resume", type=str, default="")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

    os.makedirs(args.out, exist_ok=True)
    img_paths = sorted(glob.glob(os.path.join(args.data, "images", "*.png")))
    pairs = []
    for ip in img_paths:
        mp = os.path.join(args.data, "masks", os.path.basename(ip))
        if os.path.exists(mp):
            pairs.append((ip, mp))
    if len(pairs) < 20:
        raise RuntimeError(f"Found only {len(pairs)} image/mask pairs in {args.data}")

    random.shuffle(pairs)
    n_val = max(20, int(round(len(pairs) * 0.08)))
    val_pairs = pairs[:n_val]
    train_pairs = pairs[n_val:]
    print(f"[seg_train] Train={len(train_pairs)} | Val={len(val_pairs)} | Backbone={args.backbone}")

    train_ds = PlotSegDataset(train_pairs, SEG_INPUT_SIZE, augment=True)
    val_ds = PlotSegDataset(val_pairs, SEG_INPUT_SIZE, augment=False)
    train_loader = DataLoader(train_ds, batch_size=args.batch, shuffle=True, num_workers=args.workers, pin_memory=True, drop_last=True)
    val_loader = DataLoader(val_ds, batch_size=args.batch, shuffle=False, num_workers=args.workers, pin_memory=True)

    from transformers import SegformerForSemanticSegmentation
    hf_model = SegformerForSemanticSegmentation.from_pretrained(
        args.backbone,
        num_labels=SEG_NUM_CLASSES,
        ignore_mismatched_sizes=True,
    )
    model = SegFormerExportWrapper(hf_model, out_size=SEG_INPUT_SIZE)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)

    # Emphasize thin foreground classes (curves, text, ref_lines) over dominant white background
    ce_weights = torch.tensor([0.30, 2.50, 1.40, 2.20, 3.00], device=device, dtype=torch.float32)
    ce_loss_fn = nn.CrossEntropyLoss(weight=ce_weights)

    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs, eta_min=1e-5)

    use_amp = device.type == "cuda"
    amp_dtype = torch.bfloat16 if (use_amp and torch.cuda.is_bf16_supported()) else torch.float16
    scaler = torch.amp.GradScaler("cuda", enabled=(use_amp and amp_dtype == torch.float16))

    start_ep = 1
    best_miou = 0.0
    if args.resume and os.path.exists(args.resume):
        ckpt = torch.load(args.resume, map_location=device, weights_only=False)
        model.load_state_dict(ckpt["model"])
        optimizer.load_state_dict(ckpt["optimizer"])
        start_ep = int(ckpt.get("epoch", 0)) + 1
        best_miou = float(ckpt.get("best_miou", 0.0))
        print(f"[seg_train] Resumed from epoch {start_ep - 1} (best mIoU={best_miou:.4f})")

    best_ckpt = os.path.join(args.out, "best_segformer.pt")
    last_ckpt = os.path.join(args.out, "last_segformer.pt")

    for ep in range(start_ep, args.epochs + 1):
        model.train()
        t0 = time.time()
        loss_sum = 0.0
        for step, (x, y) in enumerate(train_loader, 1):
            x = x.to(device, non_blocking=True)
            y = y.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", enabled=use_amp, dtype=amp_dtype):
                logits = model(x)
                loss = 0.50 * ce_loss_fn(logits, y) + 0.50 * soft_dice_loss(logits, y)
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            loss_sum += float(loss.item())

        scheduler.step()
        miou, ious = evaluate_miou(model, val_loader, device)
        iou_str = " | ".join(f"{SEG_CLASS_NAMES[c]}={ious[c]:.3f}" for c in range(SEG_NUM_CLASSES))
        print(
            f"[Ep {ep:02d}/{args.epochs}] loss={loss_sum/max(1,len(train_loader)):.4f} | "
            f"mIoU={miou:.4f} ({iou_str}) | {time.time()-t0:.1f}s"
        )

        state = {"epoch": ep, "model": model.state_dict(), "optimizer": optimizer.state_dict(), "best_miou": max(best_miou, miou)}
        torch.save(state, last_ckpt)
        if miou > best_miou:
            best_miou = miou
            torch.save(state, best_ckpt)

    # Load best checkpoint and export final ONNX
    ckpt = torch.load(best_ckpt, map_location="cpu", weights_only=False)
    model.cpu().load_state_dict(ckpt["model"])
    onnx_out = os.path.join(args.out, "plot_seg.onnx")
    export_onnx(model, onnx_out, img_size=SEG_INPUT_SIZE)
    print(f"[seg_train] DONE! Best Val mIoU = {best_miou:.4f} -> {onnx_out}")


if __name__ == "__main__":
    main()
