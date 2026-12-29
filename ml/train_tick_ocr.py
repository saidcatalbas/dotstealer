"""Train lightweight Scientific Tick-Label Numeric OCR (CRNN + BiLSTM + CTC) -> tick_ocr.onnx.

Input : (B, 1, 32, 128) float32 grayscale tick crop normalized to [-1, 1]
Output: (B, 32, 18) float32 CTC logits over dotstealer.core.ml_constants.OCR_VOCAB
Model size: ~5.2 MB FP32 (~2.6 MB FP16) ONNX, < 2 ms per tick on CPU!

Usage (Google Colab / GPU):
  python ml/train_tick_ocr.py --data data/ocr_dataset --out runs/ocr --epochs 25 --batch 256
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

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from dotstealer.core.ml_constants import (
    OCR_CHAR_TO_IDX,
    OCR_IMG_H,
    OCR_IMG_W,
    OCR_VOCAB,
    ctc_greedy_decode,
    parse_tick_value,
)


class ScientificTickCRNN(nn.Module):
    """Compact CNN + 2-layer BiLSTM + CTC head tuned for scientific axis tick numbers."""

    def __init__(self, num_classes: int = len(OCR_VOCAB)):
        super().__init__()
        self.cnn = nn.Sequential(
            # (1, 32, 128) -> (32, 16, 64)
            nn.Conv2d(1, 32, 3, padding=1, bias=False),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2, 2),

            # -> (64, 8, 32)
            nn.Conv2d(32, 64, 3, padding=1, bias=False),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2, 2),

            # -> (128, 4, 32)  (preserve horizontal resolution T=32!)
            nn.Conv2d(64, 128, 3, padding=1, bias=False),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.Conv2d(128, 128, 3, padding=1, bias=False),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.MaxPool2d((2, 1), (2, 1)),

            # -> (256, 2, 32)
            nn.Conv2d(128, 256, 3, padding=1, bias=False),
            nn.BatchNorm2d(256),
            nn.ReLU(inplace=True),
            nn.MaxPool2d((2, 1), (2, 1)),

            # -> (256, 1, 32)
            nn.Conv2d(256, 256, (2, 1), padding=0, bias=False),
            nn.BatchNorm2d(256),
            nn.ReLU(inplace=True),
        )
        self.rnn = nn.LSTM(
            input_size=256,
            hidden_size=128,
            num_layers=2,
            bidirectional=True,
            batch_first=True,
            dropout=0.10,
        )
        self.head = nn.Linear(256, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        feat = self.cnn(x)                 # (B, 256, 1, 32)
        feat = feat.squeeze(2).permute(0, 2, 1)  # (B, 32, 256)
        seq, _ = self.rnn(feat)            # (B, 32, 256)
        logits = self.head(seq)            # (B, 32, C)
        return logits


class ShardOCRDataset(Dataset):
    def __init__(self, images: np.ndarray, labels: np.ndarray, augment: bool = True):
        self.images = images
        self.labels = labels
        self.augment = augment

    def __len__(self) -> int:
        return len(self.images)

    def __getitem__(self, idx: int):
        img = self.images[idx].astype(np.float32) / 255.0
        if self.augment:
            if random.random() < 0.35:
                # Slight brightness/contrast jitter
                alpha = random.uniform(0.82, 1.18)
                beta = random.uniform(-0.08, 0.08)
                img = np.clip((img - 0.5) * alpha + 0.5 + beta, 0.0, 1.0)
            if random.random() < 0.25:
                # Subtle Gaussian sensor/compression noise
                img = np.clip(img + np.random.normal(0.0, 0.025, size=img.shape).astype(np.float32), 0.0, 1.0)
            if random.random() < 0.30:
                # Small +/- 2 px horizontal or vertical shift
                dx = random.randint(-2, 3)
                dy = random.randint(-2, 2)
                img = np.roll(np.roll(img, dy, axis=0), dx, axis=1)
        norm = (img - 0.5) / 0.5
        text = str(self.labels[idx])
        target = [OCR_CHAR_TO_IDX[c] for c in text if c in OCR_CHAR_TO_IDX and c != "<blank>"]
        return torch.from_numpy(norm[None, :, :]), torch.tensor(target, dtype=torch.long), text


def collate_ctc(batch):
    imgs = torch.stack([b[0] for b in batch], dim=0)
    targets = torch.cat([b[1] for b in batch], dim=0)
    lengths = torch.tensor([len(b[1]) for b in batch], dtype=torch.long)
    texts = [b[2] for b in batch]
    return imgs, targets, lengths, texts


@torch.no_grad()
def evaluate_ocr(model: nn.Module, loader: DataLoader, device: torch.device) -> tuple[float, float]:
    model.eval()
    exact_ok = 0
    num_ok = 0
    total = 0
    for imgs, _, _, texts in loader:
        imgs = imgs.to(device, non_blocking=True)
        logits = model(imgs).cpu().numpy()
        for lg, gt_txt in zip(logits, texts):
            pred_txt, _ = ctc_greedy_decode(lg)
            total += 1
            if pred_txt == gt_txt:
                exact_ok += 1
                num_ok += 1
            else:
                v_gt = parse_tick_value(gt_txt)
                v_pr = parse_tick_value(pred_txt)
                if v_gt is not None and v_pr is not None and abs(v_gt - v_pr) <= 1e-6 * max(1.0, abs(v_gt)):
                    num_ok += 1
    return exact_ok / max(1, total), num_ok / max(1, total)


def export_onnx(model: nn.Module, onnx_path: str) -> None:
    import inspect
    model_cpu = model.eval().cpu()
    dummy = torch.randn(1, 1, OCR_IMG_H, OCR_IMG_W, dtype=torch.float32)
    os.makedirs(os.path.dirname(os.path.abspath(onnx_path)), exist_ok=True)
    kw = dict(
        input_names=["crop"],
        output_names=["logits"],
        dynamic_axes={"crop": {0: "batch"}, "logits": {0: "batch"}},
        opset_version=17,
        do_constant_folding=True,
    )
    if "dynamo" in inspect.signature(torch.onnx.export).parameters:
        kw["dynamo"] = False
    torch.onnx.export(model_cpu, dummy, onnx_path, **kw)
    size_mb = os.path.getsize(onnx_path) / (1024 * 1024)
    print(f"[ocr_export] Exported ONNX: {onnx_path} ({size_mb:.2f} MB)")

    try:
        import onnxruntime as ort
        sess = ort.InferenceSession(onnx_path, providers=["CPUExecutionProvider"])
        with torch.no_grad():
            pt_out = model_cpu(dummy).numpy()
        ort_out = sess.run(None, {"crop": dummy.numpy()})[0]
        print(f"[ocr_export] ONNX parity max_diff = {float(np.max(np.abs(pt_out - ort_out))):.6f}")
    except Exception as e:
        print(f"[ocr_export] Parity check skipped ({e})")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", type=str, required=True, help="Directory with shard_*.npz files")
    ap.add_argument("--out", type=str, required=True, help="Output directory")
    ap.add_argument("--epochs", type=int, default=25)
    ap.add_argument("--batch", type=int, default=256)
    ap.add_argument("--lr", type=float, default=2.0e-3)
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    os.makedirs(args.out, exist_ok=True)

    shards = sorted(glob.glob(os.path.join(args.data, "shard_*.npz")))
    if not shards:
        raise RuntimeError(f"No shard_*.npz found in {args.data}")

    imgs_all, lbls_all = [], []
    for sp in shards:
        d = np.load(sp)
        imgs_all.append(d["images"])
        lbls_all.append(d["labels"])
    images = np.concatenate(imgs_all, axis=0)
    labels = np.concatenate(lbls_all, axis=0)
    n_total = len(images)

    perm = np.random.permutation(n_total)
    n_val = max(200, min(8000, int(round(n_total * 0.05))))
    val_idx = perm[:n_val]
    tr_idx = perm[n_val:]
    print(f"[ocr_train] Loaded {n_total} crops ({len(shards)} shards) -> Train={len(tr_idx)} | Val={len(val_idx)}")

    train_ds = ShardOCRDataset(images[tr_idx], labels[tr_idx], augment=True)
    val_ds = ShardOCRDataset(images[val_idx], labels[val_idx], augment=False)
    train_loader = DataLoader(train_ds, batch_size=args.batch, shuffle=True, num_workers=args.workers, collate_fn=collate_ctc, pin_memory=True, drop_last=True)
    val_loader = DataLoader(val_ds, batch_size=args.batch, shuffle=False, num_workers=args.workers, collate_fn=collate_ctc, pin_memory=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = ScientificTickCRNN(num_classes=len(OCR_VOCAB)).to(device)
    ctc_loss = nn.CTCLoss(blank=0, zero_infinity=True)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.OneCycleLR(
        optimizer, max_lr=args.lr, epochs=args.epochs, steps_per_epoch=max(1, len(train_loader))
    )

    best_acc = 0.0
    best_ckpt = os.path.join(args.out, "best_tick_ocr.pt")

    for ep in range(1, args.epochs + 1):
        model.train()
        t0 = time.time()
        loss_sum = 0.0
        for imgs, targets, target_lens, _ in train_loader:
            imgs = imgs.to(device, non_blocking=True)
            targets = targets.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)

            logits = model(imgs)                      # (B, T, C)
            log_probs = F.log_softmax(logits, dim=-1).permute(1, 0, 2)  # (T, B, C)
            in_lens = torch.full((imgs.size(0),), logits.size(1), dtype=torch.long, device=device)
            loss = ctc_loss(log_probs, targets, in_lens, target_lens.to(device))

            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            optimizer.step()
            scheduler.step()
            loss_sum += float(loss.item())

        exact_acc, num_acc = evaluate_ocr(model, val_loader, device)
        print(
            f"[Ep {ep:02d}/{args.epochs}] loss={loss_sum/max(1,len(train_loader)):.4f} | "
            f"exact_acc={exact_acc*100:.2f}% | float_acc={num_acc*100:.2f}% | {time.time()-t0:.1f}s"
        )
        if num_acc >= best_acc:
            best_acc = num_acc
            torch.save({"epoch": ep, "model": model.state_dict(), "best_acc": best_acc}, best_ckpt)

    ckpt = torch.load(best_ckpt, map_location="cpu", weights_only=False)
    model.cpu().load_state_dict(ckpt["model"])
    onnx_out = os.path.join(args.out, "tick_ocr.onnx")
    export_onnx(model, onnx_out)
    print(f"[ocr_train] DONE! Best Val Float Accuracy = {best_acc*100:.2f}% -> {onnx_out}")


if __name__ == "__main__":
    main()
