import os
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"
os.environ["TF_ENABLE_ONEDNN_OPTS"] = "0"

import warnings
warnings.filterwarnings("ignore", category=UserWarning)
warnings.filterwarnings("ignore", category=FutureWarning)

import time, random
import numpy as np
from pathlib import Path

import torch
import torch.nn as nn
import torch.optim as optim
from torch.amp import GradScaler
from torch.utils.tensorboard import SummaryWriter
from tqdm import tqdm
import torch.nn.functional as F
import segmentation_models_pytorch as smp

from dataset import build_dataloader                                          # 你的 dataset.py:contentReference[oaicite:2]{index=2}
from utils import mean_iou, SegmentationMetricMeter                      # 只保留 mIoU 的工具

# ------------------------- 0. DeepLabV3+ 建構 ------------------------- #
def build_deeplab_backbone(
        encoder_name: str = "mobilenet_v2",
        num_classes: int = 10,
        in_channels: int = 3,
        encoder_weights: str | None = "imagenet",
        freeze_encoder: bool = False
    ) -> nn.Module:
    model = smp.DeepLabV3Plus(
        encoder_name=encoder_name,
        encoder_weights=encoder_weights,
        in_channels=in_channels,
        classes=num_classes,
    )
    if freeze_encoder:
        for p in model.encoder.parameters():
            p.requires_grad_(False)
    return model

# ------------------------- 1. 超參數設定 ------------------------- #
ROOT          = "dataset"
TRAIN_LIST    = "dataset/train.txt"
VAL_LIST      = "dataset/val.txt"

EPOCHS        = 5
BATCH_TRAIN   = 8
BATCH_VAL     = 8
NUM_WORKERS   = 2

NUM_CLASSES   = 10
IGNORE_INDEX  = 255

DEVICE        = "cuda:0"
LOGDIR        = "checkpoints"
SAVE_DIR      = "weights"

ENCODER_NAME  = "mobilenet_v2"
IMG_SIZE      = (512, 512)

# 兩階段：先凍結 encoder 熱身，再解凍
FREEZE_WARMUP_EPOCHS = 10
INITIAL_FREEZE       = False

# 優化器 & LR
OPTIMIZER_TYPE = "adamw"   # "adamw" or "sgd"
ADAMW_LR      = 3e-4
ADAMW_WD      = 1e-4
SGD_BASE_LR   = 5e-3
SGD_MOMENTUM  = 0.9
SGD_WEIGHT_DECAY = 1e-4
POLY_POWER    = 0.9

# 調度：Warmup → Cosine/Poly
WARMUP_EPOCHS = 8

# 驗證時增強（可關）
USE_TTA       = True
TTA_SCALES    = [0.5, 0.75, 1.0, 1.25, 1.5]
TTA_HFLIP     = True

# 早停（以 val loss）
EARLY_PATIENCE   = 20
EARLY_MIN_DELTA  = 1e-4

# 梯度裁剪
CLIP_GRAD_NORM = 1.0

# ------------------------- 1.1 AMP 設定 ------------------------- #
AMP_DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
AMP_DTYPE  = (
    torch.bfloat16
    if (torch.cuda.is_available() and torch.cuda.get_device_capability(0)[0] >= 8)
    else torch.float16
)
USE_SCALER = (AMP_DTYPE == torch.float16)

# ------------------------- 1.2 隨機種子 ------------------------- #
torch.manual_seed(42)
np.random.seed(42)
random.seed(42)

# ------------------------- 2. 早停機制 ------------------------- #
class EarlyStopping:
    def __init__(self, patience=20, min_delta=1e-4):
        self.patience = patience
        self.min_delta = min_delta
        self.best = float("inf")
        self.count = 0
    def step(self, val_loss: float) -> bool:
        improved = val_loss < (self.best - self.min_delta)
        if improved:
            self.best = val_loss
            self.count = 0
        else:
            self.count += 1
        return (not improved) and (self.count >= self.patience)

# ------------------------- 3. LR 調度器 ------------------------- #
def build_warmup_poly_scheduler(optimizer, total_epochs, warmup_epochs=WARMUP_EPOCHS, power=POLY_POWER):
    def lr_lambda(epoch):
        if epoch < warmup_epochs:
            return float(epoch + 1) / float(max(1, warmup_epochs))
        t = (epoch - warmup_epochs) / float(max(1, total_epochs - warmup_epochs))
        return (1.0 - t) ** power
    return optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=lr_lambda)

def build_warmup_cosine_scheduler(optimizer, total_epochs, warmup_epochs=WARMUP_EPOCHS):
    def lr_lambda(epoch):
        if epoch < warmup_epochs:
            return float(epoch + 1) / float(max(1, warmup_epochs))
        t = (epoch - warmup_epochs) / float(max(1, total_epochs - warmup_epochs))
        return 0.5 * (1 + np.cos(np.pi * t))
    return optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=lr_lambda)

# ------------------------- 4. 主訓練流程 ------------------------- #
def main():
    device = torch.device(DEVICE if torch.cuda.is_available() else "cpu")

    # 輸出目錄
    base_dir = Path(__file__).resolve().parent
    save_root = base_dir / SAVE_DIR
    save_root.mkdir(parents=True, exist_ok=True)
    log_root = base_dir / LOGDIR
    time_tag = time.strftime("%Y%m%d_%H%M%S")
    run_tag = f"{time_tag}_{ENCODER_NAME}"
    log_path = log_root / run_tag
    for p in (log_root, log_path):
        p.mkdir(parents=True, exist_ok=True)
    writer = SummaryWriter(str(log_path), filename_suffix=f"_{ENCODER_NAME}")

    # DataLoader（沿用你的 dataset.py）
    train_loader = build_dataloader(TRAIN_LIST, ROOT, BATCH_TRAIN, shuffle=True,
                                    num_workers=NUM_WORKERS, drop_last=True,
                                    augment=True, out_size=IMG_SIZE)
    val_loader   = build_dataloader(VAL_LIST, ROOT, BATCH_VAL, shuffle=False,
                                    num_workers=NUM_WORKERS, augment=False,
                                    out_size=IMG_SIZE)

    # 模型
    model = build_deeplab_backbone(encoder_name=ENCODER_NAME,
                                   num_classes=NUM_CLASSES,
                                   encoder_weights="imagenet",
                                   freeze_encoder=INITIAL_FREEZE).to(device)

    # Loss / Optimizer / Scheduler / AMP
    criterion = nn.CrossEntropyLoss(ignore_index=IGNORE_INDEX)
    if OPTIMIZER_TYPE.lower() == "adamw":
        optimizer = optim.AdamW(model.parameters(), lr=ADAMW_LR, weight_decay=ADAMW_WD)
        scheduler = build_warmup_cosine_scheduler(optimizer, total_epochs=EPOCHS, warmup_epochs=WARMUP_EPOCHS)
    elif OPTIMIZER_TYPE.lower() == "sgd":
        optimizer = optim.SGD(model.parameters(), lr=SGD_BASE_LR, momentum=SGD_MOMENTUM,
                              weight_decay=SGD_WEIGHT_DECAY, nesterov=True)
        scheduler = build_warmup_poly_scheduler(optimizer, total_epochs=EPOCHS, warmup_epochs=WARMUP_EPOCHS)
    else:
        raise ValueError("OPTIMIZER_TYPE must be 'adamw' or 'sgd'")
    scaler = GradScaler(enabled=USE_SCALER)

    best_miou = 0.0
    early_stop = EarlyStopping(patience=EARLY_PATIENCE, min_delta=EARLY_MIN_DELTA)

    for epoch in range(1, EPOCHS + 1):
        # 熱身期後解凍 encoder
        if INITIAL_FREEZE and epoch == (FREEZE_WARMUP_EPOCHS + 1):
            for p in model.encoder.parameters():
                p.requires_grad_(True)
            print(f"[INFO] Unfreeze encoder at epoch {epoch} → fine-tune all layers.")

        train_loss = train_epoch(model, train_loader, criterion, optimizer, device, epoch, scaler)
        val_loss, val_miou = validate(model, val_loader, criterion, device, epoch)
        scheduler.step()

        # TensorBoard：只記錄 loss + mIoU + LR
        writer.add_scalar("Loss/train", train_loss, epoch)
        writer.add_scalar("Loss/val",   val_loss,   epoch)
        writer.add_scalar("Metrics/mIoU", val_miou, epoch)
        if hasattr(optimizer, "param_groups"):
            writer.add_scalar("LR", optimizer.param_groups[0]["lr"], epoch)

        print(f"[{epoch:03d}] Train {train_loss:.4f} | Val {val_loss:.4f} | mIoU {val_miou:.4f}")

        # 以最高 mIoU 存最佳模型
        if val_miou > best_miou:
            best_miou = val_miou
            best_path = save_root / f"best_{time_tag}_{ENCODER_NAME}.pth"
            torch.save(model.state_dict(), best_path)
            print(f" ✓ Save best → {best_path} (mIoU ↑ {best_miou:.4f})")

        # 早停（以 val loss）
        if early_stop.step(val_loss):
            print(f"Early stopping at epoch {epoch} (best val loss = {early_stop.best:.4f})")
            break

    print("訓練完成，最佳 mIoU =", best_miou)
    writer.close()

    # 方便你整理 tfevents 檔名
    try:
        event_files = sorted((log_path).glob("events.out.tfevents.*"), key=lambda p: p.stat().st_mtime, reverse=True)
        if event_files:
            src = event_files[0]
            dst = log_path / f"events_{run_tag}.tfevents"
            if dst.exists(): dst.unlink()
            src.rename(dst)
            print(f"Renamed TensorBoard file → {dst}")
    except Exception as e:
        print(f"[WARN] Rename tfevents failed: {e}")

# ------------------------- 5. 訓練迴圈 ------------------------- #
def train_epoch(model, loader, criterion, optimizer, device, epoch, scaler: GradScaler):
    model.train()
    total_loss = 0.0
    pbar = tqdm(loader, desc=f"Train {epoch:03d}", ncols=120)

    for imgs, masks in pbar:
        imgs, masks = imgs.to(device, non_blocking=True), masks.to(device, non_blocking=True)
        optimizer.zero_grad(set_to_none=True)

        with torch.autocast(device_type=AMP_DEVICE, dtype=AMP_DTYPE):
            logits = model(imgs)
            loss   = criterion(logits, masks)

        if USE_SCALER:
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=CLIP_GRAD_NORM)
            scaler.step(optimizer); scaler.update()
        else:
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=CLIP_GRAD_NORM)
            optimizer.step()

        total_loss += loss.item() * imgs.size(0)
        pbar.set_postfix(loss=f"{loss.item():.4f}")

    return total_loss / len(loader.dataset)

# ------------------------- 6. 驗證迴圈（僅 mIoU） ------------------------- #
@torch.no_grad()
def validate(model, loader, criterion, device, epoch):
    model.eval()
    total_loss = 0.0
    pbar = tqdm(loader, desc=f"Val   {epoch:03d}", ncols=120)

    # 只用 mIoU Meter（沿用「跨批次累積」概念）
    meter = SegmentationMetricMeter(num_classes=NUM_CLASSES, ignore_index=IGNORE_INDEX)

    for imgs, masks in pbar:
        imgs, masks = imgs.to(device, non_blocking=True), masks.to(device, non_blocking=True)

        with torch.autocast(device_type=AMP_DEVICE, dtype=AMP_DTYPE):
            logits = model(imgs)
            loss   = criterion(logits, masks)
        total_loss += loss.item() * imgs.size(0)

        # 評估 logits（可選用 TTA）
        if USE_TTA:
            logits_eval = tta_logits(model, imgs)
        else:
            with torch.autocast(device_type=AMP_DEVICE, dtype=AMP_DTYPE):
                logits_eval = model(imgs)

        meter.update(logits_eval, masks)

        # 進度列顯示（為了速度，直接 batch mIoU 粗估）
        batch_pred = logits_eval.argmax(1)
        batch_miou = mean_iou(batch_pred, masks, num_classes=NUM_CLASSES, ignore_index=IGNORE_INDEX)
        pbar.set_postfix(loss=f"{loss.item():.4f}", mIoU=f"{batch_miou:.3f}")

    val_metrics = meter.compute()   # {"mIoU": x}
    avg_loss = total_loss / len(loader.dataset)
    return avg_loss, val_metrics["mIoU"]

# ------------------------- 7. 測試時增強 (TTA) ------------------------- #
def tta_logits(model, imgs):
    B, _, H, W = imgs.shape
    logits_acc, count = None, 0
    for s in TTA_SCALES:
        new_h = int(round(H * s)); new_w = int(round(W * s))
        resized = F.interpolate(imgs, size=(new_h, new_w), mode="bilinear", align_corners=False)
        with torch.autocast(device_type=AMP_DEVICE, dtype=AMP_DTYPE):
            logits_s = model(resized)
        logits_s = F.interpolate(logits_s, size=(H, W), mode="bilinear", align_corners=False)
        logits_acc = logits_s if logits_acc is None else (logits_acc + logits_s)
        count += 1
        if TTA_HFLIP:
            resized_flip = torch.flip(resized, dims=[3])
            with torch.autocast(device_type=AMP_DEVICE, dtype=AMP_DTYPE):
                logits_sf = model(resized_flip)
            logits_sf = torch.flip(logits_sf, dims=[3])
            logits_sf = F.interpolate(logits_sf, size=(H, W), mode="bilinear", align_corners=False)
            logits_acc += logits_sf
            count += 1
    return logits_acc / float(count)

# ------------------------- 8. 入口 ------------------------- #
if __name__ == "__main__":
    torch.multiprocessing.freeze_support()
    main()