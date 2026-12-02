import os
import json
import random
import argparse
from pathlib import Path
from typing import Dict, List

import cv2
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
import albumentations as A
from albumentations.pytorch import ToTensorV2
from sklearn.model_selection import train_test_split
from tqdm import tqdm
import wandb
from datetime import datetime
from models import build_model
from losses import TopologyCLDiceLoss,

# ==========================================
# 1. REPRODUCIBILITY & DATASET
# ==========================================
def seed_everything(seed: int = 42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


class CrackDataset(Dataset):
    def __init__(self, img_paths: List[Path], mask_paths: List[Path], transform=None):
        self.img_paths = img_paths
        self.mask_paths = mask_paths
        self.transform = transform

    def __len__(self):
        return len(self.img_paths)

    def __getitem__(self, idx):
        img = cv2.imread(str(self.img_paths[idx]))
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

        mask = cv2.imread(str(self.mask_paths[idx]), cv2.IMREAD_GRAYSCALE)
        mask = (mask > 127).astype(np.float32)  # Chuẩn hóa về 0.0 và 1.0

        if self.transform:
            augmented = self.transform(image=img, mask=mask)
            img = augmented["image"]
            mask = augmented["mask"].unsqueeze(0)  # [1, H, W]

        return img, mask


def get_domain_pairs(data_root: Path, domain_name: str):
    img_dir = data_root / domain_name / "images"
    mask_dir = data_root / domain_name / "masks"

    img_paths = sorted(list(img_dir.glob("*.jpg")) + list(img_dir.glob("*.png")))
    valid_imgs, valid_masks = [], []

    for p in img_paths:
        m = mask_dir / f"{p.stem}.png"
        if m.exists():
            valid_imgs.append(p)
            valid_masks.append(m)

    if len(valid_imgs) == 0:
        raise FileNotFoundError(f"Không tìm thấy dữ liệu hợp lệ tại: {img_dir}")
    return valid_imgs, valid_masks


def get_transforms(img_size: int):
    train_tf = A.Compose([
        A.Resize(img_size, img_size),
        A.HorizontalFlip(p=0.5),
        A.VerticalFlip(p=0.5),
        A.RandomRotate90(p=0.5),
        A.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)),
        ToTensorV2(),
    ])
    val_tf = A.Compose([
        A.Resize(img_size, img_size),
        A.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)),
        ToTensorV2(),
    ])
    return train_tf, val_tf


# ==========================================
# 2. LOSS & METRICS CHUYÊN BIỆT CHO CRACK
# ==========================================
class BCEDiceLoss(nn.Module):
    """Kết hợp BCE và Soft Dice Loss để chống mất cân bằng lớp vết nứt."""
    def __init__(self, bce_weight: float = 0.5):
        super().__init__()
        self.bce = nn.BCEWithLogitsLoss()
        self.bce_weight = bce_weight

    def forward(self, logits: torch.Tensor, targets: torch.Tensor):
        bce_loss = self.bce(logits, targets)

        probs = torch.sigmoid(logits)
        smooth = 1e-6
        intersection = (probs * targets).sum(dim=(1, 2, 3))
        union = probs.sum(dim=(1, 2, 3)) + targets.sum(dim=(1, 2, 3))
        dice_loss = 1.0 - ((2.0 * intersection + smooth) / (union + smooth)).mean()

        return self.bce_weight * bce_loss + (1.0 - self.bce_weight) * dice_loss


@torch.no_grad()
def evaluate_loader(model: nn.Module, loader: DataLoader, device: torch.device, threshold: float = 0.5) -> Dict[str, float]:
    """Tính Crack-IoU và F1-Score (Dice) trên toàn bộ dataset."""
    model.eval()
    total_tp, total_fp, total_fn = 0.0, 0.0, 0.0

    for imgs, masks in loader:
        imgs = imgs.to(device, non_blocking=True)
        masks = masks.to(device, non_blocking=True)

        logits = model(imgs)["logits"]
        preds = (torch.sigmoid(logits) > threshold).float()

        tp = (preds * masks).sum().item()
        fp = (preds * (1.0 - masks)).sum().item()
        fn = ((1.0 - preds) * masks).sum().item()

        total_tp += tp
        total_fp += fp
        total_fn += fn

    eps = 1e-7
    iou = total_tp / (total_tp + total_fp + total_fn + eps)
    f1 = (2.0 * total_tp) / (2.0 * total_tp + total_fp + total_fn + eps)
    precision = total_tp / (total_tp + total_fp + eps)
    recall = total_tp / (total_tp + total_fn + eps)

    return {
        "IoU": round(iou * 100, 2),
        "F1": round(f1 * 100, 2),
        "Precision": round(precision * 100, 2),
        "Recall": round(recall * 100, 2),
    }


# ==========================================
# 3. TRAINER CHÍNH
# ==========================================
def train_one_epoch(model, loader, criterion, optimizer, scaler, device):
    model.train()
    running_loss = 0.0

    pbar = tqdm(loader, desc="Training", leave=False)
    for imgs, masks in pbar:
        imgs = imgs.to(device, non_blocking=True)
        masks = masks.to(device, non_blocking=True)

        optimizer.zero_grad(set_to_none=True)
        with torch.cuda.amp.autocast(enabled=(scaler is not None)):
            logits = model(imgs)["logits"]
            loss = criterion(logits, masks)

        if scaler is not None:
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
        else:
            loss.backward()
            optimizer.step()

        running_loss += loss.item() * imgs.size(0)
        pbar.set_postfix(loss=f"{loss.item():.4f}")

    return running_loss / len(loader.dataset)



# ... (giữ nguyên toàn bộ phần trên từ import đến hết hàm train_one_epoch) ...

def main(cfg: dict, config_path: str):
    seed_everything(cfg["seed"])
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # 1. Tạo tên Run = <tên_file_json>_<YYYYMMDD_HHMMSS> (đảm bảo thứ tự từ điển tăng dần theo thời gian)
    config_stem = Path(config_path).stem
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    run_name = f"{config_stem}_{timestamp}"

    wandb.init(
        entity="nnm-hcmus",
        project=cfg["wandb_project"],
        name=run_name,
        tags=cfg.get("tags", []),
        config=cfg,
    )

    # 2. DataLoaders
    data_root = Path(cfg["data_root"])
    src_domain = cfg["source_domain"]
    train_tf, val_tf = get_transforms(cfg["img_size"])

    src_imgs, src_masks = get_domain_pairs(data_root, src_domain)
    tr_imgs, val_imgs, tr_masks, val_masks = train_test_split(
        src_imgs, src_masks, test_size=cfg["val_split"], random_state=cfg["seed"]
    )

    train_loader = DataLoader(
        CrackDataset(tr_imgs, tr_masks, transform=train_tf),
        batch_size=cfg["batch_size"],
        shuffle=True,
        num_workers=cfg["num_workers"],
        pin_memory=True,
        drop_last=True,
    )
    src_val_loader = DataLoader(
        CrackDataset(val_imgs, val_masks, transform=val_tf),
        batch_size=cfg["batch_size"],
        shuffle=False,
        num_workers=cfg["num_workers"],
        pin_memory=True,
    )

    target_loaders = {}
    for tgt_domain in cfg["target_domains"]:
        t_imgs, t_masks = get_domain_pairs(data_root, tgt_domain)
        target_loaders[tgt_domain] = DataLoader(
            CrackDataset(t_imgs, t_masks, transform=val_tf),
            batch_size=cfg["batch_size"],
            shuffle=False,
            num_workers=cfg["num_workers"],
            pin_memory=True,
        )

    # 3. Khởi tạo đúng 1 Model theo config
    model = build_model(cfg["model_name"], pretrained=cfg["pretrained"]).to(device)
    criterion = TopologyCLDiceLoss(alpha=0.3) if cfg.get("loss_type") == "cldice" else BCEDiceLoss(bce_weight=0.5)
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=cfg["lr"], weight_decay=cfg["weight_decay"]
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=cfg["epochs"], eta_min=1e-6
    )
    scaler = torch.cuda.amp.GradScaler() if (cfg["amp"] and device.type == "cuda") else None

    save_dir = Path(cfg["save_dir"]) / run_name
    save_dir.mkdir(parents=True, exist_ok=True)
    best_src_f1 = 0.0

    # 4. Vòng lặp Train & Eval
    # Lấy chu kỳ eval target (mặc định = epochs nếu không khai báo hoặc để null)
    eval_target_every = cfg.get("eval_target_every") or cfg["epochs"]

    # Khi eval không cần tính gradient nên tăng batch_size gấp đôi cho nhanh
    eval_bs = cfg["batch_size"] * 2
    src_val_loader = DataLoader(
        CrackDataset(val_imgs, val_masks, transform=val_tf),
        batch_size=eval_bs,
        shuffle=False,
        num_workers=cfg["num_workers"],
        pin_memory=True,
    )
    target_loaders = {}
    for tgt_domain in cfg["target_domains"]:
        t_imgs, t_masks = get_domain_pairs(data_root, tgt_domain)
        target_loaders[tgt_domain] = DataLoader(
            CrackDataset(t_imgs, t_masks, transform=val_tf),
            batch_size=eval_bs,
            shuffle=False,
            num_workers=cfg["num_workers"],
            pin_memory=True,
        )

    # 4. Vòng lặp Train & Eval
    print(f"=== Run: {run_name} | Model: {cfg['model_name']} | Eval Target mỗi {eval_target_every} epoch ===")
    for epoch in range(1, cfg["epochs"] + 1):
        train_loss = train_one_epoch(model, train_loader, criterion, optimizer, scaler, device)
        scheduler.step()

        # Luôn đánh giá trên tập Validation của Source (rất nhẹ, chỉ ~100 ảnh)
        src_metrics = evaluate_loader(model, src_val_loader, device)
        log_dict = {
            "epoch": epoch,
            "train/loss": train_loss,
            "train/lr": optimizer.param_groups[0]["lr"],
            f"Source_{src_domain}/IoU": src_metrics["IoU"],
            f"Source_{src_domain}/F1": src_metrics["F1"],
        }

        # Chỉ đánh giá trên các Target Domains theo chu kỳ eval_target_every (hoặc ở epoch cuối)
        tgt_summary = []
        if (epoch % eval_target_every == 0) or (epoch == cfg["epochs"]):
            for tgt_name, tgt_loader in target_loaders.items():
                tgt_metrics = evaluate_loader(model, tgt_loader, device)
                log_dict[f"Target_{tgt_name}/IoU"] = tgt_metrics["IoU"]
                log_dict[f"Target_{tgt_name}/F1"] = tgt_metrics["F1"]
                tgt_summary.append(f"{tgt_name} F1: {tgt_metrics['F1']}%")

        wandb.log(log_dict, step=epoch)

        log_msg = (
            f"Epoch [{epoch:02d}/{cfg['epochs']:02d}] | Loss: {train_loss:.4f} | "
            f"Src ({src_domain}) F1: {src_metrics['F1']}%"
        )
        if tgt_summary:
            log_msg += " | " + " | ".join(tgt_summary)
        print(log_msg)

        if src_metrics["F1"] > best_src_f1:
            best_src_f1 = src_metrics["F1"]
            torch.save(model.state_dict(), save_dir / "best_source_model.pth")

    torch.save(model.state_dict(), save_dir / "last_model.pth")
    wandb.finish()


# ---> PHẢI CÓ ĐOẠN NÀY Ở CUỐI FILE <---
if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Cross-Domain Crack Segmentation Trainer")
    parser.add_argument("--config", type=str, required=True, help="Đường dẫn tới file config.json")
    args = parser.parse_args()

    with open(args.config, "r", encoding="utf-8") as f:
        config = json.load(f)

    main(config, args.config)