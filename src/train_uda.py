import copy
import json
import argparse
from datetime import datetime
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader
from sklearn.model_selection import train_test_split
from tqdm import tqdm
import wandb

from models import build_model
from losses import TopologyCLDiceLoss
from main import seed_everything, CrackDataset, get_domain_pairs, get_transforms, evaluate_loader


def fourier_domain_adaptation(src_imgs: torch.Tensor, tgt_imgs: torch.Tensor, beta: float = 0.05) -> torch.Tensor:
    """Tráo phổ biên độ tần số thấp từ Target sang Source (FDA - Slide 30)."""
    fft_src = torch.fft.fft2(src_imgs, dim=(-2, -1))
    fft_tgt = torch.fft.fft2(tgt_imgs, dim=(-2, -1))

    amp_src, pha_src = torch.abs(fft_src), torch.angle(fft_src)
    amp_tgt = torch.abs(fft_tgt)

    amp_src = torch.fft.fftshift(amp_src, dim=(-2, -1))
    amp_tgt = torch.fft.fftshift(amp_tgt, dim=(-2, -1))

    _, _, H, W = amp_src.shape
    b_h, b_w = int(H * beta), int(W * beta)
    c_h, c_w = H // 2, W // 2

    amp_src[:, :, c_h - b_h : c_h + b_h, c_w - b_w : c_w + b_w] = \
        amp_tgt[:, :, c_h - b_h : c_h + b_h, c_w - b_w : c_w + b_w]

    amp_src = torch.fft.ifftshift(amp_src, dim=(-2, -1))
    fft_adapted = amp_src * torch.exp(1j * pha_src)
    return torch.fft.ifft2(fft_adapted, dim=(-2, -1)).real


def generate_block_mask(shape, patch_size: int = 32, mask_ratio: float = 0.5, device="cuda") -> torch.Tensor:
    """Tạo mặt nạ che mảng vuông ngẫu nhiên cho MIC (Slide 31)."""
    B, _, H, W = shape
    gh, gw = H // patch_size, W // patch_size
    mask = (torch.rand((B, 1, gh, gw), device=device) > mask_ratio).float()
    return F.interpolate(mask, size=(H, W), mode="nearest")


@torch.no_grad()
def update_ema_teacher(student: nn.Module, teacher: nn.Module, alpha: float = 0.99):
    for s_param, t_param in zip(student.parameters(), teacher.parameters()):
        t_param.data.mul_(alpha).add_(s_param.data, alpha=1.0 - alpha)


def main(cfg: dict, config_path: str):
    seed_everything(cfg["seed"])
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    run_name = f"{Path(config_path).stem}_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
    wandb.init(entity="nnm-hcmus", project=cfg["wandb_project"], name=run_name, tags=cfg.get("tags", []), config=cfg)

    data_root = Path(cfg["data_root"])
    src_domain = cfg["source_domain"]
    adapt_target = cfg["adapt_target_domain"]  # Miền đích dùng ảnh không nhãn để thích nghi
    train_tf, val_tf = get_transforms(cfg["img_size"])

    # Source DataLoader
    src_imgs, src_masks = get_domain_pairs(data_root, src_domain)
    tr_imgs, val_imgs, tr_masks, val_masks = train_test_split(src_imgs, src_masks, test_size=cfg["val_split"], random_state=cfg["seed"])
    src_loader = DataLoader(CrackDataset(tr_imgs, tr_masks, transform=train_tf), batch_size=cfg["batch_size"], shuffle=True, num_workers=cfg["num_workers"], drop_last=True)
    src_val_loader = DataLoader(CrackDataset(val_imgs, val_masks, transform=val_tf), batch_size=cfg["batch_size"] * 2, shuffle=False)

    # Unlabeled Target Train Loader (Bỏ qua mask lúc train)
    tgt_imgs, tgt_masks = get_domain_pairs(data_root, adapt_target)
    tgt_unlabeled_loader = DataLoader(CrackDataset(tgt_imgs, tgt_masks, transform=train_tf), batch_size=cfg["batch_size"], shuffle=True, num_workers=cfg["num_workers"], drop_last=True)

    # Eval Loaders cho tất cả Target Domains
    eval_loaders = {
        t: DataLoader(CrackDataset(*get_domain_pairs(data_root, t), transform=val_tf), batch_size=cfg["batch_size"] * 2, shuffle=False)
        for t in cfg["target_domains"]
    }

    student = build_model(cfg["model_name"], pretrained=cfg["pretrained"]).to(device)
    teacher = copy.deepcopy(student).eval()
    for p in teacher.parameters():
        p.requires_grad = False

    criterion_sup = TopologyCLDiceLoss(alpha=0.3)
    optimizer = torch.optim.AdamW(student.parameters(), lr=cfg["lr"], weight_decay=cfg["weight_decay"])
    scaler = torch.amp.GradScaler("cuda") if (cfg["amp"] and device.type == "cuda") else None
    eval_every = cfg.get("eval_target_every") or cfg["epochs"]

    for epoch in range(1, cfg["epochs"] + 1):
        student.train()
        tgt_iter = iter(tgt_unlabeled_loader)
        total_loss = 0.0

        for s_imgs, s_masks in tqdm(src_loader, desc=f"UDA Ep {epoch:02d}", leave=False):
            try:
                t_imgs, _ = next(tgt_iter)
            except StopIteration:
                tgt_iter = iter(tgt_unlabeled_loader)
                t_imgs, _ = next(tgt_iter)

            s_imgs, s_masks = s_imgs.to(device), s_masks.to(device)
            t_imgs = t_imgs.to(device)

            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", enabled=(scaler is not None)):
                # 1. Supervised Loss trên ảnh Source đã chuyển phổ biên độ FDA
                s_imgs_fda = fourier_domain_adaptation(s_imgs, t_imgs, beta=0.05)
                loss_sup = criterion_sup(student(s_imgs_fda)["logits"], s_masks)

                # 2. Pseudo-label từ EMA Teacher trên ảnh Target gốc
                with torch.no_grad():
                    t_probs = torch.sigmoid(teacher(t_imgs)["logits"])
                    pseudo_mask = (t_probs > 0.5).float()
                    # Chỉ giữ các pixel có độ tự tin cao (>0.85 hoặc <0.15)
                    conf_mask = ((t_probs > 0.85) | (t_probs < 0.15)).float()

                # 3. Masked Image Consistency (MIC) trên Student
                block_mask = generate_block_mask(t_imgs.shape, patch_size=32, mask_ratio=0.5, device=device)
                t_masked = t_imgs * block_mask
                s_tgt_logits = student(t_masked)["logits"]
                loss_mic = (F.binary_cross_entropy_with_logits(s_tgt_logits, pseudo_mask, reduction="none") * conf_mask).mean()

                loss = loss_sup + cfg.get("mic_weight", 0.5) * loss_mic

            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            update_ema_teacher(student, teacher, alpha=0.99)
            total_loss += loss.item()

        src_m = evaluate_loader(student, src_val_loader, device)
        log_dict = {"epoch": epoch, "train/loss": total_loss / len(src_loader), f"Source_{src_domain}/F1": src_m["F1"]}

        if (epoch % eval_every == 0) or (epoch == cfg["epochs"]):
            for t_name, t_loader in eval_loaders.items():
                tm = evaluate_loader(student, t_loader, device)
                log_dict[f"Target_{t_name}/F1"] = tm["F1"]
                log_dict[f"Target_{t_name}/IoU"] = tm["IoU"]

        wandb.log(log_dict, step=epoch)
        print(f"Epoch [{epoch:02d}/{cfg['epochs']:02d}] | Loss: {log_dict['train/loss']:.4f} | Src F1: {src_m['F1']}%")

    save_dir = Path(cfg["save_dir"]) / run_name
    save_dir.mkdir(parents=True, exist_ok=True)
    torch.save(student.state_dict(), save_dir / "uda_final.pth")
    wandb.finish()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=str, required=True)
    args = parser.parse_args()
    with open(args.config, "r", encoding="utf-8") as f:
        main(json.load(f), args.config)