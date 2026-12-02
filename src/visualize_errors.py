import cv2
import torch
import numpy as np
from pathlib import Path
from torch.utils.data import DataLoader
from models import build_model
from main import CrackDataset, get_domain_pairs, get_transforms, evaluate_loader


@torch.no_grad()
def export_error_maps(model_name: str, ckpt_path: str, domain: str, data_root: str = "./data/domains", out_dir: str = "./vis_results", threshold: float = 0.35):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = build_model(model_name, pretrained=False).to(device)
    model.load_state_dict(torch.load(ckpt_path, map_location=device))
    model.eval()

    _, val_tf = get_transforms(512)
    imgs, masks = get_domain_pairs(Path(data_root), domain)
    loader = DataLoader(CrackDataset(imgs, masks, transform=val_tf), batch_size=16, shuffle=False)

    # 1. Quét ngưỡng (Slide 35: ngưỡng 0.3 - 0.4 giúp cân bằng độ dày & liên thông vết nứt)
    print(f"--- Quét ngưỡng trên miền {domain} ({model_name}) ---")
    for th in [0.3, 0.35, 0.4, 0.5]:
        m = evaluate_loader(model, loader, device, threshold=th)
        print(f"  Threshold {th:.2f} -> F1: {m['F1']}% | IoU: {m['IoU']}% | Prec: {m['Precision']}% | Rec: {m['Recall']}%")

    # 2. Xuất 10 ảnh phân tích lỗi Đỏ (Overshoot) / Xanh dương (Undershoot) (Slide 29)
    save_path = Path(out_dir) / f"{model_name}_{domain}"
    save_path.mkdir(parents=True, exist_ok=True)

    for idx in range(min(10, len(imgs))):
        raw_bgr = cv2.resize(cv2.imread(str(imgs[idx])), (512, 512))
        gt = (cv2.resize(cv2.imread(str(masks[idx]), cv2.IMREAD_GRAYSCALE), (512, 512)) > 127)

        tensor_img = val_tf(image=cv2.cvtColor(raw_bgr, cv2.COLOR_BGR2RGB))["image"].unsqueeze(0).to(device)
        pred = (torch.sigmoid(model(tensor_img)["logits"])[0, 0].cpu().numpy() > threshold)

        # Tạo bản đồ lỗi chuẩn Slide 29 (BGR format cho OpenCV)
        err_map = np.zeros((512, 512, 3), dtype=np.uint8)
        tp = pred & gt
        fp = pred & (~gt)   # Overshoot -> Đỏ [0, 0, 255]
        fn = (~pred) & gt   # Undershoot -> Xanh dương [255, 0, 0]

        err_map[tp] = [255, 255, 255]
        err_map[fp] = [0, 0, 255]
        err_map[fn] = [255, 0, 0]

        gt_vis = np.stack([gt.astype(np.uint8) * 255] * 3, axis=-1)
        panel = np.hstack([raw_bgr, gt_vis, err_map])  # Ghép ngang: [Ảnh gốc | GT | Lỗi Đỏ-Xanh]
        cv2.imwrite(str(save_path / f"sample_{idx:02d}.png"), panel)

    print(f"Đã xuất ảnh phân tích lỗi tại: {save_path}")


if __name__ == "__main__":
    # Ví dụ chạy sau khi train xong checkpoint
    export_error_maps(
        model_name="dg_segformer_b2_full",
        ckpt_path="checkpoints/config_dg_segformer_b2_.../best_source_model.pth",
        domain="Masonry",
        threshold=0.35,
    )