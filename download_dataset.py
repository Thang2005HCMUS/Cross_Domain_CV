import os
import shutil
import zipfile
import subprocess
import urllib.request
from pathlib import Path
import cv2
import numpy as np
import scipy.io as sio
from tqdm import tqdm

BASE_DIR = Path("./data")
RAW_DIR = BASE_DIR / "raw"
DOMAINS_DIR = BASE_DIR / "domains"


def setup_dirs():
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    DOMAINS_DIR.mkdir(parents=True, exist_ok=True)


def download_crackseg9k():
    """Tải CrackSeg9k từ Kaggle và giải nén."""
    zip_path = RAW_DIR / "crackseg9k.zip"
    extract_dir = RAW_DIR / "crackseg9k"

    if not extract_dir.exists():
        print("[1/3] Đang tải CrackSeg9k từ Kaggle...")
        subprocess.run(
            [
                "kaggle",
                "datasets",
                "download",
                "-d",
                "lakshaymiddha/crack-segmentation-dataset",
                "-p",
                str(RAW_DIR),
                "--force",
            ],
            check=True,
        )
        # Tìm file zip vừa tải
        downloaded_zips = list(RAW_DIR.glob("*.zip"))
        if not downloaded_zips:
            raise FileNotFoundError("Không tìm thấy file zip sau khi tải từ Kaggle.")
        zip_path = downloaded_zips[0]

        print("[1/3] Đang giải nén CrackSeg9k...")
        with zipfile.ZipFile(zip_path, "r") as zf:
            zf.extractall(extract_dir)
    else:
        print("[1/3] CrackSeg9k đã tồn tại, bỏ qua bước tải.")

    return extract_dir


def split_crackseg9k_by_domain(extract_dir: Path):
    """
    Tách CrackSeg9k thành từng domain riêng biệt, loại bỏ trùng lặp thư mục con.
    """
    print("[2/3] Đang phân tách CrackSeg9k thành các Domain riêng biệt...")

    # Chỉ lấy đúng 1 thư mục images gốc để tránh bị nhân đôi số lượng ảnh
    all_image_dirs = [p for p in extract_dir.rglob("images") if p.is_dir()]
    if not all_image_dirs:
        raise FileNotFoundError("Không tìm thấy thư mục images trong dataset.")

    # Chọn thư mục images chính có nhiều file nhất
    target_img_dir = max(all_image_dirs, key=lambda d: len(list(d.glob("*"))))
    img_files = [p for p in target_img_dir.glob("*") if p.suffix.lower() in [".jpg", ".png"]]

    # Mapping tiền tố tên file thực tế trong CrackSeg9k -> Tên Domain chuẩn
    domain_prefixes = {
        "DeepCrack": ["DeepCrack"],
        "Crack500": ["CRACK500", "crack500"],
        "Masonry": ["Eugen_Muller", "Masonry"],   # Eugen_Muller chính là tường gạch (Masonry)
        "Ceramic": ["Sylvie", "Ceramic"],         # Sylvie chính là gạch men (Ceramic)
        "Rissbilder": ["Rissbilder"],             # Bê tông/tường đa dạng
        "Volker": ["Volker"],                     # Bê tông kết cấu
        "GAPS384": ["GAPS384", "GAPs"],           # Đường nhựa cao tốc Đức
        "CrackTree": ["cracktree200", "CrackTree"] # Đường nhựa có bóng cây
    }

    counts = {k: 0 for k in domain_prefixes}

    for img_path in tqdm(img_files, desc="Phân loại Domain"):
        fname = img_path.name
        matched_domain = None

        for domain_name, prefixes in domain_prefixes.items():
            if any(fname.startswith(px) for px in prefixes):
                matched_domain = domain_name
                break

        if not matched_domain:
            continue

        mask_dir = img_path.parent.parent / "masks"
        mask_path = mask_dir / f"{img_path.stem}.png"
        if not mask_path.exists():
            mask_path = mask_dir / img_path.name
        if not mask_path.exists():
            continue

        out_img_dir = DOMAINS_DIR / matched_domain / "images"
        out_mask_dir = DOMAINS_DIR / matched_domain / "masks"
        out_img_dir.mkdir(parents=True, exist_ok=True)
        out_mask_dir.mkdir(parents=True, exist_ok=True)

        shutil.copy2(img_path, out_img_dir / fname)
        mask = cv2.imread(str(mask_path), cv2.IMREAD_GRAYSCALE)
        if mask is not None:
            _, binary_mask = cv2.threshold(mask, 127, 255, cv2.THRESH_BINARY)
            cv2.imwrite(str(out_mask_dir / f"{img_path.stem}.png"), binary_mask)
            counts[matched_domain] += 1

    print("\n--- Thống kê số lượng ảnh chuẩn (không trùng) theo từng Domain ---")
    for k, v in counts.items():
        print(f"  + {k:<12}: {v} ảnh")
def download_and_convert_cfd():
    """Tải bộ CFD (CrackForest) từ GitHub và chuyển nhãn .mat sang .png."""
    cfd_raw = RAW_DIR / "CrackForest-dataset"
    out_img_dir = DOMAINS_DIR / "CFD" / "images"
    out_mask_dir = DOMAINS_DIR / "CFD" / "masks"

    if out_img_dir.exists() and len(list(out_img_dir.glob("*.jpg"))) > 100:
        print("[3/3] Dataset CFD đã sẵn sàng.")
        return

    print("[3/3] Đang tải và chuẩn hóa dataset CFD (CrackForest)...")
    zip_url = "https://github.com/cuilimeng/CrackForest-dataset/archive/refs/heads/master.zip"
    zip_file = RAW_DIR / "cfd.zip"

    urllib.request.urlretrieve(zip_url, zip_file)
    with zipfile.ZipFile(zip_file, "r") as zf:
        zf.extractall(RAW_DIR)

    # Tìm thư mục giải nén
    extracted_folders = list(RAW_DIR.glob("CrackForest-dataset*"))
    if not extracted_folders:
        print("Không thể giải nén CFD.")
        return
    cfd_folder = extracted_folders[0]

    out_img_dir.mkdir(parents=True, exist_ok=True)
    out_mask_dir.mkdir(parents=True, exist_ok=True)

    img_dir = cfd_folder / "image"
    gt_dir = cfd_folder / "groundTruth"

    count = 0
    for img_path in sorted(img_dir.glob("*.jpg")):
        mat_path = gt_dir / f"{img_path.stem}.mat"
        if not mat_path.exists():
            continue

        mat_data = sio.loadmat(str(mat_path))
        # Nhãn trong CFD lưu ở groundTruth[0][0][0] (1: background, 2: crack)
        seg = mat_data["groundTruth"][0][0][0]
        binary_mask = np.where(seg == 2, 255, 0).astype(np.uint8)

        shutil.copy2(img_path, out_img_dir / img_path.name)
        cv2.imwrite(str(out_mask_dir / f"{img_path.stem}.png"), binary_mask)
        count += 1

    print(f"  + {'CFD':<12}: {count} ảnh (đã convert từ .mat sang .png)")
if __name__ == "__main__":
    setup_dirs()
    crackseg_dir = download_crackseg9k()
    split_crackseg9k_by_domain(crackseg_dir)
    download_and_convert_cfd()
    print(f"\nHoàn tất! Toàn bộ dữ liệu đã chuẩn hóa tại: {DOMAINS_DIR.resolve()}")