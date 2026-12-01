import re
import shlex
import argparse
import subprocess
from datetime import datetime
from pathlib import Path


def generate_log_path(cmd_str: str) -> Path:
    """Tự động trích xuất tên từ tham số --config trong chuỗi lệnh để tạo tên file log."""
    Path("logs").mkdir(exist_ok=True)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")

    # Tìm giá trị đứng sau --config
    match = re.search(r"--config\s+([^\s]+)", cmd_str)
    if match:
        cfg_stem = Path(match.group(1)).stem
    else:
        cfg_stem = "job"

    return Path("logs") / f"{cfg_stem}_{timestamp}.log"


def run_background(cmd_str: str, log_file: str = None):
    log_path = Path(log_file) if log_file else generate_log_path(cmd_str)
    log_path.parent.mkdir(parents=True, exist_ok=True)

    # Tự động chèn cờ -u nếu chạy python để log ghi ra file theo thời gian thực (không bị buffer)
    if cmd_str.startswith("python ") and " -u " not in cmd_str:
        cmd_str = cmd_str.replace("python ", "python -u ", 1)

    with open(log_path, "w", encoding="utf-8") as f:
        proc = subprocess.Popen(
            cmd_str,
            shell=True,
            stdout=f,
            stderr=subprocess.STDOUT,
            start_new_session=True,
        )

    print(f"🚀 Đã chạy ngầm | PID: {proc.pid}")
    print(f"📄 Xem log tại: !tail -f {log_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Chạy ngầm câu lệnh và tự động xuất log")
    parser.add_argument("cmd", type=str, help="Chuỗi lệnh muốn chạy (đặt trong ngoặc kép)")
    parser.add_argument("--log", type=str, default=None, help="Đường dẫn file log (tùy chọn)")
    args = parser.parse_args()

    run_background(args.cmd, args.log)