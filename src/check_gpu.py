"""Kiểm tra máy có dùng được GPU cho PyTorch / XGBoost không.   python -m src.check_gpu"""
import subprocess


def main():
    print("== nvidia-smi (driver + GPU NVIDIA) ==")
    try:
        print(subprocess.run(["nvidia-smi", "--query-gpu=name,memory.total,driver_version", "--format=csv"],
                             capture_output=True, text=True, timeout=15).stdout or "(không có đầu ra)")
    except FileNotFoundError:
        print("Không tìm thấy nvidia-smi: không có GPU NVIDIA hoặc chưa cài driver.")
    print("== PyTorch ==")
    try:
        import torch
        print("phiên bản:", torch.__version__, "| bản build CUDA:", torch.version.cuda)
        print("torch.cuda.is_available():", torch.cuda.is_available())
        if torch.cuda.is_available():
            print("GPU:", torch.cuda.get_device_name(0))
        elif torch.version.cuda is None:
            print("-> Đây là bản PyTorch CPU-only: sẽ KHÔNG dùng GPU dù máy có GPU.")
    except ImportError:
        print("Chưa cài torch.")
    print("== XGBoost ==")
    try:
        import xgboost
        print("phiên bản:", xgboost.__version__, "(GPU cần >= 2.0, dùng --gpu ở ml_baseline)")
    except ImportError:
        print("Chưa cài xgboost.")


if __name__ == "__main__":
    main()
