"""一键初始化 AI 引擎与预训练模型脚本（GeoCalib ONNX + Real-ESRGAN NCNN Vulkan）。

克隆本项目后只需运行一次：
    python setup_engines.py
"""

from __future__ import annotations

import shutil
import sys
import tempfile
import urllib.request
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent
ENGINES_DIR = ROOT / "engines"

GEOCALIB_URL = "https://huggingface.co/strangelab/geocalib-caliscope-fp16-storage/resolve/main/geocalib_fields.onnx"
REALESRGAN_WIN_ZIP = "https://github.com/xinntao/Real-ESRGAN/releases/download/v0.2.5.0/realesrgan-ncnn-vulkan-20220424-windows.zip"


def _download_with_progress(url: str, dst: Path, label: str) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
    with urllib.request.urlopen(req, timeout=180) as resp, open(dst, "wb") as f:
        total = int(resp.headers.get("Content-Length") or 0)
        done = 0
        while True:
            chunk = resp.read(512 * 1024)
            if not chunk:
                break
            f.write(chunk)
            done += len(chunk)
            if total > 0:
                pct = done * 100.0 / total
                print(f"\r  下载 {label}: {done / 1e6:.1f} / {total / 1e6:.1f} MB ({pct:.1f}%)", end="", flush=True)
            else:
                print(f"\r  下载 {label}: {done / 1e6:.1f} MB", end="", flush=True)
    print()


def setup_geocalib() -> None:
    dst = ENGINES_DIR / "geocalib" / "geocalib_fields.onnx"
    if dst.is_file() and dst.stat().st_size > 50_000_000:
        print(f"[已就绪] GeoCalib AI 模型: {dst.name} ({dst.stat().st_size / 1e6:.1f} MB)")
        return
    print("[1/2] 正在下载 GeoCalib 相机标定 AI 模型 (~60 MB)...")
    _download_with_progress(GEOCALIB_URL, dst, "geocalib_fields.onnx")
    print(f"[完成] GeoCalib 已保存至: {dst}")


def setup_realesrgan() -> None:
    target_dir = ENGINES_DIR / "realesrgan"
    exe = target_dir / "realesrgan-ncnn-vulkan.exe"
    models_dir = target_dir / "models"
    if exe.is_file() and models_dir.is_dir() and any(models_dir.glob("*.bin")):
        print(f"[已就绪] Real-ESRGAN Vulkan GPU 引擎: {exe.name}")
        return
    print("[2/2] 正在下载 Real-ESRGAN NCNN Vulkan GPU 引擎 (~50 MB)...")
    with tempfile.TemporaryDirectory() as tmp:
        zip_path = Path(tmp) / "realesrgan.zip"
        _download_with_progress(REALESRGAN_WIN_ZIP, zip_path, "realesrgan-ncnn-vulkan.zip")
        target_dir.mkdir(parents=True, exist_ok=True)
        with zipfile.ZipFile(zip_path, "r") as zf:
            zf.extractall(target_dir)
    print(f"[完成] Real-ESRGAN 引擎已解压至: {target_dir}")


def main() -> int:
    print("=== MediaFactory AI 引擎一键初始化 ===")
    try:
        setup_geocalib()
        if sys.platform.startswith("win"):
            setup_realesrgan()
        else:
            print("[提示] 非 Windows 环境请从 xinntao/Real-ESRGAN Releases 下载对应平台二进制至 engines/realesrgan/")
    except Exception as exc:
        print(f"\n[错误] 下载失败: {exc}")
        return 1
    print("\n全部引擎就绪！现在可以运行 `python main.py` 或双击 `start.bat` 启动视界工厂。")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
