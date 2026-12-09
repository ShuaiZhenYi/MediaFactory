"""一键初始化 AI 引擎与预训练模型脚本（GeoCalib ONNX + Real-ESRGAN NCNN Vulkan）。

克隆本项目后只需运行一次：
    python setup_engines.py

安全保证：
- 所有下载产物均先写入临时文件并强制校验固定 SHA-256，校验失败立即丢弃不落盘。
- ZIP 解压前执行 ZipSlip 路径穿越检查，仅部署白名单文件并逐项核验 SHA-256。
"""

from __future__ import annotations

import os
import shutil
import sys
import tempfile
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from core.integrity import (
    ENGINES_DIR,
    GEOCALIB_SHA256,
    REALESRGAN_FILE_SHA256,
    REALESRGAN_OPTIONAL_DOCS,
    IntegrityError,
    safe_extract_zip,
    verify_file_sha256,
    verify_geocalib_integrity,
    verify_realesrgan_integrity,
)

# 锁定官方校验版本与可覆盖的环境变量源（仍强制通过 SHA-256 校验）
GEOCALIB_URL = os.environ.get(
    "MEDIAFACTORY_GEOCALIB_URL",
    "https://huggingface.co/strangelab/geocalib-caliscope-fp16-storage/resolve/main/geocalib_fields.onnx",
)
REALESRGAN_WIN_ZIP = os.environ.get(
    "MEDIAFACTORY_REALESRGAN_URL",
    "https://github.com/xinntao/Real-ESRGAN/releases/download/v0.2.5.0/realesrgan-ncnn-vulkan-20220424-windows.zip",
)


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
    if dst.is_file() and verify_geocalib_integrity(dst, raise_on_error=False):
        print(f"[已就绪] GeoCalib AI 模型 SHA-256 校验通过: {dst.name} ({dst.stat().st_size / 1e6:.1f} MB)")
        return

    print("[1/2] 正在下载 GeoCalib 相机标定 AI 模型 (~60 MB)...")
    dst.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="mf_dl_geo_", dir=str(dst.parent)) as tmp:
        part = Path(tmp) / "geocalib_fields.onnx.part"
        _download_with_progress(GEOCALIB_URL, part, "geocalib_fields.onnx")
        print("  正在校验 GeoCalib SHA-256...")
        verify_file_sha256(part, GEOCALIB_SHA256, label="geocalib_fields.onnx", use_cache=False)
        os.replace(str(part), str(dst))
    print(f"[完成] GeoCalib 校验通过并保存至: {dst}")


def setup_realesrgan() -> None:
    target_dir = ENGINES_DIR / "realesrgan"
    if verify_realesrgan_integrity(target_dir, raise_on_error=False):
        print(f"[已就绪] Real-ESRGAN Vulkan GPU 引擎全部文件 SHA-256 校验通过")
        return

    print("[2/2] 正在下载 Real-ESRGAN NCNN Vulkan GPU 引擎 (~50 MB)...")
    ENGINES_DIR.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="mf_dl_esr_", dir=str(ENGINES_DIR)) as tmp:
        tmp_path = Path(tmp)
        zip_path = tmp_path / "realesrgan.zip"
        staging_dir = tmp_path / "extracted"
        _download_with_progress(REALESRGAN_WIN_ZIP, zip_path, "realesrgan-ncnn-vulkan.zip")

        print("  正在安全解压并逐项校验 SHA-256...")
        allowed = set(REALESRGAN_FILE_SHA256.keys()) | REALESRGAN_OPTIONAL_DOCS
        safe_extract_zip(zip_path, staging_dir, allowed_rel_paths=allowed)
        verify_realesrgan_integrity(staging_dir, raise_on_error=True)

        # 全部校验通过后再原子化部署至目标目录
        target_dir.mkdir(parents=True, exist_ok=True)
        for rel in allowed:
            src_f = staging_dir / rel
            if src_f.is_file():
                dst_f = target_dir / rel
                dst_f.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(str(src_f), str(dst_f))

        verify_realesrgan_integrity(target_dir, raise_on_error=True)
    print(f"[完成] Real-ESRGAN 引擎校验通过并部署至: {target_dir}")


def main() -> int:
    print("=== MediaFactory AI 引擎一键初始化（含 SHA-256 完整性校验）===")
    try:
        setup_geocalib()
        if sys.platform.startswith("win"):
            setup_realesrgan()
        else:
            print("[提示] 非 Windows 环境请从 xinntao/Real-ESRGAN Releases 下载对应平台二进制至 engines/realesrgan/")
    except IntegrityError as exc:
        print(f"\n[安全拦截] {exc}")
        return 2
    except Exception as exc:
        print(f"\n[错误] 下载失败: {exc}")
        return 1
    print("\n全部引擎校验通过并就绪！现在可以运行 `python main.py` 或双击 `start.bat` 启动视界工厂。")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
