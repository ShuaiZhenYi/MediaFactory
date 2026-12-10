"""一键初始化 AI 预训练模型脚本（GeoCalib ONNX + 新一代照片/视频 ONNX 超分模型）。

克隆本项目后只需运行一次：
    python setup_engines.py

安全保证：
- 所有模型均锁定固定仓库 commit 与固定 SHA-256 哈希；
- 下载先写入临时文件并强制校验 SHA-256，通过后再原子部署，损坏/残缺文件会自动重下。
"""

from __future__ import annotations

import os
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
    SUPERRES_DIR,
    SUPERRES_HF_COMMIT,
    SUPERRES_HF_REPO,
    SUPERRES_MODEL_SHA256,
    IntegrityError,
    verify_file_sha256,
    verify_geocalib_integrity,
    verify_superres_model_integrity,
)

GEOCALIB_HF_COMMIT = "be336ae0c41faa403940fc52e5b95deefcd628cc"
GEOCALIB_URL = os.environ.get(
    "MEDIAFACTORY_GEOCALIB_URL",
    f"https://huggingface.co/strangelab/geocalib-caliscope-fp16-storage/resolve/{GEOCALIB_HF_COMMIT}/geocalib_fields.onnx",
)

SUPERRES_BASE_URL = os.environ.get(
    "MEDIAFACTORY_SUPERRES_BASE_URL",
    f"https://huggingface.co/{SUPERRES_HF_REPO}/resolve/{SUPERRES_HF_COMMIT}",
).rstrip("/")

# 全部 6 款新一代模型（照片旗舰 3 款 + 视频高速 SPAN 3 款）
SUPERRES_DOWNLOAD_LIST = [
    ("4xNomos2_hq_dat2_fp32.onnx", "照片旗舰 DAT-2 Transformer (~53 MB)"),
    ("4xPurePhoto-RealPLSKR.onnx", "照片高速 RealPLKSR (~30 MB)"),
    ("4xRealWebPhoto_v4_dat2_fp32_opset17.onnx", "照片去压图 DAT-2 (~49 MB)"),
    ("4xNomos8k_span_otf_weak_fp32_opset17.onnx", "视频均衡高清 SPAN (~1.7 MB)"),
    ("2x-spanx2-ch48.onnx", "视频极速原生 2x SPAN (~1.7 MB)"),
    ("4x-ClearRealityV1-fp32-opset17.onnx", "清晰线条 / PPT SPAN (~1.7 MB)"),
]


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


def setup_superres_models() -> None:
    SUPERRES_DIR.mkdir(parents=True, exist_ok=True)
    total = len(SUPERRES_DOWNLOAD_LIST)
    print(f"[2/2] 正在初始化新一代照片 / 视频 ONNX 超分模型（共 {total} 个，均校验 SHA-256）...")

    for idx, (fname, desc) in enumerate(SUPERRES_DOWNLOAD_LIST, start=1):
        dst = SUPERRES_DIR / fname
        if dst.is_file() and verify_superres_model_integrity(dst, raise_on_error=False):
            print(f"  [{idx}/{total}] [已就绪] {desc}: {fname}")
            continue

        expected_sha = SUPERRES_MODEL_SHA256[fname]
        url = f"{SUPERRES_BASE_URL}/{fname}"
        print(f"  [{idx}/{total}] 正在下载 {desc}...")
        with tempfile.TemporaryDirectory(prefix="mf_dl_sr_", dir=str(SUPERRES_DIR)) as tmp:
            part = Path(tmp) / f"{fname}.part"
            _download_with_progress(url, part, fname)
            verify_file_sha256(part, expected_sha, label=f"superres/{fname}", use_cache=False)
            os.replace(str(part), str(dst))
        print(f"  [{idx}/{total}] [完成] {fname} 校验通过")


def main() -> int:
    print("=== MediaFactory 新一代 AI 模型一键初始化（含固定版本与 SHA-256 校验）===")
    try:
        setup_geocalib()
        setup_superres_models()
    except IntegrityError as exc:
        print(f"\n[安全拦截] {exc}")
        return 2
    except Exception as exc:
        print(f"\n[错误] 下载失败: {exc}")
        return 1
    print("\n全部新一代 AI 模型校验通过并就绪！现在可以运行 `python main.py` 或双击 `start.bat` 启动视界工厂。")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
