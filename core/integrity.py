"""AI 预训练模型 SHA-256 完整性校验与安全解压模块。

所有外部下载的 ONNX 模型在落盘前及运行时加载前均强制校验固定 SHA-256，
防止上游可变分支被篡改、中间人替换或残缺文件被直接加载。
"""

from __future__ import annotations

import hashlib
import os
import threading
import zipfile
from pathlib import Path
from typing import Dict, Optional, Tuple

ROOT_DIR = Path(__file__).resolve().parent.parent
ENGINES_DIR = ROOT_DIR / "engines"
SUPERRES_DIR = ENGINES_DIR / "superres"

# GeoCalib ECCV 2024 ONNX 模型固定 SHA-256 校验值
GEOCALIB_REL_PATH = "geocalib/geocalib_fields.onnx"
GEOCALIB_SHA256 = "b1fe194b673424909c7f47edb75abb0a7ddc96e54f6ce659875abfc8ebdf7b8b"

# 新一代照片/视频 ONNX 超分模型固定版本（不可变 commit + SHA-256 白名单）
SUPERRES_HF_REPO = "huggingworld/onnx-image-models"
SUPERRES_HF_COMMIT = "fd3643143948de5f606ff87d5f97372e238ba277"

SUPERRES_MODEL_SHA256: Dict[str, str] = {
    # 照片端旗舰模型（2024–2025 DAT-2 / RealPLKSR）
    "4xNomos2_hq_dat2_fp32.onnx": "f5b0b05f767ebc4b85431df6743f52995824eb3f965a8b9b97d94e5b896df5ca",
    "4xPurePhoto-RealPLSKR.onnx": "c03da555c9c7ff58425fb9e6f812b7c23c40e06efc31c13145fab78e44b8aad8",
    "4xRealWebPhoto_v4_dat2_fp32_opset17.onnx": "a9a3a9099e0108b793556ed9cf2123a61a727bbc611dd8d93475f7144596589e",
    # 视频端高速均衡模型（NTIRE 2024 冠军 SPAN 轻量化架构）
    "4xNomos8k_span_otf_weak_fp32_opset17.onnx": "3d79593701ff123471d65e777f3509df13e69acc5f694bb3243477e513caa71c",
    "2x-spanx2-ch48.onnx": "7856a5386629b8e46cbf8a75b3446ed1ba20338c91d92d2ec961b0414b8d2d3a",
    "4x-ClearRealityV1-fp32-opset17.onnx": "bbce9d5a653281cfae07788d620bd4ec45712709bdf6349a06a893159efd97ce",
}

# 进程内校验缓存：key = 绝对路径 -> (size, mtime_ns, sha256)
_HASH_CACHE: Dict[str, Tuple[int, int, str]] = {}
_CACHE_LOCK = threading.Lock()


class IntegrityError(RuntimeError):
    """模型文件 SHA-256 校验失败异常。"""


def compute_sha256(path: Path, use_cache: bool = True) -> str:
    """计算文件 SHA-256（十六进制小写），带基于 (size, mtime_ns) 的安全缓存。"""
    p = Path(path)
    st = p.stat()
    key = os.path.normcase(str(p.resolve()))
    if use_cache:
        with _CACHE_LOCK:
            cached = _HASH_CACHE.get(key)
            if cached is not None and cached[0] == st.st_size and cached[1] == st.st_mtime_ns:
                return cached[2]

    h = hashlib.sha256()
    with open(p, "rb") as f:
        while True:
            chunk = f.read(1024 * 1024)
            if not chunk:
                break
            h.update(chunk)
    digest = h.hexdigest().lower()

    if use_cache:
        with _CACHE_LOCK:
            _HASH_CACHE[key] = (st.st_size, st.st_mtime_ns, digest)
    return digest


def verify_file_sha256(path: Path, expected_sha256: str, label: str = "", use_cache: bool = True) -> str:
    """严格校验单个文件的 SHA-256，不匹配时抛出 IntegrityError。"""
    p = Path(path)
    name = label or p.name
    if not p.is_file():
        raise IntegrityError(f"缺少受信任的模型文件: {name} ({p})")
    actual = compute_sha256(p, use_cache=use_cache)
    expected = expected_sha256.strip().lower()
    if actual != expected:
        raise IntegrityError(
            f"完整性校验失败，已拒绝加载 {name}！\n"
            f"  预期 SHA-256: {expected}\n"
            f"  实际 SHA-256: {actual}\n"
            f"请重新运行 `python setup_engines.py` 获取官方校验模型。"
        )
    return actual


def verify_geocalib_integrity(model_path: Optional[Path] = None, raise_on_error: bool = True) -> bool:
    """校验 GeoCalib ONNX 模型完整性。"""
    p = Path(model_path) if model_path is not None else (ENGINES_DIR / "geocalib" / "geocalib_fields.onnx")
    try:
        verify_file_sha256(p, GEOCALIB_SHA256, label="geocalib_fields.onnx")
        return True
    except IntegrityError:
        if raise_on_error:
            raise
        return False


def verify_superres_model_integrity(
    filename_or_path: str | Path,
    raise_on_error: bool = True,
) -> bool:
    """校验新一代内置 ONNX 超分模型文件的 SHA-256。"""
    raw = Path(filename_or_path)
    if raw.is_absolute() or len(raw.parts) > 1:
        p = raw
        fname = raw.name
    else:
        fname = raw.name
        p = SUPERRES_DIR / fname

    expected = SUPERRES_MODEL_SHA256.get(fname)
    if not expected:
        if raise_on_error:
            raise IntegrityError(f"未在官方校验白名单中的内置模型: {fname}")
        return False
    try:
        verify_file_sha256(p, expected, label=f"superres/{fname}")
        return True
    except IntegrityError:
        if raise_on_error:
            raise
        return False


def safe_extract_zip(zip_path: Path, dest_dir: Path, allowed_rel_paths: Optional[set[str]] = None) -> None:
    """安全解压 ZIP：阻断 ZipSlip 路径穿越，并可选仅解压白名单相对路径。"""
    dest_root = Path(dest_dir).resolve()
    dest_root.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(zip_path, "r") as zf:
        for member in zf.infolist():
            if member.is_dir():
                continue
            rel_norm = member.filename.replace("\\", "/").lstrip("/")
            if ".." in Path(rel_norm).parts or ":" in rel_norm:
                raise IntegrityError(f"ZIP 包含非法路径穿越成员: {member.filename}")
            if allowed_rel_paths is not None and rel_norm not in allowed_rel_paths:
                continue
            target = (dest_root / rel_norm).resolve()
            try:
                target.relative_to(dest_root)
            except ValueError as exc:
                raise IntegrityError(f"ZIP 成员越界目标目录: {member.filename}") from exc
            target.parent.mkdir(parents=True, exist_ok=True)
            with zf.open(member, "r") as src_f, open(target, "wb") as dst_f:
                while True:
                    buf = src_f.read(512 * 1024)
                    if not buf:
                        break
                    dst_f.write(buf)
