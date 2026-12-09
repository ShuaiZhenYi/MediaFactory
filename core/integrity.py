"""AI 引擎可执行文件与预训练模型 SHA-256 完整性校验模块。

所有外部下载的模型与二进制文件在落盘前及运行时启动前均强制校验固定 SHA-256，
防止上游可变分支被篡改、中间人替换或残缺文件被直接执行。
"""

from __future__ import annotations

import hashlib
import os
import threading
import zipfile
from pathlib import Path
from typing import Dict, Iterable, Optional, Tuple

ROOT_DIR = Path(__file__).resolve().parent.parent
ENGINES_DIR = ROOT_DIR / "engines"

# GeoCalib ECCV 2024 ONNX 模型固定 SHA-256 校验值
GEOCALIB_REL_PATH = "geocalib/geocalib_fields.onnx"
GEOCALIB_SHA256 = "b1fe194b673424909c7f47edb75abb0a7ddc96e54f6ce659875abfc8ebdf7b8b"

# Real-ESRGAN NCNN Vulkan v0.2.5.0 (20220424 Windows 官方发布包) 关键文件 SHA-256 白名单
REALESRGAN_FILE_SHA256: Dict[str, str] = {
    "realesrgan-ncnn-vulkan.exe": "07e49f7cbb4ede01ae4dd4c399d3a7e5846e3d2085c3128eff881e55cb7b1a0c",
    "vcomp140.dll": "8f72ef2e483465444b2059fc6744d6cb22cd8d8a27f6fa56befd2a42dcd0f78b",
    "vcomp140d.dll": "34980f5a28002967d4f2659b10a417b1b9a242e240195947c89195083d146c53",
    "models/realesr-animevideov3-x2.bin": "548a36f9c3f4ab8da56cd3b13badf23968bee207b396dad14d04b830e5f2ab2d",
    "models/realesr-animevideov3-x2.param": "b88ff4f00ebf019a7fdac17fdd45a7fd3665d37509efc5baf2e4da2e24420a04",
    "models/realesr-animevideov3-x3.bin": "548a36f9c3f4ab8da56cd3b13badf23968bee207b396dad14d04b830e5f2ab2d",
    "models/realesr-animevideov3-x3.param": "d1a5755008791d09b57e3425fc9dd0bd26b00fdf79c606210bc0e693f8230881",
    "models/realesr-animevideov3-x4.bin": "548a36f9c3f4ab8da56cd3b13badf23968bee207b396dad14d04b830e5f2ab2d",
    "models/realesr-animevideov3-x4.param": "850a248e7c14c27e5bd8cf7265113a9441036a7db63963bb8aa5169d788a435e",
    "models/realesrgan-x4plus-anime.bin": "fe01c269cfd10cdef8e018ab66ebe750cf79c7af4d1f9c16c737e1295229bacc",
    "models/realesrgan-x4plus-anime.param": "2b8fb6e0ae4d2d85704ca08c119a2f5ea40add4f2ecd512eb7f4cd44b6127ed4",
    "models/realesrgan-x4plus.bin": "713ee713b0353afaa27976f0563a64a5043bd70b9bd8936c2e26e25ebcdbcddf",
    "models/realesrgan-x4plus.param": "35330ececcea33b6c397a72548e788d5d53becee4734c50b7fada36e89f10a86",
}

REALESRGAN_OPTIONAL_DOCS = {"README_windows.md"}

# 进程内校验缓存：key = 绝对路径 -> (size, mtime_ns, sha256)
_HASH_CACHE: Dict[str, Tuple[int, int, str]] = {}
_CACHE_LOCK = threading.Lock()


class IntegrityError(RuntimeError):
    """模型或引擎二进制文件 SHA-256 校验失败异常。"""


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
        raise IntegrityError(f"缺少受信任的引擎/模型文件: {name} ({p})")
    actual = compute_sha256(p, use_cache=use_cache)
    expected = expected_sha256.strip().lower()
    if actual != expected:
        raise IntegrityError(
            f"完整性校验失败，已拒绝加载/执行 {name}！\n"
            f"  预期 SHA-256: {expected}\n"
            f"  实际 SHA-256: {actual}\n"
            f"请重新运行 `python setup_engines.py` 获取官方校验文件。"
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


def _required_realesrgan_files(model_name: Optional[str] = None, native_scale: Optional[int] = None) -> Iterable[str]:
    files = ["realesrgan-ncnn-vulkan.exe"]
    if model_name is None:
        return list(REALESRGAN_FILE_SHA256.keys())
    if model_name == "realesr-animevideov3":
        sc = native_scale if native_scale in (2, 3, 4) else 2
        files += [
            f"models/realesr-animevideov3-x{sc}.bin",
            f"models/realesr-animevideov3-x{sc}.param",
        ]
    elif model_name in ("realesrgan-x4plus", "realesrgan-x4plus-anime"):
        files += [f"models/{model_name}.bin", f"models/{model_name}.param"]
    return files


def verify_realesrgan_integrity(
    engine_dir: Optional[Path] = None,
    model_name: Optional[str] = None,
    native_scale: Optional[int] = None,
    raise_on_error: bool = True,
) -> bool:
    """校验 Real-ESRGAN 可执行文件、伴生 DLL 及模型权重 SHA-256。"""
    base = Path(engine_dir) if engine_dir is not None else (ENGINES_DIR / "realesrgan")
    try:
        # 1. 必检可执行文件与目标模型权重
        for rel in _required_realesrgan_files(model_name=model_name, native_scale=native_scale):
            expected = REALESRGAN_FILE_SHA256.get(rel)
            if expected:
                verify_file_sha256(base / rel, expected, label=f"realesrgan/{rel}")
        # 2. 若同目录存在伴生 DLL（Windows DLL 劫持防护），必须也在白名单哈希内
        for dll_name in ("vcomp140.dll", "vcomp140d.dll"):
            dll_p = base / dll_name
            if dll_p.exists():
                verify_file_sha256(dll_p, REALESRGAN_FILE_SHA256[dll_name], label=f"realesrgan/{dll_name}")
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
            # 拒绝绝对路径、盘符、或含 .. 的成员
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
