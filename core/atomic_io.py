"""原子化暂存输出与排他发布工具：防止异常中断残留空/半成品、并发覆盖已有文件或大小写卷撞键。"""

from __future__ import annotations

import errno
import os
import shutil
import sys
import threading
import uuid
from contextlib import contextmanager
from pathlib import Path
from typing import Collection, Iterator, Optional, Set


_RESERVE_LOCK = threading.Lock()
_RESERVED_KEYS: Set[str] = set()
_CASE_CACHE_LOCK = threading.Lock()
_CASE_INSENSITIVE_DEV_CACHE: dict[int, bool] = {}


def is_case_insensitive_dir(dir_path: str | Path) -> bool:
    """准确判断目标目录所在文件系统是否大小写不敏感（结果按设备号缓存，不触碰任何已有文件）。"""
    if os.name == "nt":
        return True

    p = Path(os.path.abspath(str(dir_path)))
    probe_dir = p
    while not probe_dir.exists() and probe_dir.parent != probe_dir:
        probe_dir = probe_dir.parent

    try:
        st_dev = os.stat(probe_dir).st_dev
    except OSError:
        return sys.platform == "darwin"

    with _CASE_CACHE_LOCK:
        cached = _CASE_INSENSITIVE_DEV_CACHE.get(st_dev)
        if cached is not None:
            return cached

    detected: Optional[bool] = None
    # 优先利用目录内已存在文件做只读探测（零磁盘写入）
    try:
        with os.scandir(probe_dir) as it:
            for entry in it:
                swapped = entry.name.swapcase()
                if swapped == entry.name:
                    continue
                alt = probe_dir / swapped
                try:
                    if alt.exists() and os.path.samefile(entry.path, alt):
                        detected = True
                        break
                    detected = False
                    break
                except OSError:
                    continue
    except OSError:
        pass

    # 若目录为空或仅含无字母文件名，用随机 UUID 排他临时文件探测（O_EXCL 不覆盖任何用户文件）
    if detected is None:
        token = uuid.uuid4().hex[:10]
        lower_name = f".mf_ci_{token}a"
        upper_name = f".mf_ci_{token}A"
        lower_p = probe_dir / lower_name
        upper_p = probe_dir / upper_name
        fd = None
        try:
            fd = os.open(str(lower_p), os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600)
            os.close(fd)
            fd = None
            try:
                detected = upper_p.exists() and os.path.samefile(lower_p, upper_p)
            except OSError:
                detected = False
        except OSError:
            detected = sys.platform == "darwin"
        finally:
            if fd is not None:
                try:
                    os.close(fd)
                except OSError:
                    pass
            try:
                lower_p.unlink(missing_ok=True)
            except OSError:
                pass

    with _CASE_CACHE_LOCK:
        _CASE_INSENSITIVE_DEV_CACHE[st_dev] = bool(detected)
    return bool(detected)


def normalize_path_key(path: str | Path) -> str:
    """按目标卷真实大小写规则返回一致的路径去重键（解决大小写敏感与不敏感卷差异）。"""
    abs_path = os.path.normpath(os.path.abspath(str(path)))
    parent_dir = os.path.dirname(abs_path) or "."
    if is_case_insensitive_dir(parent_dir):
        return abs_path.lower()
    return abs_path


def make_staging_path(final_path: str | Path) -> Path:
    """在目标同目录下生成隐蔽临时文件路径，避免跨盘移动并隐藏未完成文件。"""
    dst = Path(final_path)
    token = uuid.uuid4().hex[:10]
    return dst.parent / f".{dst.stem}.mf_tmp_{token}{dst.suffix}"


def cleanup_temp_file(path: str | Path) -> None:
    """安全删除临时文件，忽略缺失或只读等非致命异常。"""
    try:
        p = Path(path)
        if p.is_file():
            p.unlink(missing_ok=True)
    except Exception:
        pass


def reserve_output_path(path: str | Path) -> str:
    """在进程级共享预留池中登记输出路径，防止并发任务撞车。"""
    key = normalize_path_key(path)
    with _RESERVE_LOCK:
        _RESERVED_KEYS.add(key)
    return str(path)


def release_output_path(path: str | Path) -> None:
    """从进程级共享预留池释放输出路径。"""
    if not path:
        return
    key = normalize_path_key(path)
    with _RESERVE_LOCK:
        _RESERVED_KEYS.discard(key)


def claim_unique_output_path(
    input_path: str | Path,
    output_dir: str | Path,
    target_ext: str,
    suffix: str = "",
    reserved_paths: Optional[Collection[str]] = None,
) -> str:
    """线程安全地生成一个既不覆盖磁盘已有文件、也不与进程内其它排队/任务链路径冲突的输出路径并立即占坑。"""
    p = Path(input_path)
    out_folder = Path(output_dir) if output_dir else p.parent / "MediaFactory_Output"
    out_folder.mkdir(parents=True, exist_ok=True)

    extra_keys: Set[str] = {normalize_path_key(r) for r in reserved_paths} if reserved_paths else set()
    src_key = normalize_path_key(p)

    ext = target_ext if target_ext.startswith(".") else f".{target_ext}"
    stem = f"{p.stem}{suffix}"

    with _RESERVE_LOCK:
        idx = 1
        candidate = out_folder / f"{stem}{ext}"
        while True:
            cand_key = normalize_path_key(candidate)
            if (
                not candidate.exists()
                and cand_key != src_key
                and cand_key not in extra_keys
                and cand_key not in _RESERVED_KEYS
            ):
                _RESERVED_KEYS.add(cand_key)
                return str(candidate)
            candidate = out_folder / f"{stem}_{idx}{ext}"
            idx += 1


def _exclusive_copy_publish(src: Path, dst: Path) -> None:
    """在跨文件系统无法硬链接时，使用 O_CREAT|O_EXCL 原子排他拷贝发布。"""
    flags = os.O_CREAT | os.O_EXCL | os.O_WRONLY | getattr(os, "O_BINARY", 0)
    with _RESERVE_LOCK:
        if dst.exists():
            raise FileExistsError(errno.EEXIST, f"目标文件已存在，拒绝静默覆盖: {dst}", str(dst))
        fd = os.open(str(dst), flags, 0o666)
        try:
            with os.fdopen(fd, "wb") as f_dst, open(str(src), "rb") as f_src:
                shutil.copyfileobj(f_src, f_dst, length=1024 * 1024)
        except BaseException:
            cleanup_temp_file(dst)
            raise
    cleanup_temp_file(src)


def publish_staged_file(
    staged_path: str | Path,
    final_path: str | Path,
    allow_overwrite: bool = False,
) -> None:
    """校验暂存文件非空后，原子发布到最终目标路径；默认绝不静默覆盖已有成品。"""
    src = Path(staged_path)
    dst = Path(final_path)
    if not src.is_file() or src.stat().st_size <= 0:
        cleanup_temp_file(src)
        raise RuntimeError(f"导出文件为空或未生成: {dst.name}")
    dst.parent.mkdir(parents=True, exist_ok=True)

    if allow_overwrite:
        os.replace(str(src), str(dst))
        return

    # 默认严禁静默覆盖：优先使用原子硬链接 os.link（遇到已存在目标会直接抛 FileExistsError）
    try:
        if dst.exists():
            raise FileExistsError(errno.EEXIST, f"目标文件已存在，拒绝静默覆盖: {dst}", str(dst))
        os.link(str(src), str(dst))
        cleanup_temp_file(src)
        return
    except FileExistsError:
        cleanup_temp_file(src)
        raise
    except OSError as exc:
        # 仅当所在文件系统不支持硬链接或跨设备时回退排他拷贝（如 EXDEV / ENOTSUP / EPERM 等）
        if exc.errno in (errno.EEXIST,):
            cleanup_temp_file(src)
            raise FileExistsError(errno.EEXIST, f"目标文件已存在，拒绝静默覆盖: {dst}", str(dst)) from exc
        try:
            _exclusive_copy_publish(src, dst)
        except BaseException:
            cleanup_temp_file(src)
            raise


@contextmanager
def staged_output_path(
    final_path: str | Path,
    allow_overwrite: bool = False,
) -> Iterator[str]:
    """上下文管理器：产出同目录临时文件路径；成功则原子发布，失败仅删临时文件。"""
    tmp = make_staging_path(final_path)
    try:
        yield str(tmp)
        publish_staged_file(tmp, final_path, allow_overwrite=allow_overwrite)
    except BaseException:
        cleanup_temp_file(tmp)
        raise
