"""安全输出路径规范化与原子发布工具。

保证：
1. 所有图片/视频导出先写入同目录唯一临时文件，绝不直接覆写目标成品。
2. 仅当处理完全成功且输出非空时，才通过 os.replace 原子发布到最终路径。
3. 任意异常或用户取消时，仅清理本次任务自己的临时文件，永不误删其它任务的成品。
"""

from __future__ import annotations

import os
import uuid
from contextlib import contextmanager
from pathlib import Path
from typing import Iterator


def normalize_path_key(path: str | Path) -> str:
    """返回跨平台一致的规范化路径键（用于排队路径去重集合）。"""
    return os.path.normcase(os.path.abspath(str(path)))


def make_staging_path(final_path: str | Path) -> Path:
    """在目标路径同目录下生成保留扩展名的唯一暂存路径。"""
    dst = Path(final_path)
    dst.parent.mkdir(parents=True, exist_ok=True)
    token = uuid.uuid4().hex[:10]
    ext = dst.suffix or ""
    return dst.parent / f".{dst.stem}.mf_tmp_{token}{ext}"


def cleanup_temp_file(path: str | Path) -> None:
    """静默删除临时暂存文件（忽略不存在或权限占用）。"""
    try:
        p = Path(path)
        if p.exists():
            p.unlink()
    except OSError:
        pass


def publish_staged_file(staged_path: str | Path, final_path: str | Path) -> None:
    """校验暂存文件非空后，原子发布到最终目标路径。"""
    src = Path(staged_path)
    dst = Path(final_path)
    if not src.is_file() or src.stat().st_size <= 0:
        cleanup_temp_file(src)
        raise RuntimeError(f"导出文件为空或未生成: {dst.name}")
    dst.parent.mkdir(parents=True, exist_ok=True)
    os.replace(str(src), str(dst))


@contextmanager
def staged_output_path(final_path: str | Path) -> Iterator[str]:
    """上下文管理器：产出同目录临时文件路径；成功则原子发布，失败仅删临时文件。"""
    tmp = make_staging_path(final_path)
    try:
        yield str(tmp)
        publish_staged_file(tmp, final_path)
    except BaseException:
        cleanup_temp_file(tmp)
        raise
