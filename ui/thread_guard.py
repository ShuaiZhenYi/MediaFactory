"""Qt 后台线程安全退场托管器：防止关闭对话框时阻塞 GUI 或销毁仍在运行的 QThread。"""

from __future__ import annotations

import threading
from typing import Callable, Optional, Set

from PySide6.QtCore import QThread

_GUARD_LOCK = threading.Lock()
_DETACHED_THREADS: Set[QThread] = set()


def get_detached_thread_count() -> int:
    """返回当前由全局托管池看护、尚未结束的后台 QThread 数量（供测试与监控用）。"""
    with _GUARD_LOCK:
        return len(_DETACHED_THREADS)


def retire_qthread(
    worker: Optional[QThread],
    cancel_fn: Optional[Callable[[], None]] = None,
    wait_ms: int = 50,
) -> bool:
    """非阻塞安全退休 QThread：
    1. 触发取消回调并安全断开面向已关闭界面的信号连接；
    2. 仅短等 <=50ms（绝不冻结 GUI 主线程）；
    3. 若线程仍在运行，则将其转交模块级全局托管池，待 `finished` 信号触发后再释放并 `deleteLater()`，
       彻底杜绝「QThread: Destroyed while thread is still running」崩溃。

    返回 True 表示线程已立即退出，False 表示已安全托管至后台自然结束。
    """
    if worker is None:
        return True

    if cancel_fn is not None:
        try:
            cancel_fn()
        except Exception:
            pass
    elif hasattr(worker, "cancel_event"):
        try:
            getattr(worker, "cancel_event").set()
        except Exception:
            pass
    elif hasattr(worker, "request_cancel"):
        try:
            getattr(worker, "request_cancel")()
        except Exception:
            pass

    try:
        worker.requestInterruption()
    except Exception:
        pass

    try:
        worker.disconnect()
    except Exception:
        pass

    if not worker.isRunning():
        try:
            worker.setParent(None)
            worker.deleteLater()
        except Exception:
            pass
        return True

    # 短等极小窗口，若恰好可立即回收则直接清理
    if wait_ms > 0:
        try:
            if worker.wait(min(100, int(wait_ms))):
                try:
                    worker.setParent(None)
                    worker.deleteLater()
                except Exception:
                    pass
                return True
        except Exception:
            pass

    # 线程仍在运行：脱离父对象并托管至全局池，直到 finished 后才移除引用并安全销毁
    try:
        worker.setParent(None)
    except Exception:
        pass

    with _GUARD_LOCK:
        _DETACHED_THREADS.add(worker)

    def _on_detached_finished(w: QThread = worker) -> None:
        with _GUARD_LOCK:
            _DETACHED_THREADS.discard(w)
        try:
            w.deleteLater()
        except Exception:
            pass

    try:
        worker.finished.connect(_on_detached_finished)
    except Exception:
        pass

    # 双重检查避免 connect 与 finished 瞬时竞态导致滞留集合
    if not worker.isRunning():
        _on_detached_finished(worker)
        return True

    return False
