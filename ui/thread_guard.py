"""Qt 后台线程安全退场托管器：防止关闭对话框时阻塞 GUI 或销毁仍在运行的 QThread。"""

from __future__ import annotations

import atexit
import threading
from typing import Callable, Optional, Set

from PySide6.QtCore import QCoreApplication, QThread

_GUARD_LOCK = threading.Lock()
_DETACHED_THREADS: Set[QThread] = set()
_EXIT_HOOK_REGISTERED = False


def get_detached_thread_count() -> int:
    """返回当前由全局托管池看护、尚未结束的后台 QThread 数量（供测试与监控用）。"""
    with _GUARD_LOCK:
        return len(_DETACHED_THREADS)


def wait_all_detached_threads(timeout_ms: int = 4000) -> None:
    """在应用彻底退出前温和等待并清空全局托管线程，避免解释器销毁 QApplication 时触发 QThread 析构异常。"""
    with _GUARD_LOCK:
        threads = list(_DETACHED_THREADS)
    for w in threads:
        try:
            if w.isRunning():
                w.requestInterruption()
                w.wait(timeout_ms)
        except Exception:
            pass
    with _GUARD_LOCK:
        _DETACHED_THREADS.clear()


def _ensure_exit_hooks() -> None:
    global _EXIT_HOOK_REGISTERED
    if _EXIT_HOOK_REGISTERED:
        return
    _EXIT_HOOK_REGISTERED = True
    try:
        app = QCoreApplication.instance()
        if app is not None:
            app.aboutToQuit.connect(wait_all_detached_threads)
    except Exception:
        pass
    atexit.register(wait_all_detached_threads)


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

    _ensure_exit_hooks()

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

    if not worker.isRunning():
        _on_detached_finished(worker)
        return True

    return False
