"""硬件能力自动探测与加速调度模块。

支持自动检测并实测验证：
- NVIDIA NVENC (H.264 / HEVC / AV1)
- Intel Quick Sync Video (QSV)
- AMD AMF
- OpenCV OpenCL (GPU UMat 加速)
- 多核 CPU 并行线程调度
"""

from __future__ import annotations

import os
import shutil
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from typing import Dict, List, Optional

import cv2
import psutil

try:
    import imageio_ffmpeg
except ImportError:
    imageio_ffmpeg = None


# Windows 下静默启动子进程标志，避免闪烁黑框
CREATE_NO_WINDOW = getattr(subprocess, "CREATE_NO_WINDOW", 0)


@dataclass
class HardwareCapabilities:
    ffmpeg_path: str = ""
    cpu_name: str = ""
    cpu_physical_cores: int = 4
    cpu_logical_cores: int = 8
    gpu_names: List[str] = field(default_factory=list)
    nvenc_h264: bool = False
    nvenc_hevc: bool = False
    nvenc_av1: bool = False
    qsv_h264: bool = False
    qsv_hevc: bool = False
    amf_h264: bool = False
    amf_hevc: bool = False
    opencl_available: bool = False
    opencl_device: str = ""
    cuda_hwaccel: bool = False

    @property
    def best_backend(self) -> str:
        if self.nvenc_h264:
            return "nvenc"
        if self.qsv_h264:
            return "qsv"
        if self.amf_h264:
            return "amf"
        return "cpu"

    @property
    def recommended_image_workers(self) -> int:
        # OpenCV C++ 底层会释放 GIL，但过高线程数会引起内存带宽竞争
        return max(2, min(12, self.cpu_logical_cores // 2))

    @property
    def recommended_video_workers(self) -> int:
        # 消费级 GPU NVENC 并发编码路数受驱动限制，2 路并行兼顾满载与稳定
        if self.nvenc_h264 or self.qsv_h264:
            return 2
        return max(1, min(3, self.cpu_physical_cores // 4))

    def summary_text(self) -> str:
        parts = []
        if self.nvenc_h264:
            gpu = self.gpu_names[0] if self.gpu_names else "NVIDIA GPU"
            codecs = ["H.264"]
            if self.nvenc_hevc:
                codecs.append("HEVC")
            if self.nvenc_av1:
                codecs.append("AV1")
            parts.append(f"NVENC ({gpu} / {'·'.join(codecs)})")
        elif self.qsv_h264:
            parts.append("Intel QSV 硬件加速")
        elif self.amf_h264:
            parts.append("AMD AMF 硬件加速")
        else:
            parts.append("CPU 多核软件编码")

        if self.opencl_available:
            dev = self.opencl_device or "GPU"
            parts.append(f"OpenCL ({dev})")
        parts.append(f"CPU {self.cpu_logical_cores} 线程")
        return "  |  ".join(parts)


@dataclass
class HardwareSettings:
    """用户可切换的硬件加速运行时配置。"""

    preferred_backend: str = "auto"  # auto / nvenc / qsv / amf / cpu
    use_opencl: bool = True
    image_workers: int = 8
    video_workers: int = 2
    use_hw_decode: bool = True


_CACHED_CAPS: Optional[HardwareCapabilities] = None


def find_ffmpeg() -> str:
    """查找可用的 FFmpeg 可执行文件（优先系统 PATH，否则使用 imageio-ffmpeg 内嵌版）。"""
    sys_ff = shutil.which("ffmpeg")
    if sys_ff:
        return sys_ff
    if imageio_ffmpeg is not None:
        try:
            return imageio_ffmpeg.get_ffmpeg_exe()
        except Exception:
            pass
    return ""


def _probe_encoder(ffmpeg_path: str, encoder: str) -> bool:
    """实际试编码 1 帧验证指定硬件编码器在当前驱动与显卡上是否真正可用。"""
    if not ffmpeg_path:
        return False
    cmd = [
        ffmpeg_path,
        "-hide_banner",
        "-loglevel",
        "error",
        "-f",
        "lavfi",
        "-i",
        "color=c=black:s=256x256:r=25:d=0.05",
        "-frames:v",
        "1",
        "-c:v",
        encoder,
        "-f",
        "null",
        "-",
    ]
    try:
        res = subprocess.run(
            cmd,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            timeout=5,
            creationflags=CREATE_NO_WINDOW,
        )
        return res.returncode == 0
    except Exception:
        return False


def _query_nvidia_gpus() -> List[str]:
    gpus: List[str] = []
    smi = shutil.which("nvidia-smi")
    if not smi:
        return gpus
    try:
        out = subprocess.check_output(
            [smi, "--query-gpu=name", "--format=csv,noheader"],
            text=True,
            timeout=3,
            creationflags=CREATE_NO_WINDOW,
        )
        for line in out.splitlines():
            name = line.strip()
            if name:
                gpus.append(name)
    except Exception:
        pass
    return gpus


def detect_hardware(force_refresh: bool = False) -> HardwareCapabilities:
    """探测本机软硬件加速能力并缓存结果。"""
    global _CACHED_CAPS
    if _CACHED_CAPS is not None and not force_refresh:
        return _CACHED_CAPS

    caps = HardwareCapabilities()
    caps.ffmpeg_path = find_ffmpeg()
    caps.cpu_physical_cores = psutil.cpu_count(logical=False) or 4
    caps.cpu_logical_cores = psutil.cpu_count(logical=True) or 8

    def _init_opencl() -> tuple[bool, str]:
        try:
            cv2.setNumThreads(caps.cpu_logical_cores)
            if cv2.ocl.haveOpenCL():
                cv2.ocl.setUseOpenCL(True)
                ok_ocl = cv2.ocl.useOpenCL()
                try:
                    dev_name = cv2.ocl.Device.getDefault().name().strip()
                except Exception:
                    dev_name = "OpenCL GPU"
                return ok_ocl, dev_name
        except Exception:
            pass
        return False, ""

    def _query_encoders() -> str:
        if not caps.ffmpeg_path:
            return ""
        try:
            return subprocess.check_output(
                [caps.ffmpeg_path, "-hide_banner", "-encoders"],
                text=True,
                stderr=subprocess.STDOUT,
                timeout=5,
                creationflags=CREATE_NO_WINDOW,
            )
        except Exception:
            return ""

    # 并行执行 nvidia-smi、OpenCL 初始化与 FFmpeg 编码器列表探测，缩减冷启动耗时
    with ThreadPoolExecutor(max_workers=3, thread_name_prefix="mf-hw-probe") as pool:
        f_gpus = pool.submit(_query_nvidia_gpus)
        f_ocl = pool.submit(_init_opencl)
        f_enc = pool.submit(_query_encoders)
        caps.gpu_names = f_gpus.result()
        caps.opencl_available, caps.opencl_device = f_ocl.result()
        enc_out = f_enc.result()

    # 并行实测可用硬件编码器（避免 3 路探针串行等待）
    if caps.ffmpeg_path and enc_out:
        if "h264_nvenc" in enc_out and (caps.gpu_names or sys.platform == "win32"):
            caps.nvenc_h264 = _probe_encoder(caps.ffmpeg_path, "h264_nvenc")
            if caps.nvenc_h264:
                caps.cuda_hwaccel = True
                with ThreadPoolExecutor(max_workers=2, thread_name_prefix="mf-nv-probe") as nv_pool:
                    f_hevc = nv_pool.submit(_probe_encoder, caps.ffmpeg_path, "hevc_nvenc") if "hevc_nvenc" in enc_out else None
                    f_av1 = nv_pool.submit(_probe_encoder, caps.ffmpeg_path, "av1_nvenc") if "av1_nvenc" in enc_out else None
                    if f_hevc is not None:
                        caps.nvenc_hevc = f_hevc.result()
                    if f_av1 is not None:
                        caps.nvenc_av1 = f_av1.result()

        # 若无 NVENC 再探 Intel QSV 与 AMD AMF（避免无意义耗时）
        if not caps.nvenc_h264 and "h264_qsv" in enc_out:
            caps.qsv_h264 = _probe_encoder(caps.ffmpeg_path, "h264_qsv")
            if caps.qsv_h264 and "hevc_qsv" in enc_out:
                caps.qsv_hevc = _probe_encoder(caps.ffmpeg_path, "hevc_qsv")

        if not caps.nvenc_h264 and not caps.qsv_h264 and "h264_amf" in enc_out:
            caps.amf_h264 = _probe_encoder(caps.ffmpeg_path, "h264_amf")
            if caps.amf_h264 and "hevc_amf" in enc_out:
                caps.amf_hevc = _probe_encoder(caps.ffmpeg_path, "hevc_amf")

    _CACHED_CAPS = caps
    return caps


def resolve_video_encoder(
    codec_family: str,
    caps: HardwareCapabilities,
    settings: HardwareSettings,
    quality_crf: int = 22,
) -> Dict[str, object]:
    """根据目标编码族（h264 / hevc / av1 / vp9 / mjpeg）和当前硬件配置生成最优 FFmpeg 编码参数。"""
    backend = settings.preferred_backend
    if backend == "auto":
        backend = caps.best_backend

    # 仅 H.264 / HEVC / AV1 走硬编，其他容器特定编码（如 WebM VP9）走多线程软编
    codec_family = codec_family.lower()

    if codec_family == "h264":
        if backend == "nvenc" and caps.nvenc_h264:
            return {
                "encoder": "h264_nvenc",
                "label": "NVIDIA NVENC H.264",
                "args": [
                    "-c:v", "h264_nvenc",
                    "-preset", "p4",
                    "-tune", "hq",
                    "-rc", "vbr",
                    "-cq", str(max(14, min(36, quality_crf + 2))),
                    "-b:v", "0",
                    "-pix_fmt", "yuv420p",
                ],
            }
        if backend == "qsv" and caps.qsv_h264:
            return {
                "encoder": "h264_qsv",
                "label": "Intel QSV H.264",
                "args": [
                    "-c:v", "h264_qsv",
                    "-global_quality", str(max(16, min(35, quality_crf + 2))),
                    "-pix_fmt", "nv12",
                ],
            }
        if backend == "amf" and caps.amf_h264:
            return {
                "encoder": "h264_amf",
                "label": "AMD AMF H.264",
                "args": [
                    "-c:v", "h264_amf",
                    "-quality", "balanced",
                    "-rc", "cqp",
                    "-qp_i", str(quality_crf),
                    "-qp_p", str(quality_crf + 2),
                    "-pix_fmt", "yuv420p",
                ],
            }
        return {
            "encoder": "libx264",
            "label": "CPU x264 多核",
            "args": [
                "-c:v", "libx264",
                "-preset", "fast",
                "-crf", str(quality_crf),
                "-threads", str(caps.cpu_logical_cores),
                "-pix_fmt", "yuv420p",
            ],
        }

    if codec_family in ("hevc", "h265"):
        if backend == "nvenc" and caps.nvenc_hevc:
            return {
                "encoder": "hevc_nvenc",
                "label": "NVIDIA NVENC HEVC",
                "args": [
                    "-c:v", "hevc_nvenc",
                    "-preset", "p4",
                    "-rc", "vbr",
                    "-cq", str(max(16, min(38, quality_crf + 4))),
                    "-b:v", "0",
                    "-pix_fmt", "yuv420p",
                ],
            }
        if backend == "qsv" and caps.qsv_hevc:
            return {
                "encoder": "hevc_qsv",
                "label": "Intel QSV HEVC",
                "args": [
                    "-c:v", "hevc_qsv",
                    "-global_quality", str(max(18, min(36, quality_crf + 4))),
                ],
            }
        return {
            "encoder": "libx265",
            "label": "CPU x265 多核",
            "args": [
                "-c:v", "libx265",
                "-preset", "fast",
                "-crf", str(quality_crf + 3),
                "-pix_fmt", "yuv420p",
            ],
        }

    if codec_family == "av1":
        if backend == "nvenc" and caps.nvenc_av1:
            return {
                "encoder": "av1_nvenc",
                "label": "NVIDIA NVENC AV1",
                "args": [
                    "-c:v", "av1_nvenc",
                    "-preset", "p4",
                    "-rc", "vbr",
                    "-cq", str(max(20, min(42, quality_crf + 6))),
                    "-b:v", "0",
                    "-pix_fmt", "yuv420p",
                ],
            }
        return {
            "encoder": "libsvtav1",
            "label": "CPU SVT-AV1",
            "args": ["-c:v", "libsvtav1", "-crf", str(quality_crf + 8), "-pix_fmt", "yuv420p"],
        }

    if codec_family == "vp9":
        return {
            "encoder": "libvpx-vp9",
            "label": "CPU VP9 多核",
            "args": [
                "-c:v", "libvpx-vp9",
                "-crf", str(max(20, min(42, quality_crf + 8))),
                "-b:v", "0",
                "-row-mt", "1",
                "-threads", str(min(16, caps.cpu_logical_cores)),
                "-pix_fmt", "yuv420p",
            ],
        }

    # 默认兜底
    return {
        "encoder": "libx264",
        "label": "CPU x264",
        "args": ["-c:v", "libx264", "-preset", "fast", "-crf", str(quality_crf), "-pix_fmt", "yuv420p"],
    }


def apply_opencl_setting(enabled: bool) -> bool:
    """动态启用或关闭 OpenCV OpenCL GPU 加速。"""
    try:
        if cv2.ocl.haveOpenCL():
            cv2.ocl.setUseOpenCL(bool(enabled))
            return cv2.ocl.useOpenCL()
    except Exception:
        pass
    return False
