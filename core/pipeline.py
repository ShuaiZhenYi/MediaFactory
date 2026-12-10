"""可交互分段智能任务链引擎（Hybrid Pipeline Engine）。

核心设计：解决“某些步骤必须等上一步完成后，基于最新画面在运行前一刻才能人工确认（如框选人物/点黑板四角）”的痛点！
支持两类节点自由组合：
- 全自动节点：智能去畸变（自动诊断）、画质与分辨率增强、视频剪辑/倍速/压缩、图片缩放调色转换
- 运行时交互检查点节点（Human-in-the-Loop）：运行到本步前自动暂停，把上一步真实产出文件弹入对应交互工作台
  让用户基于最新画面确认参数（选 4 点 / 框人物 / 复核畸变 / 调画质），点击确认后无缝自动续跑后续步骤。

中间产物画质保护：
- 图片中间步骤自动走无损 PNG 传递，避免多次有损压缩
- 视频中间步骤走高质量 NVENC (CRF 15) 并保留原音轨，完成后自动清理临时文件
"""

from __future__ import annotations

import shutil
import tempfile
import threading
import time
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Dict, List, Optional, Set, Tuple

from .atomic_io import normalize_path_key, release_output_path
from .enhance_ops import (
    DEFAULT_PHOTO_MODEL,
    DEFAULT_VIDEO_MODEL,
    EnhanceParams,
    process_image_enhance,
    process_video_enhance,
)
from .hardware import HardwareSettings
from .image_ops import ImageProcessOptions, process_image_file
from .media_info import classify_media
from .task_manager import build_unique_output_path
from .tracker_crop import TrackCropParams, crop_single_image_subject, process_video_track_crop
from .undistort import UndistortParams
from .video_ops import VideoProcessOptions, process_video_file

# 回调签名
StepProgressCallback = Callable[[int, int, float, str], None]  # step_idx, total_steps, step_pct, message
StepStatusCallback = Callable[[int, str, str], None]  # step_idx, status_tag, detail
# 交互确认回调：(step_idx, step, current_input_path) -> 确认后的 options；返回 None 表示用户取消任务链
ConfirmCallback = Callable[[int, "PipelineStep", str], Optional[object]]


STEP_META: Dict[str, Dict[str, object]] = {
    "undistort": {
        "title": "智能去畸变",
        "desc": "自动检测并矫正镜头畸变与视角倾角",
        "default_confirm": False,
        "supports": {"image", "video"},
    },
    "perspective": {
        "title": "四点透视拉平",
        "desc": "基于当前画面选四个角点拍平黑板/文档",
        "default_confirm": True,
        "supports": {"image", "video"},
    },
    "track_crop": {
        "title": "跟随剪切",
        "desc": "框选人物或物品，云台防抖跟拍裁切",
        "default_confirm": True,
        "supports": {"image", "video"},
    },
    "enhance": {
        "title": "画质与超分增强",
        "desc": "照片 DAT-2 / 视频 SPAN 新一代 ONNX AI 超清重建",
        "default_confirm": False,
        "supports": {"image", "video"},
    },
    "video_trim": {
        "title": "视频剪辑与压缩",
        "desc": "片段裁切、改分辨率、调倍速与编码压缩",
        "default_confirm": False,
        "supports": {"video"},
    },
    "image_edit": {
        "title": "图片缩放与调色",
        "desc": "尺寸缩放、旋转、对比度锐化与格式转换",
        "default_confirm": False,
        "supports": {"image"},
    },
}


@dataclass
class PipelineStep:
    """任务链中的单个处理积木节点。"""

    kind: str  # undistort / perspective / track_crop / enhance / video_trim / image_edit
    step_id: str = field(default_factory=lambda: uuid.uuid4().hex[:8])
    require_confirm: bool = False
    summary: str = "默认智能配置"
    options: Optional[object] = None

    @property
    def title(self) -> str:
        return str(STEP_META.get(self.kind, {}).get("title", self.kind))

    def display_text(self, index: int) -> str:
        mode_tag = "⏸ 运行前弹窗确认" if self.require_confirm else "⚡ 自动执行"
        return f"第 {index + 1} 步  {self.title}  [{mode_tag}]  —  {self.summary}"


def make_default_step(kind: str, media_type: str = "video") -> PipelineStep:
    """创建一个带有合理开箱默认参数的任务链节点。"""
    meta = STEP_META[kind]
    req = bool(meta["default_confirm"])

    if kind == "undistort":
        u_p = UndistortParams(k1=0.0, k2=0.0, auto_crop=True, ensure_even_size=(media_type == "video"))
        if media_type == "image":
            opt: object = ImageProcessOptions(output_format="png", enable_undistort=True, auto_detect_undistort=True, undistort=u_p)
        else:
            opt = VideoProcessOptions(mode="visual_pipeline", output_format="mp4", enable_undistort=True, auto_detect_undistort=True, undistort=u_p)
        return PipelineStep(kind=kind, require_confirm=req, summary="全自动智能诊断并裁切黑角", options=opt)

    if kind == "perspective":
        return PipelineStep(kind=kind, require_confirm=True, summary="等待基于上一步画面选 4 个角点", options=None)

    if kind == "track_crop":
        return PipelineStep(kind=kind, require_confirm=True, summary="等待基于上一步画面框选人物/物品", options=None)

    if kind == "enhance":
        model = DEFAULT_PHOTO_MODEL if media_type == "image" else DEFAULT_VIDEO_MODEL
        opt = EnhanceParams(
            model_name=model,
            scale_factor=2.0,
            ai_blend=1.0,
            artifact_guard=0.65,
            output_format="png" if media_type == "image" else "mp4",
        )
        return PipelineStep(kind=kind, require_confirm=False, summary=f"新一代 ONNX AI · 2.0x ({model})", options=opt)

    if kind == "video_trim":
        opt = VideoProcessOptions(mode="convert", output_format="mp4", video_codec="h264", quality_crf=21)
        return PipelineStep(kind=kind, require_confirm=False, summary="MP4 H.264 硬编 (可点配置设剪辑/倍速)", options=opt)

    # image_edit
    opt = ImageProcessOptions(output_format="jpg", quality=94)
    return PipelineStep(kind=kind, require_confirm=False, summary="JPG 94% (可点配置设缩放/旋转/调色)", options=opt)


def build_preset_template(template_key: str, media_type: str) -> List[PipelineStep]:
    """返回常用高频一键任务链模板。"""
    if template_key == "crop_then_undistort":
        s1 = make_default_step("track_crop", media_type)
        s2 = make_default_step("undistort", media_type)
        s2.require_confirm = True
        s2.summary = "运行前弹窗确认（已裁剪偏心光心去畸变）"
        s3 = make_default_step("enhance", media_type)
        return [s1, s2, s3]
    if template_key == "wide_track_video":
        return [
            make_default_step("undistort", "video"),
            make_default_step("track_crop", "video"),
            make_default_step("enhance", "video"),
        ]
    if template_key == "wide_blackboard":
        s1 = make_default_step("undistort", media_type)
        s2 = make_default_step("perspective", media_type)
        s3 = make_default_step("enhance", media_type)
        if isinstance(s3.options, EnhanceParams):
            s3.options.model_name = "clearreality-span"
            s3.options.scale_factor = 2.0
            s3.options.ai_blend = 1.0
            s3.options.artifact_guard = 0.50
            s3.summary = "SPAN 板书/文档清晰化 · 2.0x (clearreality-span)"
        return [s1, s2, s3]
    if template_key == "restore_old_video":
        s1 = make_default_step("enhance", "video")
        if isinstance(s1.options, EnhanceParams):
            s1.options.model_name = DEFAULT_VIDEO_MODEL
            s1.options.scale_factor = 2.0
            s1.options.ai_blend = 0.95
            s1.options.artifact_guard = 0.70
            s1.summary = f"SPAN 视频画质修复 · 2.0x ({DEFAULT_VIDEO_MODEL})"
        s2 = make_default_step("video_trim", "video")
        if isinstance(s2.options, VideoProcessOptions):
            s2.options.video_codec = "hevc"
            s2.options.quality_crf = 22
            s2.summary = "HEVC (H.265) 硬件高效压缩输出"
        return [s1, s2]
    if template_key == "photo_polish":
        s1 = make_default_step("undistort", "image")
        s2 = make_default_step("enhance", "image")
        s3 = make_default_step("image_edit", "image")
        return [s1, s2, s3]
    return [make_default_step("undistort", media_type)]


def _clone_options_for_step(opt: object, is_intermediate: bool, media_type: str, final_ext: str) -> Tuple[object, str]:
    """中间步骤切换无损/高码率保护，最后一步输出最终格式，并强制对齐实际媒体类型防错派。"""
    import copy

    o = copy.deepcopy(opt)

    # 强媒体类型防错派守卫：防止“先载入视频模板、后拖入图片”（或反之）导致图片被扔进 NVENC 视频编码器！
    if media_type == "image" and isinstance(o, VideoProcessOptions):
        u_p = copy.deepcopy(o.undistort) if o.undistort is not None else None
        if u_p is not None:
            u_p.ensure_even_size = False
        p_p = copy.deepcopy(o.perspective) if o.perspective is not None else None
        if p_p is not None:
            p_p.ensure_even_size = False
        o = ImageProcessOptions(
            output_format="png" if is_intermediate else (final_ext or "jpg"),
            quality=100 if is_intermediate else 94,
            enable_undistort=o.enable_undistort,
            auto_detect_undistort=o.auto_detect_undistort,
            undistort=u_p,
            enable_perspective=o.enable_perspective,
            perspective=p_p,
        )
    elif media_type == "video" and isinstance(o, ImageProcessOptions):
        u_p = copy.deepcopy(o.undistort) if o.undistort is not None else None
        if u_p is not None:
            u_p.ensure_even_size = True
        p_p = copy.deepcopy(o.perspective) if o.perspective is not None else None
        if p_p is not None:
            p_p.ensure_even_size = True
        o = VideoProcessOptions(
            mode="visual_pipeline" if (o.enable_undistort or o.enable_perspective) else "convert",
            output_format="mp4" if is_intermediate else (final_ext or "mp4"),
            video_codec="h264",
            quality_crf=15 if is_intermediate else 20,
            enable_undistort=o.enable_undistort,
            auto_detect_undistort=o.auto_detect_undistort,
            undistort=u_p,
            enable_perspective=o.enable_perspective,
            perspective=p_p,
        )

    if is_intermediate:
        if media_type == "image":
            ext = "png"
            if hasattr(o, "output_format"):
                setattr(o, "output_format", "png")
            if hasattr(o, "quality"):
                setattr(o, "quality", 100)
            if hasattr(o, "image_quality"):
                setattr(o, "image_quality", 100)
        else:
            ext = "mp4"
            if hasattr(o, "output_format"):
                setattr(o, "output_format", "mp4")
            if hasattr(o, "quality_crf"):
                setattr(o, "quality_crf", 15)
            if hasattr(o, "video_codec"):
                setattr(o, "video_codec", "h264")
        return o, ext

    # 最后一步
    ext = final_ext or getattr(o, "output_format", "png" if media_type == "image" else "mp4")
    if hasattr(o, "output_format"):
        setattr(o, "output_format", ext)
    return o, ext


def execute_pipeline(
    input_path: str,
    steps: List[PipelineStep],
    output_dir: str,
    final_format: str,
    hw_settings: HardwareSettings,
    confirm_cb: Optional[ConfirmCallback] = None,
    progress_cb: Optional[StepProgressCallback] = None,
    status_cb: Optional[StepStatusCallback] = None,
    cancel_event: Optional[threading.Event] = None,
    reserved_outputs: Optional[Set[str]] = None,
) -> str:
    """顺序执行整条任务链（含运行时交互检查点挂起确认与临时中间产物自动清理），返回最终输出路径。"""
    if not steps:
        raise ValueError("任务链为空，请至少添加一个处理步骤")

    mtype = classify_media(input_path)
    if mtype not in ("image", "video"):
        raise ValueError(f"不支持的文件类型: {input_path}")

    tmp_dir = Path(tempfile.mkdtemp(prefix="mf_chain_"))
    current_input = input_path
    total = len(steps)
    claimed_final_outputs: List[str] = []

    try:
        for idx, step in enumerate(steps):
            if cancel_event and cancel_event.is_set():
                raise InterruptedError("任务链已取消")

            cur_mtype = classify_media(current_input)
            supported_types = STEP_META.get(step.kind, {}).get("supports", {"image", "video"})
            if cur_mtype not in supported_types:
                raise ValueError(
                    f"第 {idx + 1} 步「{step.title}」不支持当前媒体类型 ({cur_mtype})，请移除该步骤或更换兼容步骤。"
                )

            is_intermediate = idx < total - 1
            step_opt = step.options

            # 检查是否需要在运行本步前一刻弹出交互确认（基于 current_input 真实最新文件！）
            if step.require_confirm or step_opt is None:
                if confirm_cb is None:
                    raise RuntimeError(f"第 {idx + 1} 步（{step.title}）需要交互确认，但未提供交互回调")
                if status_cb:
                    status_cb(idx, "等待确认", "已基于上一步输出弹出交互窗口，等待确认...")
                if progress_cb:
                    progress_cb(idx, total, 0.0, f"⏸ 第 {idx + 1}/{total} 步等待人工确认: {step.title}")

                confirmed_opt = confirm_cb(idx, step, current_input)
                if confirmed_opt is None:
                    raise InterruptedError(f"用户在第 {idx + 1} 步（{step.title}）取消了任务链")
                step_opt = confirmed_opt
                step.options = confirmed_opt

            if cancel_event and cancel_event.is_set():
                raise InterruptedError("任务链已取消")

            # 根据中间步骤或最终步骤决定输出路径与无损传递策略
            cur_mtype = classify_media(current_input)
            run_opt, ext = _clone_options_for_step(step_opt, is_intermediate, cur_mtype, final_format)
            if is_intermediate:
                step_out = str(tmp_dir / f"step_{idx + 1}_{step.kind}.{ext}")
            else:
                step_out = build_unique_output_path(
                    input_path,
                    output_dir,
                    ext,
                    suffix="_任务链成品",
                    reserved_paths=reserved_outputs,
                )
                claimed_final_outputs.append(step_out)
                if reserved_outputs is not None:
                    reserved_outputs.add(normalize_path_key(step_out))

            if status_cb:
                status_cb(idx, "处理中", f"正在执行 {step.title}...")

            def _sub_prog(pct: float, msg: str, _i: int = idx) -> None:
                if progress_cb:
                    progress_cb(_i, total, pct, f"[步骤 {_i + 1}/{total}] {msg}")

            t0 = time.perf_counter()
            if isinstance(run_opt, EnhanceParams):
                if cur_mtype == "image":
                    eng = process_image_enhance(current_input, step_out, run_opt, hw_settings, _sub_prog, cancel_event)
                else:
                    eng = process_video_enhance(current_input, step_out, run_opt, hw_settings, _sub_prog, cancel_event)
            elif isinstance(run_opt, TrackCropParams):
                if cur_mtype == "image":
                    eng = crop_single_image_subject(current_input, step_out, run_opt, hw_settings, _sub_prog, cancel_event)
                else:
                    eng = process_video_track_crop(current_input, step_out, run_opt, hw_settings, _sub_prog, cancel_event)
            elif isinstance(run_opt, ImageProcessOptions):
                eng = process_image_file(current_input, step_out, run_opt, hw_settings, _sub_prog, cancel_event)
            elif isinstance(run_opt, VideoProcessOptions):
                eng = process_video_file(current_input, step_out, run_opt, hw_settings, _sub_prog, cancel_event)
            else:
                raise TypeError(f"未知步骤配置类型: {type(run_opt)}")

            elapsed = time.perf_counter() - t0
            if status_cb:
                status_cb(idx, "已完成", f"耗时 {elapsed:.2f}s · {eng}")

            # 下一步的输入即本步的真实产出！
            current_input = step_out

        return current_input
    finally:
        # 释放任务链成品路径预留并彻底清理临时中间产物
        for claimed in claimed_final_outputs:
            release_output_path(claimed)
        shutil.rmtree(tmp_dir, ignore_errors=True)
