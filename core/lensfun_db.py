"""Lensfun 官方实测光学镜头数据库纯 Python 解析、EXIF 匹配与精确曲线计算引擎。

无需编译任何 C/C++ lensfun 动态库，直接解析 engines/lensfun/*.xml 中 800+ 相机、1200+ 真实镜头的
实验室实测标定参数（支持 ptlens / poly3 / poly5 三种官方畸变模型，归一化基准严格对齐 Hugin 半短边）。
"""

from __future__ import annotations

import glob
import math
import os
import re
import threading
import xml.etree.ElementTree as ET
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np

from .media_info import ExifLensInfo


@dataclass
class LensfunDistortionPoint:
    """单个焦距节点上的实测畸变参数。"""

    focal_mm: float
    model: str  # 'ptlens' | 'poly3' | 'poly5'
    a: float = 0.0
    b: float = 0.0
    c: float = 0.0
    k1: float = 0.0
    k2: float = 0.0


@dataclass
class LensfunLensEntry:
    """数据库中的一支镜头条目。"""

    maker: str
    model: str
    mount: str
    crop_factor: float
    points: List[LensfunDistortionPoint] = field(default_factory=list)

    @property
    def display_name(self) -> str:
        m = self.maker.strip()
        n = self.model.strip()
        if m and m.lower() not in n.lower():
            return f"{m} {n}"
        return n or m

    @property
    def focal_range(self) -> Tuple[float, float]:
        if not self.points:
            return (0.0, 0.0)
        fs = [p.focal_mm for p in self.points]
        return (min(fs), max(fs))


@dataclass
class LensfunProfile:
    """指定焦距插值后的精确镜头矫正配置文件。"""

    display_name: str
    model: str  # 'ptlens' | 'poly3' | 'poly5'
    focal_mm: float
    crop_factor: float
    a: float = 0.0
    b: float = 0.0
    c: float = 0.0
    k1: float = 0.0
    k2: float = 0.0
    camera_crop_factor: float = 0.0
    camera_crop_known: bool = False

    @property
    def effective_camera_crop(self) -> float:
        if self.camera_crop_factor > 0.1:
            return float(self.camera_crop_factor)
        return float(max(0.5, self.crop_factor))

    @property
    def radius_scale(self) -> float:
        """图像半短边半径到镜头标定像场半短边半径的换算系数 (lens_crop / camera_crop)。

        例如全画幅标定镜头 (crop=1.0) 安装在 APS-C 机身 (crop=1.5) 上时，
        图像边缘仅对应全画幅标定半径的 1.0 / 1.5 = 0.6667。
        """
        lc = float(self.crop_factor) if self.crop_factor > 0.1 else 1.0
        cc = self.effective_camera_crop
        return float(max(0.15, min(4.0, lc / cc)))

    @property
    def equiv_35mm(self) -> float:
        return round(self.focal_mm * self.effective_camera_crop, 1)

    @property
    def estimated_focal_scale(self) -> float:
        """按 35mm 全画幅 36mm 宽估算归一化焦距倍率 f / max(W, H)。"""
        f35 = self.equiv_35mm
        if f35 <= 1.0:
            return 1.0
        return float(max(0.35, min(3.5, f35 / 36.0)))

    def eval_radius_ratio(self, r_half_short: np.ndarray) -> np.ndarray:
        """按 Lensfun 官方公式计算 r_src / r_dst（自动计入机身与标定裁切系数换算）。"""
        r = r_half_short * self.radius_scale
        if self.model == "ptlens":
            return self.a * (r ** 3) + self.b * (r ** 2) + self.c * r + (1.0 - self.a - self.b - self.c)
        if self.model == "poly3":
            return self.k1 * (r ** 2) + (1.0 - self.k1)
        if self.model == "poly5":
            r2 = r * r
            return 1.0 + self.k1 * r2 + self.k2 * (r2 * r2)
        return np.ones_like(r)


def _norm_tokens(text: str) -> List[str]:
    """规范化镜头与机身型号分词：统一 mm、f/光圈、型号数字拆分与常见品牌别名，提高 EXIF 模糊命中率。"""
    s = (text or "").lower()
    s = re.sub(r"\b1\s*:\s*(\d+(?:\.\d+)?)", r"f\1", s)
    s = re.sub(r"\bf\s*/\s*(\d+(?:\.\d+)?)", r"f\1", s)
    s = re.sub(r"(\d+(?:\.\d+)?)\s*mm\b", r"\1", s)
    s = re.sub(r"\b(ef|rf|fe|af|dx|fx|gm|is|usm|stm|vr|oss)(\d)", r"\1 \2", s)
    s = re.sub(r"\bhero(\d+)", r"hero \1", s)
    s = s.replace("nikkor", "nikon")
    raw = [t for t in re.split(r"[^a-z0-9.]+", s) if t]
    stop = {"mm", "lens", "black", "silver", "ii", "iii"}
    out = [t for t in raw if t not in stop]
    return out or raw


def _default_db_dir() -> Path:
    return Path(__file__).resolve().parent.parent / "engines" / "lensfun"


class LensfunDatabase:
    """轻量纯 Python Lensfun 实测镜头数据库（懒加载单例）。"""

    def __init__(self, db_dir: Optional[Path] = None) -> None:
        self.db_dir = db_dir or _default_db_dir()
        self.cameras: Dict[str, float] = {}  # lower model -> crop_factor
        self.lenses: List[LensfunLensEntry] = []
        self._loaded = False
        self._lock = threading.Lock()
        self.last_error: str = ""

    def ensure_loaded(self) -> None:
        if self._loaded:
            return
        with self._lock:
            if self._loaded:
                return
            if not self.db_dir.exists():
                self.last_error = f"Lensfun 数据库目录不存在: {self.db_dir}"
                return

            cams_local: Dict[str, float] = {}
            lenses_local: List[LensfunLensEntry] = []
            xml_files = sorted(glob.glob(str(self.db_dir / "*.xml")))
            for fp in xml_files:
                try:
                    root = ET.parse(fp).getroot()
                except Exception as exc:
                    self.last_error = f"解析 {Path(fp).name} 失败: {exc}"
                    continue

                for cam in root.findall("camera"):
                    maker = (cam.findtext("maker") or "").strip()
                    model = (cam.findtext("model") or "").strip()
                    try:
                        cf = float(cam.findtext("cropfactor") or "1.0")
                    except ValueError:
                        cf = 1.0
                    if model:
                        cams_local[model.lower()] = cf
                        if maker:
                            cams_local[f"{maker} {model}".lower()] = cf

                for lens_el in root.findall("lens"):
                    cal = lens_el.find("calibration")
                    if cal is None:
                        continue
                    pts: List[LensfunDistortionPoint] = []
                    for dist in cal.findall("distortion"):
                        m = (dist.attrib.get("model") or "").strip().lower()
                        if m not in ("ptlens", "poly3", "poly5"):
                            continue
                        try:
                            fl = float(dist.attrib.get("focal", "0"))
                            a = float(dist.attrib.get("a", "0"))
                            b = float(dist.attrib.get("b", "0"))
                            c = float(dist.attrib.get("c", "0"))
                            k1 = float(dist.attrib.get("k1", "0"))
                            k2 = float(dist.attrib.get("k2", "0"))
                        except ValueError:
                            continue
                        if fl <= 0:
                            continue
                        pts.append(LensfunDistortionPoint(fl, m, a, b, c, k1, k2))

                    if not pts:
                        continue
                    pts.sort(key=lambda p: p.focal_mm)
                    maker = (lens_el.findtext("maker") or "").strip()
                    model = (lens_el.findtext("model") or "").strip()
                    mount = (lens_el.findtext("mount") or "").strip()
                    try:
                        cf = float(lens_el.findtext("cropfactor") or "1.0")
                    except ValueError:
                        cf = 1.0
                    lenses_local.append(LensfunLensEntry(maker, model, mount, cf, pts))

            # 全部解析完毕后再一次性原子发布，彻底杜绝并发冷启动读到空表或半张表
            self.cameras = cams_local
            self.lenses = lenses_local
            self._loaded = True

    def count(self) -> Tuple[int, int]:
        self.ensure_loaded()
        return len(self.cameras), len(self.lenses)

    def interpolate_profile(self, entry: LensfunLensEntry, focal_mm: Optional[float] = None) -> LensfunProfile:
        """在镜头的实测焦距标定点上做精确线性插值。"""
        pts = entry.points
        if not pts:
            return LensfunProfile(entry.display_name, "poly3", focal_mm or 24.0, entry.crop_factor)
        if focal_mm is None or focal_mm <= 0:
            p = pts[0]
            return LensfunProfile(
                entry.display_name, p.model, p.focal_mm, entry.crop_factor,
                p.a, p.b, p.c, p.k1, p.k2,
            )

        if focal_mm <= pts[0].focal_mm:
            p = pts[0]
            return LensfunProfile(
                entry.display_name, p.model, focal_mm, entry.crop_factor,
                p.a, p.b, p.c, p.k1, p.k2,
            )
        if focal_mm >= pts[-1].focal_mm:
            p = pts[-1]
            return LensfunProfile(
                entry.display_name, p.model, focal_mm, entry.crop_factor,
                p.a, p.b, p.c, p.k1, p.k2,
            )

        for i in range(len(pts) - 1):
            p0, p1 = pts[i], pts[i + 1]
            if p0.focal_mm <= focal_mm <= p1.focal_mm:
                if p0.model != p1.model or abs(p1.focal_mm - p0.focal_mm) < 1e-6:
                    p = p0 if abs(focal_mm - p0.focal_mm) <= abs(p1.focal_mm - focal_mm) else p1
                    return LensfunProfile(
                        entry.display_name, p.model, focal_mm, entry.crop_factor,
                        p.a, p.b, p.c, p.k1, p.k2,
                    )
                t = (focal_mm - p0.focal_mm) / (p1.focal_mm - p0.focal_mm)
                return LensfunProfile(
                    display_name=entry.display_name,
                    model=p0.model,
                    focal_mm=focal_mm,
                    crop_factor=entry.crop_factor,
                    a=p0.a + t * (p1.a - p0.a),
                    b=p0.b + t * (p1.b - p0.b),
                    c=p0.c + t * (p1.c - p0.c),
                    k1=p0.k1 + t * (p1.k1 - p0.k1),
                    k2=p0.k2 + t * (p1.k2 - p0.k2),
                )
        p = pts[0]
        return LensfunProfile(
            entry.display_name, p.model, focal_mm, entry.crop_factor,
            p.a, p.b, p.c, p.k1, p.k2,
        )

    def search(self, query: str, limit: int = 30) -> List[LensfunLensEntry]:
        """按品牌/型号/焦距关键词检索实测镜头。"""
        self.ensure_loaded()
        q = query.strip().lower()
        if not q:
            # 默认优先展示常见运动相机与广角镜头
            hot = [e for e in self.lenses if any(k in e.display_name.lower() for k in ("gopro", "dji", "insta360", "hero", "osmo", "16-35", "14-24", "10-20"))]
            return (hot + self.lenses)[:limit]

        q_tokens = _norm_tokens(q)
        scored: List[Tuple[float, LensfunLensEntry]] = []
        for entry in self.lenses:
            hay = f"{entry.maker} {entry.model} {entry.mount}".lower()
            if all(tok in hay for tok in q_tokens):
                score = 10.0 + (2.0 if q in hay else 0.0) - len(hay) * 0.01
                scored.append((score, entry))
            else:
                hits = sum(1 for tok in q_tokens if tok in hay)
                if hits > 0 and hits >= len(q_tokens) * 0.6:
                    scored.append((float(hits) / len(q_tokens) * 5.0, entry))
        scored.sort(key=lambda x: x[0], reverse=True)
        return [e for _, e in scored[:limit]]

    def lookup_camera_crop_factor(self, exif: Optional[ExifLensInfo]) -> Optional[float]:
        """根据 EXIF 机身型号查询 Lensfun 相机裁切系数，未收录时再用 35mm 等效焦距反推。"""
        if exif is None:
            return None
        self.ensure_loaded()

        maker = (exif.camera_make or "").strip().lower()
        model = (exif.camera_model or "").strip().lower()
        if model:
            for key in (f"{maker} {model}".strip(), model):
                if key in self.cameras:
                    return float(self.cameras[key])

            model_tokens = set(_norm_tokens(model))
            full_tokens = set(_norm_tokens(f"{maker} {model}"))
            if model_tokens:
                best_cf: Optional[float] = None
                best_sc = 0.0
                for cam_key, cf in self.cameras.items():
                    ct = set(_norm_tokens(cam_key))
                    if not ct or not model_tokens.issubset(ct):
                        continue
                    sc = len(full_tokens & ct) / float(max(1, len(ct)))
                    if sc > best_sc:
                        best_sc = sc
                        best_cf = float(cf)
                if best_cf is not None and best_sc >= 0.55:
                    return best_cf

        # 若相机库未收录但 EXIF 同时给出物理焦距与 35mm 等效焦距，直接反推真实机身裁切系数
        if (
            exif.focal_length_mm is not None
            and exif.focal_length_35mm is not None
            and exif.focal_length_mm > 0.5
            and exif.focal_length_35mm > 1.0
        ):
            ratio = float(exif.focal_length_35mm) / float(exif.focal_length_mm)
            if 0.5 <= ratio <= 12.0:
                return round(ratio, 3)
        return None

    def match_exif(self, exif: Optional[ExifLensInfo]) -> Optional[LensfunProfile]:
        """根据图片 EXIF 信息自动匹配实验室实测镜头配置。"""
        if exif is None:
            return None
        self.ensure_loaded()
        if not self.lenses:
            return None

        query_parts = [exif.lens_model, exif.camera_model, exif.camera_make]
        raw_text = " ".join(p for p in query_parts if p).strip()
        if not raw_text:
            return None

        lens_tokens = set(_norm_tokens(exif.lens_model))
        cam_tokens = set(_norm_tokens(f"{exif.camera_make} {exif.camera_model}"))
        focal = exif.focal_length_mm

        best_score = 0.0
        best_entry: Optional[LensfunLensEntry] = None

        for entry in self.lenses:
            e_tokens = set(_norm_tokens(f"{entry.maker} {entry.model}"))
            if not e_tokens:
                continue

            score = 0.0
            if lens_tokens:
                overlap = len(lens_tokens & e_tokens)
                if overlap >= 2:
                    score += (overlap / max(1, len(lens_tokens))) * 0.70 + (overlap / max(1, len(e_tokens))) * 0.30
            if cam_tokens and not lens_tokens:
                # 固定镜头设备（如运动相机/卡片机/手机）按机身型号匹配
                overlap_c = len(cam_tokens & e_tokens)
                if overlap_c >= 2:
                    score += (overlap_c / max(1, len(e_tokens))) * 0.85

            if score < 0.52:
                continue

            # 若 EXIF 有物理焦距，要求落在该镜头焦段覆盖范围内（允许 ±15% 误差）
            if focal is not None and focal > 0:
                fmin, fmax = entry.focal_range
                if fmin * 0.85 <= focal <= fmax * 1.15:
                    score += 0.20
                else:
                    score -= 0.35

            if score > best_score:
                best_score = score
                best_entry = entry

        if best_entry is None or best_score < 0.62:
            return None
        prof = self.interpolate_profile(best_entry, focal)
        cam_cf = self.lookup_camera_crop_factor(exif)
        if cam_cf is not None and cam_cf > 0.1:
            prof.camera_crop_factor = cam_cf
            prof.camera_crop_known = True
        elif not exif.lens_model and exif.camera_model:
            # 固定镜头设备按机身型号命中镜头条目时，机身裁切系数即条目自身 crop_factor
            prof.camera_crop_factor = prof.crop_factor
            prof.camera_crop_known = True
        return prof


_GLOBAL_DB: Optional[LensfunDatabase] = None
_GLOBAL_DB_LOCK = threading.Lock()


def get_lensfun_db() -> LensfunDatabase:
    global _GLOBAL_DB
    if _GLOBAL_DB is None:
        with _GLOBAL_DB_LOCK:
            if _GLOBAL_DB is None:
                _GLOBAL_DB = LensfunDatabase()
    return _GLOBAL_DB
