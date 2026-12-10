"""GeoCalib (ECCV 2024, ETH Zürich) 单图/视频 AI 视觉相机标定引擎（ONNX Runtime 零 PyTorch 依赖）。

工作原理：
1. 神经网络（60MB ONNX）看懂画面语义内容，预测稠密每像素：
   - up_field(x, y): 世界真实重力向上方向在画面上的投影向量
   - up_confidence(x, y): 语义结构置信度（自动屏蔽弯曲电线、人物衣服、树叶等干扰区）
   - latitude_field(x, y): 每像素视线相对水平面的仰角/俯角（弧度）
   - latitude_confidence(x, y): 视角置信度
2. 联合 Levenberg-Marquardt 几何求解器：
   同时反解 真实焦距 f (等效35mm / HFOV) + 精确 3D 俯仰角 Pitch + 水平角 Roll + 径向畸变 k1，
   彻底消除传统算法“硬猜焦距 f=1.0*W”和“把电线当弯墙角”的顽疾。
3. 视频模式支持多帧抽样联合投票，单条视频仅需 <1 秒分析即可稳定锁定全局镜头内参。
"""

from __future__ import annotations

import math
import threading
from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional, Tuple

import cv2
import numpy as np

try:
    import onnxruntime as ort
except Exception:
    ort = None


@dataclass
class GeoCalibResult:
    """GeoCalib AI 单图/多帧标定结果。"""

    available: bool = False
    focal_px_norm: float = 1.0       # f / max(W, H)，即 UndistortParams.focal_scale
    equiv_35mm: float = 36.0         # 推算的 35mm 等效焦距（mm）
    hfov_deg: float = 53.0           # 水平视场角（度）
    vfov_deg: float = 37.0           # 垂直视场角（度）
    # 扶正角度（直接可填入 UndistortParams.pitch_deg / roll_deg 以将画面扶正回平视！）
    rectify_pitch_deg: float = 0.0   # 相机低头俯拍 -> 需负向/正向扶正（已按 build_undistort_maps 符号对齐）
    rectify_roll_deg: float = 0.0    # 地平线水平扶正角（度）
    # 原始相机姿态（相机相对水平面的真实姿态，供报告展示）
    camera_pitch_deg: float = 0.0    # >0 抬头仰拍，<0 低头俯拍
    camera_roll_deg: float = 0.0
    k1_est: float = 0.0              # AI 场初步拟合的径向畸变 k1
    confidence: float = 0.0          # 综合置信度 [0, 1]
    up_conf_map: Optional[np.ndarray] = None  # 归一化到 [0,1] 的竖直建筑结构置信图
    lat_conf_map: Optional[np.ndarray] = None  # 归一化到 [0,1] 的水平/地平线建筑结构置信图
    up_field_map: Optional[np.ndarray] = None  # (2, H, W) 单位化像素级世界重力竖直方向场
    summary: str = ""


from .integrity import verify_geocalib_integrity

_GEOCALIB_SESSION = None
_SESSION_LOCK = threading.Lock()
_LAST_LOAD_ERROR: str = ""


def get_geocalib_last_error() -> str:
    return _LAST_LOAD_ERROR


def geocalib_model_path() -> Path:
    return Path(__file__).resolve().parent.parent / "engines" / "geocalib" / "geocalib_fields.onnx"


def is_geocalib_available() -> bool:
    if ort is None:
        return False
    p = geocalib_model_path()
    return p.is_file() and verify_geocalib_integrity(p, raise_on_error=False)


def _get_session():
    global _GEOCALIB_SESSION, _LAST_LOAD_ERROR
    if _GEOCALIB_SESSION is not None:
        return _GEOCALIB_SESSION
    with _SESSION_LOCK:
        if _GEOCALIB_SESSION is not None:
            return _GEOCALIB_SESSION
        if ort is None:
            _LAST_LOAD_ERROR = "未安装 onnxruntime"
            return None
        p = geocalib_model_path()
        if not p.is_file():
            _LAST_LOAD_ERROR = f"缺少 GeoCalib 模型文件: {p}"
            return None
        try:
            verify_geocalib_integrity(p, raise_on_error=True)
            opts = ort.SessionOptions()
            opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
            opts.intra_op_num_threads = max(2, min(8, (cv2.getNumberOfCPUs() or 4) // 2))
            _GEOCALIB_SESSION = ort.InferenceSession(
                str(p),
                sess_options=opts,
                providers=["CPUExecutionProvider"],
            )
            _LAST_LOAD_ERROR = ""
            return _GEOCALIB_SESSION
        except Exception as exc:
            _LAST_LOAD_ERROR = str(exc)
            raise


def _gravity_up_from_pitch_roll(pitch_rad: float, roll_rad: float) -> np.ndarray:
    """相机坐标系 (X右, Y下, Z前) 下的世界向上单位向量 g_up。

    约定：
    - 平视 (pitch=0, roll=0): g_up = [0, -1, 0]
    - 抬头仰拍 (pitch > 0): 中心光线 [0,0,1] 与 g_up 点积 > 0 -> gz = +sin(pitch)
    - 相机顺时针倾倒 (roll > 0): 画面里世界向上指左上方 -> gx = -sin(roll)*cos(pitch), gy = -cos(roll)*cos(pitch)
    """
    cp, sp = math.cos(pitch_rad), math.sin(pitch_rad)
    cr, sr = math.cos(roll_rad), math.sin(roll_rad)
    return np.array([-sr * cp, -cr * cp, sp], dtype=np.float64)


def _undistort_newton(xd: np.ndarray, yd: np.ndarray, k1: float) -> Tuple[np.ndarray, np.ndarray]:
    if abs(k1) < 1e-6:
        return xd, yd
    rd = np.sqrt(xd * xd + yd * yd)
    ru = rd.copy()
    for _ in range(5):
        r2 = ru * ru
        f_v = ru * (1.0 + k1 * r2) - rd
        df_v = 1.0 + 3.0 * k1 * r2
        df_v = np.where(np.abs(df_v) < 0.15, np.sign(df_v + 1e-9) * 0.15, df_v)
        ru = np.clip(ru - np.clip(f_v / df_v, -0.3, 0.3), 0.0, 4.0)
    ratio = np.where(rd > 1e-9, ru / np.maximum(rd, 1e-9), 1.0)
    return xd * ratio, yd * ratio


def _predict_fields_from_params(
    px: np.ndarray,
    py: np.ndarray,
    cx: float,
    cy: float,
    f_px: float,
    pitch_rad: float,
    roll_rad: float,
    k1: float,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """正向计算在给定 (f, pitch, roll, k1) 下各采样点的理论 (up_x, up_y, lat_rad)。"""
    xd = (px - cx) / f_px
    yd = (py - cy) / f_px
    xu, yu = _undistort_newton(xd, yd, k1)

    g = _gravity_up_from_pitch_roll(pitch_rad, roll_rad)
    gx, gy, gz = g[0], g[1], g[2]

    # 1. 视角纬度 latitude = arcsin(ray · g_up)
    inv_norm = 1.0 / np.sqrt(xu * xu + yu * yu + 1.0)
    dot_rg = np.clip((xu * gx + yu * gy + gz) * inv_norm, -0.9999, 0.9999)
    lat_pred = np.arcsin(dot_rg)

    # 2. 针孔重力切向量 v_u = [gx - xu*gz, gy - yu*gz]
    vx = gx - xu * gz
    vy = gy - yu * gz

    # 3. 经径向畸变 Jacobian J_D 推送到畸变图像平面
    if abs(k1) >= 1e-6:
        r2 = xu * xu + yu * yu
        D = 1.0 + k1 * r2
        two_k1 = 2.0 * k1
        vdx = (D + two_k1 * xu * xu) * vx + (two_k1 * xu * yu) * vy
        vdy = (two_k1 * xu * yu) * vx + (D + two_k1 * yu * yu) * vy
    else:
        vdx, vdy = vx, vy

    vnorm = np.sqrt(vdx * vdx + vdy * vdy) + 1e-8
    return vdx / vnorm, vdy / vnorm, lat_pred


def _solve_geocalib_lm(
    up_field: np.ndarray,
    up_conf: np.ndarray,
    lat_field: np.ndarray,
    lat_conf: np.ndarray,
    cx_norm: float = 0.5,
    cy_norm: float = 0.5,
    estimate_k1: bool = True,
) -> Tuple[float, float, float, float, float]:
    """纯 NumPy Levenberg-Marquardt + Huber 鲁棒核联合求解 (f_norm, pitch_rad, roll_rad, k1, fit_score)。"""
    H, W = lat_field.shape
    max_side = float(max(W, H))
    cx = W * cx_norm
    cy = H * cy_norm

    # 下采样网格至约 40x30（~1200 点，兼顾亚毫秒速度与全局精度）
    step = max(2, int(round(min(H, W) / 36.0)))
    ys, xs = np.mgrid[step // 2 : H : step, step // 2 : W : step]
    px = xs.reshape(-1).astype(np.float64)
    py = ys.reshape(-1).astype(np.float64)

    ux_obs = up_field[0, ys, xs].reshape(-1).astype(np.float64)
    uy_obs = up_field[1, ys, xs].reshape(-1).astype(np.float64)
    # 单位化观测量
    unorm = np.sqrt(ux_obs * ux_obs + uy_obs * uy_obs) + 1e-8
    ux_obs /= unorm
    uy_obs /= unorm

    lat_obs = lat_field[ys, xs].reshape(-1).astype(np.float64)
    uc = np.maximum(0.0, up_conf[ys, xs].reshape(-1).astype(np.float64))
    lc = np.maximum(0.0, lat_conf[ys, xs].reshape(-1).astype(np.float64))

    # 权重平衡：将 up_conf 与 lat_conf 各自按均值归一化，防止某一分支量级压过另一分支
    uc_mean = float(np.mean(uc))
    lc_mean = float(np.mean(lc))
    w_up = np.sqrt(uc / max(uc_mean, 1e-6) + 0.08)
    w_lat = np.sqrt(lc / max(lc_mean, 1e-6) + 0.08) * 1.15

    # 1. 解析粗初始化：
    #    - 画面中心 latitude ≈ camera pitch
    #    - 加权平均 up_field 方向 ≈ camera roll
    #    - 顶部与底部 latitude 之差 ≈ 垂直视场角 VFOV -> 初估 f
    center_mask = (np.abs(px - cx) < W * 0.22) & (np.abs(py - cy) < H * 0.22)
    if np.any(center_mask):
        pitch_init = float(np.average(lat_obs[center_mask], weights=lc[center_mask] + 1e-4))
    else:
        pitch_init = float(np.median(lat_obs))
    pitch_init = float(np.clip(pitch_init, -0.75, 0.75))

    w_u_sum = uc + 1e-4
    mux = float(np.average(ux_obs, weights=w_u_sum))
    muy = float(np.average(uy_obs, weights=w_u_sum))
    roll_init = float(np.clip(math.atan2(-mux, -muy), -0.70, 0.70))

    # 利用纵轴纬度梯度粗估焦距 f：d(lat)/dy ≈ -1/f
    top_m = py < H * 0.28
    bot_m = py > H * 0.72
    if np.any(top_m) and np.any(bot_m):
        lat_top = float(np.median(lat_obs[top_m]))
        lat_bot = float(np.median(lat_obs[bot_m]))
        dlat = max(0.15, min(1.8, lat_top - lat_bot))
        dy_px = float(np.median(py[bot_m]) - np.median(py[top_m]))
        f_init = float(np.clip(dy_px / (2.0 * math.tan(dlat * 0.5)), max_side * 0.32, max_side * 2.8))
    else:
        f_init = max_side * 0.85

    # 2. 参数向量 theta = [log_f_norm, pitch_rad, roll_rad, k1]
    theta = np.array([math.log(f_init / max_side), pitch_init, roll_init, 0.0], dtype=np.float64)
    n_params = 4 if estimate_k1 else 3

    def _residuals(th: np.ndarray) -> np.ndarray:
        f_n = float(np.clip(math.exp(th[0]), 0.28, 3.8))
        p_r = float(np.clip(th[1], -0.95, 0.95))
        r_r = float(np.clip(th[2], -0.85, 0.85))
        k1_v = float(np.clip(th[3], -0.58, 0.30)) if n_params == 4 else 0.0

        ux_p, uy_p, lat_p = _predict_fields_from_params(px, py, cx, cy, f_n * max_side, p_r, r_r, k1_v)
        r_ux = (ux_p - ux_obs) * w_up
        r_uy = (uy_p - uy_obs) * w_up
        r_lt = (lat_p - lat_obs) * w_lat

        # 温和正则项防止低置信图上 k1 过拟合飘飞
        reg = np.array([k1_v * 1.6], dtype=np.float64) if n_params == 4 else np.empty(0, dtype=np.float64)
        res = np.concatenate([r_ux, r_uy, r_lt, reg])
        # Huber 鲁棒加权（阈值 delta=0.18 rad/vec）抑制异常区域
        delta = 0.18
        abs_r = np.abs(res)
        huber_scale = np.where(abs_r <= delta, 1.0, np.sqrt(delta / np.maximum(abs_r, 1e-8)))
        return res * huber_scale

    # 先固定 k1=0 做 8 轮 LM 快速收敛 (f, pitch, roll)，再放开 k1 做 10 轮联合精修
    lam = 1e-2
    for stage_params, n_iters in ((3, 8), (n_params, 10)):
        cur_r = _residuals(theta)
        cur_cost = float(np.dot(cur_r, cur_r))
        eps = np.array([1e-3, 1e-3, 1e-3, 2e-3], dtype=np.float64)

        for _ in range(n_iters):
            J = np.zeros((len(cur_r), stage_params), dtype=np.float64)
            for j in range(stage_params):
                th_p = theta.copy()
                th_p[j] += eps[j]
                J[:, j] = (_residuals(th_p) - cur_r) / eps[j]

            A = J.T @ J
            g = J.T @ cur_r
            diag = np.maximum(np.diag(A), 1e-6)
            try:
                step_vec = -np.linalg.solve(A + lam * np.diag(diag), g)
            except np.linalg.LinAlgError:
                break

            cand = theta.copy()
            cand[:stage_params] += np.clip(step_vec, -0.25, 0.25)
            cand[0] = float(np.clip(cand[0], math.log(0.28), math.log(3.8)))
            cand[1] = float(np.clip(cand[1], -0.90, 0.90))
            cand[2] = float(np.clip(cand[2], -0.80, 0.80))
            cand[3] = float(np.clip(cand[3], -0.58, 0.30))

            cand_r = _residuals(cand)
            cand_cost = float(np.dot(cand_r, cand_r))
            if cand_cost < cur_cost:
                rel_imp = (cur_cost - cand_cost) / max(cur_cost, 1e-9)
                theta, cur_r, cur_cost = cand, cand_r, cand_cost
                lam = max(1e-5, lam * 0.4)
                if rel_imp < 1e-5:
                    break
            else:
                lam = min(1e3, lam * 4.0)

    f_norm = float(math.exp(theta[0]))
    pitch_rad = float(theta[1])
    roll_rad = float(theta[2])
    k1_est = float(theta[3]) if n_params == 4 else 0.0

    # 计算角度拟合误差，转化为 [0, 1] 置信度
    ux_p, uy_p, lat_p = _predict_fields_from_params(px, py, cx, cy, f_norm * max_side, pitch_rad, roll_rad, k1_est)
    cos_u = np.clip(ux_p * ux_obs + uy_p * uy_obs, -1.0, 1.0)
    up_err_deg = float(np.average(np.degrees(np.arccos(cos_u)), weights=uc + 1e-4))
    lat_err_deg = float(np.average(np.degrees(np.abs(lat_p - lat_obs)), weights=lc + 1e-4))
    fit_score = float(np.clip(1.0 - (up_err_deg / 18.0) * 0.55 - (lat_err_deg / 12.0) * 0.45, 0.25, 0.98))
    return f_norm, pitch_rad, roll_rad, k1_est, fit_score


def estimate_camera_geocalib(
    img_bgr: np.ndarray,
    cx_norm: float = 0.5,
    cy_norm: float = 0.5,
    estimate_k1: bool = False,
) -> GeoCalibResult:
    """使用 GeoCalib ONNX 神经网络无耦合估计真实焦距、3D 俯仰/水平角与语义结构置信图。

    注：默认 estimate_k1=False 以消除 focal-k1 耦合误判，绝不对手机已预拉直照片捏造假畸变。
    """
    sess = _get_session()
    if sess is None or img_bgr is None or img_bgr.size == 0:
        return GeoCalibResult(available=False)

    h, w = img_bgr.shape[:2]
    # 严格等比缩放（短边优先 320px，同时保证长边 <= 640px），杜绝超宽/超高画面宽高比压扁失真！
    scale = min(320.0 / float(max(1, min(h, w))), 640.0 / float(max(1, max(h, w))))
    sw = max(32, min(640, int(round(w * scale))))
    sh = max(32, min(640, int(round(h * scale))))
    # 将等比缩放图对称反射填充至 32 的倍数（且 >= 64），推理后再精确裁回 (sh, sw) 有效区域
    nw = max(64, min(640, int(math.ceil(sw / 32.0)) * 32))
    nh = max(64, min(640, int(math.ceil(sh / 32.0)) * 32))
    pad_l = (nw - sw) // 2
    pad_r = nw - sw - pad_l
    pad_t = (nh - sh) // 2
    pad_b = nh - sh - pad_t

    small = cv2.resize(img_bgr, (sw, sh), interpolation=cv2.INTER_AREA)
    if pad_l or pad_r or pad_t or pad_b:
        small_padded = cv2.copyMakeBorder(small, pad_t, pad_b, pad_l, pad_r, borderType=cv2.BORDER_REFLECT_101)
    else:
        small_padded = small

    rgb = cv2.cvtColor(small_padded, cv2.COLOR_BGR2RGB)
    inp = (rgb.astype(np.float32) / 255.0).transpose(2, 0, 1)[None, ...]

    up_f, up_c, lat_f, lat_c = sess.run(None, {"image": inp})
    up_field = up_f[0, :, pad_t : pad_t + sh, pad_l : pad_l + sw]        # (2, sh, sw)
    up_conf = up_c[0, pad_t : pad_t + sh, pad_l : pad_l + sw]            # (sh, sw)
    lat_field = lat_f[0, 0, pad_t : pad_t + sh, pad_l : pad_l + sw]      # (sh, sw)
    lat_conf = lat_c[0, pad_t : pad_t + sh, pad_l : pad_l + sw]          # (sh, sw)

    f_norm, pitch_rad, roll_rad, k1_est, fit_score = _solve_geocalib_lm(
        up_field, up_conf, lat_field, lat_conf,
        cx_norm=cx_norm, cy_norm=cy_norm, estimate_k1=estimate_k1,
    )

    cam_pitch_deg = math.degrees(pitch_rad)
    cam_roll_deg = math.degrees(roll_rad)

    # 坐标符号严格对齐 core/undistort.py 的 _rotation_matrix_3d(pitch_deg, yaw_deg, roll_deg):
    # - 实测回环验证：build_undistort_maps 对射线施加 R = Rz(roll) @ Rx(pitch) @ Ry(yaw)，
    #   在 Y 向下的图像坐标系中，Rx(+a) 将中心上推（加重俯拍）、Rz(+a) 顺时针旋转画面；
    # - 因此当相机低头俯拍 (cam_pitch < 0) 需传入负向 pitch_deg 抬平，
    #   当世界向上偏左 (cam_roll > 0) 需传入正向 roll_deg 顺时针转正，二者均与相机姿态同号。
    rect_pitch = float(np.clip(cam_pitch_deg, -24.0, 24.0))
    rect_roll = float(np.clip(cam_roll_deg, -15.0, 15.0))
    if abs(rect_pitch) < 1.0:
        rect_pitch = 0.0
    if abs(rect_roll) < 0.5:
        rect_roll = 0.0

    # 按原始宽高比换算水平/垂直视场角和 35mm 等效焦距
    f_orig = f_norm * float(max(w, h))
    hfov = math.degrees(2.0 * math.atan(w / (2.0 * f_orig)))
    vfov = math.degrees(2.0 * math.atan(h / (2.0 * f_orig)))
    # 35mm 等效焦距（全画幅对角线 43.27mm，按长边 36mm 换算最直观）
    equiv_35mm = round(36.0 * f_norm, 1)

    # 将 up_conf 与 lat_conf 分别归一化为 [0, 1] 结构掩码，并归一化重力方向场，供语义直线检测精准屏蔽杂物
    p95_u = float(np.percentile(up_conf, 95))
    norm_up_conf = np.clip(up_conf / max(p95_u, 1e-4), 0.0, 1.0).astype(np.float32)
    p95_l = float(np.percentile(lat_conf, 95))
    norm_lat_conf = np.clip(lat_conf / max(p95_l, 1e-4), 0.0, 1.0).astype(np.float32)
    up_mag = np.sqrt(up_field[0] ** 2 + up_field[1] ** 2) + 1e-6
    norm_up_field = (up_field / up_mag[None, :, :]).astype(np.float32)

    lens_desc = (
        "超广角" if equiv_35mm <= 20.0
        else ("广角" if equiv_35mm <= 28.0 else ("标准" if equiv_35mm <= 55.0 else "中长焦"))
    )
    summary = (
        f"GeoCalib AI 实测：等效 {equiv_35mm:.0f}mm（{lens_desc}，水平视角 {hfov:.0f}°），"
        f"俯仰 {cam_pitch_deg:+.1f}°、水平 {cam_roll_deg:+.1f}°"
    )

    return GeoCalibResult(
        available=True,
        focal_px_norm=round(f_norm, 4),
        equiv_35mm=equiv_35mm,
        hfov_deg=round(hfov, 1),
        vfov_deg=round(vfov, 1),
        rectify_pitch_deg=round(rect_pitch, 1),
        rectify_roll_deg=round(rect_roll, 1),
        camera_pitch_deg=round(cam_pitch_deg, 1),
        camera_roll_deg=round(cam_roll_deg, 1),
        k1_est=round(k1_est, 4),
        confidence=round(fit_score, 3),
        up_conf_map=norm_up_conf,
        lat_conf_map=norm_lat_conf,
        up_field_map=norm_up_field,
        summary=summary,
    )


def estimate_video_geocalib(
    video_path: str,
    sample_ratios: Tuple[float, ...] = (0.18, 0.50, 0.82),
) -> GeoCalibResult:
    """对视频多帧抽样跑 GeoCalib 并取稳健中位数，避免单帧运动模糊或遮挡导致误判。"""
    if not is_geocalib_available():
        return GeoCalibResult(available=False)

    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        return GeoCalibResult(available=False)
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    results: List[GeoCalibResult] = []
    try:
        for r in sample_ratios:
            if total > 3:
                cap.set(cv2.CAP_PROP_POS_FRAMES, int(max(0, min(total - 1, round(total * r)))))
            ok, frame = cap.read()
            if ok and frame is not None and frame.size > 0:
                res = estimate_camera_geocalib(frame)
                if res.available:
                    results.append(res)
    finally:
        cap.release()

    if not results:
        return GeoCalibResult(available=False)
    if len(results) == 1:
        return results[0]

    # 按置信度挑主掩码，标量参数取中位数极其稳健
    best_r = max(results, key=lambda x: x.confidence)
    f_med = float(np.median([x.focal_px_norm for x in results]))
    rp_med = float(np.median([x.rectify_pitch_deg for x in results]))
    rr_med = float(np.median([x.rectify_roll_deg for x in results]))
    cp_med = float(np.median([x.camera_pitch_deg for x in results]))
    cr_med = float(np.median([x.camera_roll_deg for x in results]))
    k1_med = float(np.median([x.k1_est for x in results]))
    conf_med = float(np.median([x.confidence for x in results]))
    hfov_med = float(np.median([x.hfov_deg for x in results]))
    vfov_med = float(np.median([x.vfov_deg for x in results]))
    eq35 = round(36.0 * f_med, 1)
    lens_desc = "超广角" if eq35 <= 20.0 else ("广角" if eq35 <= 28.0 else ("标准" if eq35 <= 55.0 else "中长焦"))
    return GeoCalibResult(
        available=True,
        focal_px_norm=round(f_med, 4),
        equiv_35mm=eq35,
        hfov_deg=round(hfov_med, 1),
        vfov_deg=round(vfov_med, 1),
        rectify_pitch_deg=round(rp_med, 1) if abs(rp_med) >= 1.0 else 0.0,
        rectify_roll_deg=round(rr_med, 1) if abs(rr_med) >= 0.5 else 0.0,
        camera_pitch_deg=round(cp_med, 1),
        camera_roll_deg=round(cr_med, 1),
        k1_est=round(k1_med, 4),
        confidence=round(conf_med, 3),
        up_conf_map=best_r.up_conf_map,
        lat_conf_map=best_r.lat_conf_map,
        up_field_map=best_r.up_field_map,
        summary=(
            f"GeoCalib 视频 {len(results)} 帧联合标定：等效 {eq35:.0f}mm（{lens_desc}，水平视角 {hfov_med:.0f}°），"
            f"俯仰 {cp_med:+.1f}°、水平 {cr_med:+.1f}°"
        ),
    )
