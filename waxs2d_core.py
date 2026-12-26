"""2D-WAXS 伪彩图处理与晶面取向度（Polanyi / Herman）计算核心模块。

设计目标：
  - 前处理（标定、掩膜、积分）仍由 Foxtrot 完成；本模块聚焦：
      1. 发表级 2D-WAXS 伪彩图绘制（兼容 .ctxti 文本矩阵与 .edf 原始文件）。
      2. 晶面取向参数自动计算（严格对标用户 Excel + Word 公式模板的 Polanyi/Herman 方程）。
"""
from __future__ import annotations

import math
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
from scipy.integrate import simpson
from scipy.ndimage import median_filter

# --------------------------------------------------------------------- 默认几何（与用户 EDF 头一致）
DEFAULT_CENTER_X = 684.434
DEFAULT_CENTER_Z = 964.273
DEFAULT_PIXEL_UM = 172.0
DEFAULT_SDD_MM = 182.0
DEFAULT_WAVELENGTH_A = 1.54189

_EDF_DTYPE_MAP: dict[str, tuple[str, str]] = {
    "FloatValue": ("f4", "f4"),
    "Float": ("f4", "f4"),
    "DoubleValue": ("f8", "f8"),
    "Double": ("f8", "f8"),
    "UnsignedShort": ("u2", "u2"),
    "ShortValue": ("i2", "i2"),
    "UnsignedInteger": ("u4", "u4"),
    "IntegerValue": ("i4", "i4"),
    "SignedInteger": ("i4", "i4"),
    "UnsignedLong": ("u4", "u4"),
    "SignedLong": ("i4", "i4"),
    "Unsigned64": ("u8", "u8"),
    "Signed64": ("i8", "i8"),
    "UnsignedByte": ("u1", "u1"),
    "SignedByte": ("i1", "i1"),
}


# --------------------------------------------------------------------- 数据结构
@dataclass
class Image2DRecord:
    name: str
    path: str
    data: np.ndarray  # shape (H, W), float32/float64
    center_x: float = DEFAULT_CENTER_X
    center_z: float = DEFAULT_CENTER_Z
    pixel_um: float = DEFAULT_PIXEL_UM
    sdd_mm: float = DEFAULT_SDD_MM
    wavelength_A: float = DEFAULT_WAVELENGTH_A
    exposure_s: float = 0.0
    meta: dict[str, Any] = field(default_factory=dict)

    @property
    def shape(self) -> tuple[int, int]:
        return int(self.data.shape[0]), int(self.data.shape[1])


@dataclass
class Annotation2D:
    text: str = "110/200_β"
    tx: float = 0.74
    ty: float = 0.84
    has_arrow: bool = True
    ax_x: float = 0.64
    ax_y: float = 0.76
    color: str = "#ffffff"
    fontsize: float = 11.5
    show_box: bool = False


def format_crystal_label(text: str) -> str:
    """将简写晶面标签（如 110/200_β、001_α、201_γ、110_{β}）转为 Matplotlib mathtext 角标。"""
    s = text.strip()
    if not s or "$" in s:
        return s
    # _{...} -> $_{...}$ （其中 α/β/γ 转为 LaTeX 符号）
    s = re.sub(
        r"_\{([^}]+)\}",
        lambda m: "$_{"
        + m.group(1).replace("α", r"\alpha").replace("β", r"\beta").replace("γ", r"\gamma")
        + "}$",
        s,
    )
    # _α / _β / _γ 或单个数字/字母角标
    s = s.replace("_α", r"$_\alpha$").replace("_β", r"$_\beta$").replace("_γ", r"$_\gamma$")
    return s


@dataclass
class Plot2DOptions:
    cmap: str = "turbo"
    cmap_reverse: bool = False
    scale_mode: str = "log1p"  # "log1p" | "gamma" | "linear" | "asinh"
    gamma: float = 0.45
    auto_range: bool = True
    p_low: float = 1.0
    p_high: float = 99.5
    vmin: float = 0.0
    vmax: float = 17.0
    lock_clim: bool = False
    median_filter: bool = False
    mask_bs_visual: bool = False
    bs_radius_px: float = 35.0
    rotate_deg: int = 0  # 0 | 90 | 180 | 270 (counter-clockwise for display)
    flip_h: bool = False
    flip_v: bool = False
    crop_mode: str = "full"  # "full" | "square_center" | "custom"
    crop_half_px: int = 550
    crop_x1: int = 0
    crop_x2: int = 1341
    crop_y1: int = 0
    crop_y2: int = 1201
    axis_mode: str = "none"  # "none" | "pixel" | "q_nm" | "q_A" | "2theta"
    show_title: bool = False
    title_text: str = ""
    show_colorbar: bool = True
    cbar_pos: str = "right"  # "right" | "bottom"
    cbar_label: str = "Intensity (a.u.)"
    show_scalebar: bool = False
    scalebar_val: float = 5.0
    show_md_arrow: bool = False
    md_style: str = "md_td"  # "md_td" | "single"
    md_angle_deg: float = 90.0
    md_label: str = "MD"
    td_label: str = "TD"
    md_x: float = 0.06
    md_y: float = 0.06
    md_len: float = 0.11
    md_color: str = "#22c55e"
    show_center: bool = False
    ref_2theta_str: str = ""
    annotations: list[Annotation2D] = field(default_factory=list)
    dpi: int = 300


@dataclass
class OrientationRecord:
    name: str
    path: str
    chi_deg: np.ndarray
    intensity: np.ndarray


@dataclass
class OrientationOptions:
    two_theta_deg: float = 20.50
    peak_mode: str = "auto"  # "auto" | "manual"
    manual_peak_deg: float = 0.0
    half_mode: str = "right"  # "right" | "left" | "avg"
    baseline_mode: str = "min"  # "min" | "tail" | "manual" | "none"
    tail_min_deg: float = 70.0
    tail_max_deg: float = 90.0
    manual_baseline: float = 0.0
    integrate_method: str = "trapz"  # "trapz" | "simpson"


@dataclass
class OrientationResult:
    name: str
    two_theta_deg: float
    theta_deg: float
    chi_peak_deg: float
    baseline_val: float
    chi_raw: np.ndarray
    i_raw: np.ndarray
    u_deg: np.ndarray
    u_rad: np.ndarray
    cos_u: np.ndarray
    cos_theta: np.ndarray
    cos_nu: np.ndarray
    cos2_nu: np.ndarray
    sin_nu: np.ndarray
    i_half_raw: np.ndarray
    i_corr: np.ndarray
    y_num: np.ndarray
    y_den: np.ndarray
    int_num: float
    int_den: float
    cos2_avg: float
    f_hkl: float
    f_chain: float
    fwhm_deg: float
    pi_pct: float
    integrate_method: str = "trapz"
    half_mode: str = "right"
    baseline_mode: str = "min"


# --------------------------------------------------------------------- 2D 文件读取
def _parse_edf_header(raw: bytes) -> tuple[dict[str, str], int]:
    """解析 EDF ASCII 头部，返回 (kv字典, 二进制起始偏移字节)。"""
    end_idx = raw.find(b"}\n")
    if end_idx == -1:
        end_idx = raw.find(b"}\r\n")
    if end_idx == -1:
        end_idx = raw.find(b"}")
    if end_idx == -1:
        raise ValueError("未找到 EDF 头文件结束符 '}'")
    header_bytes = raw[: end_idx + 1]
    text = header_bytes.decode("latin1", errors="replace")
    kv: dict[str, str] = {}
    for line in text.splitlines():
        s = line.strip()
        if not s or s in ("{", "}"):
            continue
        if "=" not in s:
            continue
        k, v = s.split("=", 1)
        k = k.strip()
        v = v.strip().rstrip(";").strip()
        kv[k] = v

    if "EDF_HeaderSize" in kv:
        header_size = int(float(kv["EDF_HeaderSize"]))
    else:
        # 按 512 字节块对齐
        after = end_idx + 1
        while after < len(raw) and raw[after : after + 1] in (b"\r", b"\n"):
            after += 1
        header_size = int(math.ceil(after / 512.0) * 512)
    return kv, header_size


def load_edf_2d(path: Path) -> Image2DRecord:
    """读取 ESRF/Xenocs Foxtrot .edf 二维图像文件。"""
    p = Path(path)
    raw = p.read_bytes()
    kv, header_size = _parse_edf_header(raw)

    dim1 = int(float(kv["Dim_1"]))
    dim2 = int(float(kv["Dim_2"]))
    dtype_key = kv.get("DataType", "FloatValue")
    if dtype_key not in _EDF_DTYPE_MAP:
        raise ValueError(f"不支持的 EDF 数据类型：{dtype_key}")
    base_dt = _EDF_DTYPE_MAP[dtype_key][0]
    byte_order = kv.get("ByteOrder", "LowByteFirst")
    endian = "<" if "Low" in byte_order else ">"
    dt = np.dtype(endian + base_dt)

    n_elem = dim1 * dim2
    n_bytes = n_elem * dt.itemsize
    if header_size + n_bytes > len(raw):
        raise ValueError(
            f"EDF 二进制数据长度不足：需要 {header_size + n_bytes} 字节，实际 {len(raw)} 字节"
        )
    # 精确切片，自动忽略末尾可能存在的 512 字节填充
    arr = np.frombuffer(raw[header_size : header_size + n_bytes], dtype=dt).astype(np.float64)
    img = arr.reshape((dim2, dim1)).copy()

    # 处理 Dummy 掩膜像素
    if "Dummy" in kv:
        try:
            dummy = float(kv["Dummy"])
            ddummy = abs(float(kv.get("DDummy", "0.0")))
            mask = np.abs(img - dummy) <= max(ddummy, 1e-12)
            if mask.any():
                img[mask] = np.nan
        except ValueError:
            pass

    def _f(key: str, default: float) -> float:
        try:
            return float(kv[key])
        except Exception:
            return default

    cx = _f("Center_1", DEFAULT_CENTER_X)
    cz = _f("Center_2", DEFAULT_CENTER_Z)
    p_m = _f("PSize_1", DEFAULT_PIXEL_UM * 1e-6)
    sdd_m = _f("SampleDistance", DEFAULT_SDD_MM * 1e-3)
    wl_m = _f("WaveLength", DEFAULT_WAVELENGTH_A * 1e-10)
    exp_s = _f("ExposureTime", 0.0)

    pixel_um = p_m * 1e6 if p_m < 0.01 else p_m
    sdd_mm = sdd_m * 1e3 if sdd_m < 20.0 else sdd_m
    wavelength_A = wl_m * 1e10 if wl_m < 1e-6 else wl_m

    meta = {
        "source": "EDF",
        "title": kv.get("Title", p.name),
        "date": kv.get("Date", ""),
        "delta": _f("Delta", 0.0),
        "gamma": _f("Gamma", 0.0),
        "dummy": kv.get("Dummy", ""),
        "ddummy": kv.get("DDummy", ""),
    }
    return Image2DRecord(
        name=p.stem,
        path=str(p),
        data=img,
        center_x=cx,
        center_z=cz,
        pixel_um=pixel_um,
        sdd_mm=sdd_mm,
        wavelength_A=wavelength_A,
        exposure_s=exp_s,
        meta=meta,
    )


def load_ctxti_2d(
    path: Path,
    default_geom: tuple[float, float, float, float, float] | None = None,
) -> Image2DRecord:
    """读取 .ctxti 或通用二维文本矩阵（空格 / Tab / 逗号分隔）。"""
    p = Path(path)
    text = p.read_text(encoding="utf-8", errors="replace")
    rows: list[np.ndarray] = []
    for line in text.splitlines():
        s = line.strip()
        if not s:
            continue
        sep = "," if ("," in s and " " not in s.strip(",")) else None
        if sep == ",":
            arr = np.fromstring(s, sep=",")
        else:
            s_norm = s.replace(",", " ").replace("\t", " ")
            arr = np.fromstring(s_norm, sep=" ")
        if arr.size >= 5:
            rows.append(arr)
    if not rows:
        raise ValueError(f"未能从 {p.name} 解析出有效的二维数值矩阵")
    widths = {r.size for r in rows}
    if len(widths) != 1:
        raise ValueError(f"二维矩阵列数不一致：{sorted(widths)[:6]}")
    img = np.vstack(rows).astype(np.float64)

    if default_geom is not None:
        cx, cz, pixel_um, sdd_mm, wl_A = default_geom
    else:
        cx, cz, pixel_um, sdd_mm, wl_A = (
            DEFAULT_CENTER_X,
            DEFAULT_CENTER_Z,
            DEFAULT_PIXEL_UM,
            DEFAULT_SDD_MM,
            DEFAULT_WAVELENGTH_A,
        )
    return Image2DRecord(
        name=p.stem,
        path=str(p),
        data=img,
        center_x=cx,
        center_z=cz,
        pixel_um=pixel_um,
        sdd_mm=sdd_mm,
        wavelength_A=wl_A,
        meta={"source": p.suffix.lstrip(".").upper() or "TXT"},
    )


def load_2d_file(
    path: Path | str,
    default_geom: tuple[float, float, float, float, float] | None = None,
) -> Image2DRecord:
    p = Path(path)
    if p.suffix.lower() == ".edf":
        return load_edf_2d(p)
    return load_ctxti_2d(p, default_geom=default_geom)


# --------------------------------------------------------------------- 2D 变换 / 裁剪 / 标尺
def _pixel_to_coord(dx_px: float, dz_px: float, rec: Image2DRecord, axis_mode: str) -> tuple[float, float]:
    """将相对光束中心的像素偏移转换为目标坐标值（线性正切标尺，保证原点 (0, 0) 与直射光束精确重合）。"""
    if axis_mode in ("pixel", "none"):
        return dx_px, dz_px
    p_mm = rec.pixel_um * 1e-3
    sdd = max(rec.sdd_mm, 1e-6)
    wl_A = max(rec.wavelength_A, 1e-6)
    # 在参考角 2θ_ref = 20° 处计算或使用标准线性 q 标度，保证 2D 图像 (0, 0) 精确对齐光束中心
    if axis_mode == "2theta":
        deg_per_px = math.degrees(math.atan(p_mm / sdd))
        return dx_px * deg_per_px, dz_px * deg_per_px
    qA_per_px = (4.0 * math.pi / wl_A) * math.sin(0.5 * math.atan(p_mm / sdd))
    if axis_mode == "q_A":
        return dx_px * qA_per_px, dz_px * qA_per_px
    # q_nm
    qnm_per_px = qA_per_px * 10.0
    return dx_px * qnm_per_px, dz_px * qnm_per_px


def transform_and_crop_2d(
    rec: Image2DRecord, opt: Plot2DOptions
) -> tuple[np.ndarray, float, float, tuple[float, float, float, float]]:
    """执行翻转、旋转、可选去噪、可选 Beamstop 视觉遮罩与裁剪。

    返回:
      (img_cropped, cx_local, cz_local, extent)
      其中 extent = (left, right, bottom, top)，与 imshow(origin='upper') 对齐。
    """
    img = rec.data.astype(np.float64, copy=True)
    cx = float(rec.center_x)
    cz = float(rec.center_z)
    h, w = img.shape

    if opt.flip_h:
        img = img[:, ::-1]
        cx = w - cx
    if opt.flip_v:
        img = img[::-1, :]
        cz = h - cz

    rot = int(opt.rotate_deg) % 360
    if rot == 90:
        # 逆时针 90°: np.rot90(k=1), (x, z) -> (z, W - x)
        old_w = img.shape[1]
        img = np.rot90(img, k=1)
        cx, cz = cz, old_w - cx
    elif rot == 180:
        old_h, old_w = img.shape
        img = np.rot90(img, k=2)
        cx, cz = old_w - cx, old_h - cz
    elif rot == 270:
        # 顺时针 90°: np.rot90(k=3), (x, z) -> (H - z, x)
        old_h = img.shape[0]
        img = np.rot90(img, k=3)
        cx, cz = old_h - cz, cx

    if opt.median_filter:
        finite = np.isfinite(img)
        if finite.any():
            fill = float(np.nanmedian(img))
            work = np.where(finite, img, fill)
            work = median_filter(work, size=3)
            img = np.where(finite, work, np.nan)

    if opt.mask_bs_visual and opt.bs_radius_px > 0:
        hh, ww = img.shape
        yy, xx = np.ogrid[:hh, :ww]
        r2 = (xx + 0.5 - cx) ** 2 + (yy + 0.5 - cz) ** 2
        img[r2 <= opt.bs_radius_px ** 2] = np.nan

    hh, ww = img.shape
    if opt.crop_mode == "square_center":
        half = max(10, int(opt.crop_half_px))
        x1 = int(round(cx - half))
        x2 = int(round(cx + half))
        y1 = int(round(cz - half))
        y2 = int(round(cz + half))
        x1c, x2c = max(0, x1), min(ww, x2)
        y1c, y2c = max(0, y1), min(hh, y2)
        if x2c > x1c + 5 and y2c > y1c + 5:
            img = img[y1c:y2c, x1c:x2c]
            cx -= x1c
            cz -= y1c
    elif opt.crop_mode == "custom":
        x1c = max(0, min(ww - 5, int(opt.crop_x1)))
        x2c = max(x1c + 5, min(ww, int(opt.crop_x2)))
        y1c = max(0, min(hh - 5, int(opt.crop_y1)))
        y2c = max(y1c + 5, min(hh, int(opt.crop_y2)))
        img = img[y1c:y2c, x1c:x2c]
        cx -= x1c
        cz -= y1c

    ch, cw = img.shape
    if opt.axis_mode in ("q_nm", "q_A", "2theta"):
        left, _ = _pixel_to_coord(0.0 - cx, 0.0, rec, opt.axis_mode)
        right, _ = _pixel_to_coord(cw - cx, 0.0, rec, opt.axis_mode)
        # 图像顶部对应 +z（Foxtrot 约定），底部对应 -z
        _, top = _pixel_to_coord(0.0, cz - 0.0, rec, opt.axis_mode)
        _, bottom = _pixel_to_coord(0.0, cz - ch, rec, opt.axis_mode)
        extent = (left, right, bottom, top)
    else:
        extent = (0.0, float(cw), float(ch), 0.0)
    return img, cx, cz, extent


def compute_display_image(img: np.ndarray, opt: Plot2DOptions) -> tuple[np.ndarray, float, float]:
    """根据强度映射模式与 vmin/vmax 计算用于 imshow 的显示数组。

    返回: (disp_img, actual_vmin, actual_vmax) （actual_vmin/vmax 为原始强度空间数值）
    """
    valid = img[np.isfinite(img)]
    if valid.size == 0:
        return img.copy(), 0.0, 1.0

    if opt.auto_range and not opt.lock_clim:
        p_lo = float(np.clip(opt.p_low, 0.0, 99.0))
        p_hi = float(np.clip(opt.p_high, p_lo + 0.1, 100.0))
        vmin = float(np.nanpercentile(valid, p_lo))
        vmax = float(np.nanpercentile(valid, p_hi))
    else:
        vmin = float(opt.vmin)
        vmax = float(opt.vmax)

    if not np.isfinite(vmin):
        vmin = 0.0
    if not np.isfinite(vmax) or vmax <= vmin:
        vmax = vmin + 1.0

    clipped = np.clip(img, vmin, vmax)
    mode = opt.scale_mode
    if mode == "log1p":
        disp = np.log1p(np.clip(clipped - min(vmin, 0.0), 0.0, None))
    elif mode == "gamma":
        norm = np.clip((clipped - vmin) / (vmax - vmin), 0.0, 1.0)
        g = max(0.05, float(opt.gamma))
        disp = np.power(norm, g)
    elif mode == "asinh":
        scale = max((vmax - vmin) * 0.05, 1e-6)
        disp = np.arcsinh((clipped - vmin) / scale)
    else:
        disp = clipped
    return disp, vmin, vmax


def axis_label_for_mode(axis_mode: str) -> tuple[str, str]:
    if axis_mode == "pixel":
        return "X (pixel)", "Z (pixel)"
    if axis_mode == "q_nm":
        return r"$q_x$ (nm$^{-1}$)", r"$q_z$ (nm$^{-1}$)"
    if axis_mode == "q_A":
        return r"$q_x$ (Å$^{-1}$)", r"$q_z$ (Å$^{-1}$)"
    if axis_mode == "2theta":
        return r"$2\theta_x$ (°)", r"$2\theta_z$ (°)"
    return "", ""


def scale_ticks_for_display(vmin: float, vmax: float, opt: Plot2DOptions) -> tuple[np.ndarray, list[str]]:
    """为 colorbar 生成原始物理强度刻度的近似映射标签。"""
    mode = opt.scale_mode
    if mode == "linear":
        ticks = np.linspace(vmin, vmax, 6)
        return ticks, [f"{t:.3g}" for t in ticks]
    if mode == "log1p":
        shift = min(vmin, 0.0)
        raw_vals = np.linspace(vmin, vmax, 5)
        pos = np.log1p(np.clip(raw_vals - shift, 0.0, None))
        return pos, [f"{v:.3g}" for v in raw_vals]
    if mode == "gamma":
        g = max(0.05, float(opt.gamma))
        raw_vals = np.array([vmin + f * (vmax - vmin) for f in (0.0, 0.25, 0.5, 0.75, 1.0)])
        pos = np.power(np.clip((raw_vals - vmin) / max(vmax - vmin, 1e-12), 0.0, 1.0), g)
        return pos, [f"{v:.3g}" for v in raw_vals]
    # asinh
    scale = max((vmax - vmin) * 0.05, 1e-6)
    raw_vals = np.linspace(vmin, vmax, 5)
    pos = np.arcsinh((raw_vals - vmin) / scale)
    return pos, [f"{v:.3g}" for v in raw_vals]


# --------------------------------------------------------------------- 从 2D 提取方位角曲线
def extract_azimuthal_from_2d(
    rec: Image2DRecord,
    tth_min: float,
    tth_max: float,
    step_deg: float = 1.0,
) -> OrientationRecord:
    """按 Foxtrot 坐标系约定提取指定 2θ 环范围的方位角分布 I(χ)。

    约定：原点位于左上角 (NW)，像素中心为 (j+0.5, i+0.5)，
          水平向右 (+x) 为 χ = 0°，逆时针增大至 360°。
    """
    if tth_max <= tth_min:
        raise ValueError("2θ 上限必须大于下限")
    img = rec.data
    h, w = img.shape
    cx, cz = float(rec.center_x), float(rec.center_z)
    p_mm = rec.pixel_um * 1e-3
    sdd = max(rec.sdd_mm, 1e-6)

    yy, xx = np.indices((h, w), dtype=np.float64)
    dx = (xx + 0.5) - cx
    dz = -((yy + 0.5) - cz)  # 向上为 +z
    r_px = np.hypot(dx, dz)
    tth = np.degrees(np.arctan2(r_px * p_mm, sdd))

    mask = np.isfinite(img) & (tth >= tth_min) & (tth <= tth_max)
    if not mask.any():
        raise ValueError(f"在 2θ ∈ [{tth_min:g}°, {tth_max:g}°] 范围内未找到有效像素")

    chi = np.degrees(np.arctan2(dz[mask], dx[mask])) % 360.0
    vals = img[mask]

    step = max(0.25, float(step_deg))
    n_bins = int(round(360.0 / step))
    edges = np.linspace(0.0, 360.0, n_bins + 1)
    centers = 0.5 * (edges[:-1] + edges[1:])
    idx = np.clip(np.searchsorted(edges, chi, side="right") - 1, 0, n_bins - 1)
    sums = np.bincount(idx, weights=vals, minlength=n_bins)
    cnts = np.bincount(idx, minlength=n_bins)
    with np.errstate(invalid="ignore", divide="ignore"):
        prof = np.where(cnts > 0, sums / cnts, np.nan)

    valid = np.isfinite(prof)
    return OrientationRecord(
        name=f"{rec.name}_({tth_min:g}-{tth_max:g}deg)",
        path=rec.path,
        chi_deg=centers[valid],
        intensity=prof[valid],
    )


# --------------------------------------------------------------------- 1D 方位角数据导入
def parse_azimuthal_text(text: str, name: str = "pasted", path: str = "") -> OrientationRecord:
    """解析两列方位角文本数据（兼容 Foxtrot 表头、Tab/空格/逗号、NaN）。"""
    xs: list[float] = []
    ys: list[float] = []
    for line in text.splitlines():
        s = line.strip()
        if not s or s.startswith("#"):
            continue
        parts = [t for t in re.split(r"[\t,; ]+", s) if t]
        if len(parts) < 2:
            continue
        try:
            x = float(parts[0])
            y = float(parts[1])
        except ValueError:
            continue
        if math.isfinite(x) and math.isfinite(y):
            xs.append(x)
            ys.append(y)
    if len(xs) < 10:
        raise ValueError("有效方位角数据点数不足（至少需要 10 个有限数值点）")
    arr_x = np.asarray(xs, dtype=np.float64)
    arr_y = np.asarray(ys, dtype=np.float64)
    order = np.argsort(arr_x)
    return OrientationRecord(name=name, path=path, chi_deg=arr_x[order], intensity=arr_y[order])


def load_azimuthal_1d(path: Path | str) -> OrientationRecord:
    p = Path(path)
    if p.suffix.lower() in (".xlsx", ".xlsm"):
        from openpyxl import load_workbook

        wb = load_workbook(p, read_only=True, data_only=True)
        try:
            ws = wb.active
            xs: list[float] = []
            ys: list[float] = []
            for row in ws.iter_rows(values_only=True):
                if not row or len(row) < 2:
                    continue
                try:
                    x = float(row[0])
                    y = float(row[1])
                except (TypeError, ValueError):
                    continue
                if math.isfinite(x) and math.isfinite(y):
                    xs.append(x)
                    ys.append(y)
        finally:
            wb.close()
        if len(xs) < 10:
            raise ValueError(f"未能从 Excel {p.name} 的前两列解析出足够的有效数值点")
        arr_x = np.asarray(xs, dtype=np.float64)
        arr_y = np.asarray(ys, dtype=np.float64)
        order = np.argsort(arr_x)
        return OrientationRecord(name=p.stem, path=str(p), chi_deg=arr_x[order], intensity=arr_y[order])

    raw = p.read_bytes()
    for enc in ("utf-8-sig", "utf-8", "gb18030", "latin1"):
        try:
            text = raw.decode(enc)
            break
        except UnicodeDecodeError:
            continue
    else:
        text = raw.decode("latin1", errors="replace")
    return parse_azimuthal_text(text, name=p.stem, path=str(p))


# --------------------------------------------------------------------- Polanyi / Herman 取向计算
def _compute_half_fwhm(u_deg: np.ndarray, y: np.ndarray) -> float:
    """在 u ∈ [0, 90] 峰曲线上估算半高宽 FWHM（兼容峰位于 u≈0° 或 u≈90° 两种参考轴）。"""
    if u_deg.size < 3:
        return float("nan")
    ymax = float(np.nanmax(y))
    if not np.isfinite(ymax) or ymax <= 0:
        return float("nan")
    half = 0.5 * ymax
    idx_peak = int(np.nanargmax(y))
    u_pk = float(u_deg[idx_peak])

    def _side_hw(su: np.ndarray, sy: np.ndarray) -> float | None:
        below = np.where(sy <= half)[0]
        if below.size == 0:
            return None
        k = int(below[0])
        if k == 0:
            return 0.0
        u0, u1 = float(su[k - 1]), float(su[k])
        y0, y1 = float(sy[k - 1]), float(sy[k])
        uh = u0 if abs(y1 - y0) < 1e-12 else u0 + (half - y0) * (u1 - u0) / (y1 - y0)
        return abs(uh - u_pk)

    hw_r = _side_hw(u_deg[idx_peak:], y[idx_peak:])
    hw_l = _side_hw(u_deg[: idx_peak + 1][::-1], y[: idx_peak + 1][::-1])
    if hw_r is not None and hw_l is not None:
        fwhm = hw_l + hw_r
    elif hw_r is not None:
        fwhm = 2.0 * hw_r
    elif hw_l is not None:
        fwhm = 2.0 * hw_l
    else:
        return float("nan")
    return float(max(0.0, min(180.0, fwhm)))


def _integrate_xy(y: np.ndarray, x: np.ndarray, method: str) -> float:
    if y.size < 2:
        return float("nan")
    if method == "simpson" and y.size >= 3:
        return float(simpson(y, x=x))
    return float(np.trapezoid(y, x))


def compute_herman_orientation(rec: OrientationRecord, opt: OrientationOptions) -> OrientationResult:
    """按 Polanyi 与 Herman 方程计算取向参数 f_hkl。

    公式（与用户上传的 Excel / Word 模板完全一致）：
        cos(ν) = cos(μ) · cos(θ_hkl)
        sin(ν) = sqrt(1 - cos²(ν))
        ⟨cos²ν⟩ = ∫[0, 90°] I(μ)·cos²ν·sinν dμ / ∫[0, 90°] I(μ)·sinν dμ
        f_hkl = (3⟨cos²ν⟩ - 1) / 2
    """
    chi_raw = np.asarray(rec.chi_deg, dtype=np.float64)
    i_raw = np.asarray(rec.intensity, dtype=np.float64)
    finite = np.isfinite(chi_raw) & np.isfinite(i_raw)
    chi_raw = chi_raw[finite]
    i_raw = i_raw[finite]
    if chi_raw.size < 5:
        raise ValueError("有效方位角点数不足")

    if opt.peak_mode == "manual":
        chi_peak = float(opt.manual_peak_deg)
    else:
        chi_peak = float(chi_raw[int(np.argmax(i_raw))])

    # 判断输入是否已处于 [-90, 90] 或 [0, 90] 范围，避免重复 wrap 破坏端点
    mu = ((chi_raw - chi_peak + 180.0) % 360.0) - 180.0
    if opt.peak_mode == "manual" and np.min(chi_raw) >= -95.0 and np.max(chi_raw) <= 95.0:
        mu = chi_raw - chi_peak

    if opt.half_mode == "right":
        m = (mu >= -1e-9) & (mu <= 90.0 + 1e-9)
        if m.sum() < 3:
            raise ValueError("右侧 [0°, +90°] 区间内数据点不足 3 个")
        u_deg = mu[m]
        i_half_raw = i_raw[m]
        order = np.argsort(u_deg)
        u_deg = u_deg[order]
        i_half_raw = i_half_raw[order]
    elif opt.half_mode == "left":
        m = (mu >= -90.0 - 1e-9) & (mu <= 1e-9)
        if m.sum() < 3:
            raise ValueError("左侧 [-90°, 0°] 区间内数据点不足 3 个")
        u_deg = -mu[m]
        i_half_raw = i_raw[m]
        order = np.argsort(u_deg)
        u_deg = u_deg[order]
        i_half_raw = i_half_raw[order]
    else:  # "avg"
        mr = (mu >= -1e-9) & (mu <= 90.0 + 1e-9)
        ml = (mu >= -90.0 - 1e-9) & (mu <= 1e-9)
        if mr.sum() < 3 and ml.sum() < 3:
            raise ValueError("左右半区数据点均不足 3 个")
        u_grid = np.linspace(0.0, 90.0, 91)
        if mr.sum() >= 3 and ml.sum() >= 3:
            ur, ir = mu[mr], i_raw[mr]
            orr = np.argsort(ur)
            ul, il = -mu[ml], i_raw[ml]
            orl = np.argsort(ul)
            pr = np.interp(u_grid, ur[orr], ir[orr])
            pl = np.interp(u_grid, ul[orl], il[orl])
            i_half_raw = 0.5 * (pr + pl)
        elif mr.sum() >= 3:
            ur, ir = mu[mr], i_raw[mr]
            orr = np.argsort(ur)
            i_half_raw = np.interp(u_grid, ur[orr], ir[orr])
        else:
            ul, il = -mu[ml], i_raw[ml]
            orl = np.argsort(ul)
            i_half_raw = np.interp(u_grid, ul[orl], il[orl])
        u_deg = u_grid

    # 去除重复角度以免数值积分异常
    u_uniq, uniq_idx = np.unique(np.round(u_deg, 9), return_index=True)
    u_deg = u_deg[uniq_idx]
    i_half_raw = i_half_raw[uniq_idx]

    # 基线扣除
    if opt.baseline_mode == "min":
        bval = float(np.nanmin(i_half_raw))
    elif opt.baseline_mode == "tail":
        tm = (u_deg >= min(opt.tail_min_deg, opt.tail_max_deg)) & (
            u_deg <= max(opt.tail_min_deg, opt.tail_max_deg)
        )
        if tm.any():
            bval = float(np.nanmean(i_half_raw[tm]))
        else:
            bval = float(np.nanmin(i_half_raw))
    elif opt.baseline_mode == "manual":
        bval = float(opt.manual_baseline)
    else:
        bval = 0.0

    i_corr = np.clip(i_half_raw - bval, 0.0, None)

    two_theta = float(opt.two_theta_deg)
    theta_deg = two_theta / 2.0
    u_rad = np.radians(u_deg)
    cos_u = np.cos(u_rad)
    cos_theta = np.full_like(u_deg, math.cos(math.radians(theta_deg)))
    cos_nu = cos_u * cos_theta
    cos2_nu = cos_nu ** 2
    sin_nu = np.sqrt(np.clip(1.0 - cos2_nu, 0.0, 1.0))

    y_num = i_corr * cos2_nu * sin_nu
    y_den = i_corr * sin_nu

    # 与 Origin / 用户 Excel 对齐：以 u(°) 为横坐标积分（分子分母同乘 π/180 会约去，数值完全一致）
    int_num = _integrate_xy(y_num, u_deg, opt.integrate_method)
    int_den = _integrate_xy(y_den, u_deg, opt.integrate_method)
    if not np.isfinite(int_den) or abs(int_den) < 1e-15:
        cos2_avg = float("nan")
        f_hkl = float("nan")
        f_chain = float("nan")
    else:
        cos2_avg = float(int_num / int_den)
        f_hkl = float((3.0 * cos2_avg - 1.0) / 2.0)
        f_chain = float(-2.0 * f_hkl)

    fwhm_deg = _compute_half_fwhm(u_deg, i_corr)
    pi_pct = float((180.0 - fwhm_deg) / 180.0 * 100.0) if np.isfinite(fwhm_deg) else float("nan")

    return OrientationResult(
        name=rec.name,
        two_theta_deg=two_theta,
        theta_deg=theta_deg,
        chi_peak_deg=chi_peak,
        baseline_val=bval,
        chi_raw=chi_raw,
        i_raw=i_raw,
        u_deg=u_deg,
        u_rad=u_rad,
        cos_u=cos_u,
        cos_theta=cos_theta,
        cos_nu=cos_nu,
        cos2_nu=cos2_nu,
        sin_nu=sin_nu,
        i_half_raw=i_half_raw,
        i_corr=i_corr,
        y_num=y_num,
        y_den=y_den,
        int_num=int_num,
        int_den=int_den,
        cos2_avg=cos2_avg,
        f_hkl=f_hkl,
        f_chain=f_chain,
        fwhm_deg=fwhm_deg,
        pi_pct=pi_pct,
        integrate_method=opt.integrate_method,
        half_mode=opt.half_mode,
        baseline_mode=opt.baseline_mode,
    )


# --------------------------------------------------------------------- Excel 导出
def _clean_val(v: Any) -> Any:
    if isinstance(v, (float, np.floating)) and not math.isfinite(float(v)):
        return None
    if isinstance(v, np.floating):
        return float(v)
    if isinstance(v, np.integer):
        return int(v)
    return v


def write_orientation_xlsx(path: Path | str, res: OrientationResult) -> None:
    """导出与用户模板一致的取向计算明细 Excel（含汇总页与逐行公式表）。"""
    from openpyxl import Workbook
    from openpyxl.styles import Font, PatternFill

    wb = Workbook()
    ws_sum = wb.active
    ws_sum.title = "取向结果汇总"
    ws_sum.append(["指标", "数值", "说明"])
    rows_sum = [
        ("样品名称", res.name, ""),
        ("2θ_hkl (°)", res.two_theta_deg, "衍射峰位"),
        ("θ_hkl (°)", res.theta_deg, "布拉格半角 = 2θ/2"),
        ("归零峰中心 χ₀ (°)", res.chi_peak_deg, "原始曲线平移基准"),
        ("基线扣除值", res.baseline_val, f"模式：{res.baseline_mode}"),
        ("积分半区模式", res.half_mode, "right / left / avg"),
        ("积分方法", res.integrate_method, "trapz（梯形法，与Origin一致）/ simpson"),
        ("∫ I·cos²ν·sinν dμ", res.int_num, "积分分子"),
        ("∫ I·sinν dμ", res.int_den, "积分分母"),
        ("⟨cos²ν⟩", res.cos2_avg, "分子 / 分母"),
        ("Herman f_hkl", res.f_hkl, "(3⟨cos²ν⟩ - 1) / 2"),
        ("分子链取向 f_c = -2 f_hkl", res.f_chain, "适用于赤道晶面如 PVDF (110)/(200)"),
        ("FWHM (°)", res.fwhm_deg, "方位角半高宽（2 × 半峰位置）"),
        ("取向度 Π (%)", res.pi_pct, "(180° - FWHM) / 180° × 100%"),
    ]
    for r in rows_sum:
        ws_sum.append([_clean_val(x) for x in r])

    hdr_fill = PatternFill("solid", fgColor="E2EEF4")
    for c in range(1, 4):
        cell = ws_sum.cell(1, c)
        cell.font = Font(bold=True)
        cell.fill = hdr_fill
    ws_sum.column_dimensions["A"].width = 24
    ws_sum.column_dimensions["B"].width = 20
    ws_sum.column_dimensions["C"].width = 40

    # 明细页（对标用户 Excel 列顺序）
    ws_det = wb.create_sheet("Polanyi明细计算")
    headers = [
        "u (°)",
        "u (rad)",
        "cos(u)",
        "cos(θ)",
        "cos(ν)",
        "cos²(ν)",
        "sin(ν)",
        "I_raw",
        "I_corr",
        "I·cos²ν·sinν",
        "I·sinν",
    ]
    ws_det.append(headers)
    for c in range(1, len(headers) + 1):
        cell = ws_det.cell(1, c)
        cell.font = Font(bold=True)
        cell.fill = PatternFill("solid", fgColor="FFF2CC" if c in (2, 3, 5, 6, 8, 9, 10, 11) else "DEEBF7")
    for i in range(res.u_deg.size):
        ws_det.append(
            [
                _clean_val(res.u_deg[i]),
                _clean_val(res.u_rad[i]),
                _clean_val(res.cos_u[i]),
                _clean_val(res.cos_theta[i]),
                _clean_val(res.cos_nu[i]),
                _clean_val(res.cos2_nu[i]),
                _clean_val(res.sin_nu[i]),
                _clean_val(res.i_half_raw[i]),
                _clean_val(res.i_corr[i]),
                _clean_val(res.y_num[i]),
                _clean_val(res.y_den[i]),
            ]
        )

    # 原始数据页
    ws_raw = wb.create_sheet("原始方位角曲线")
    ws_raw.append(["Azimuth χ (°)", "Intensity"])
    ws_raw.cell(1, 1).font = Font(bold=True)
    ws_raw.cell(1, 2).font = Font(bold=True)
    for i in range(res.chi_raw.size):
        ws_raw.append([_clean_val(res.chi_raw[i]), _clean_val(res.i_raw[i])])

    wb.save(Path(path))


def write_orientation_batch_xlsx(path: Path | str, results: list[OrientationResult]) -> None:
    """导出多样品取向参数汇总对比 Excel。"""
    from openpyxl import Workbook
    from openpyxl.styles import Font, PatternFill

    wb = Workbook()
    ws = wb.active
    ws.title = "多样品取向汇总"
    headers = [
        "样品名称",
        "2θ (°)",
        "θ (°)",
        "χ₀ (°)",
        "基线值",
        "∫分子",
        "∫分母",
        "⟨cos²ν⟩",
        "Herman f_hkl",
        "f_c = -2 f_hkl",
        "FWHM (°)",
        "Π (%)",
        "半区",
        "积分方法",
    ]
    ws.append(headers)
    hdr_fill = PatternFill("solid", fgColor="E2EEF4")
    for c in range(1, len(headers) + 1):
        cell = ws.cell(1, c)
        cell.font = Font(bold=True)
        cell.fill = hdr_fill
    for res in results:
        ws.append(
            [
                _clean_val(x)
                for x in (
                    res.name,
                    res.two_theta_deg,
                    res.theta_deg,
                    res.chi_peak_deg,
                    res.baseline_val,
                    res.int_num,
                    res.int_den,
                    res.cos2_avg,
                    res.f_hkl,
                    res.f_chain,
                    res.fwhm_deg,
                    res.pi_pct,
                    res.half_mode,
                    res.integrate_method,
                )
            ]
        )
    ws.column_dimensions["A"].width = 28
    wb.save(Path(path))
