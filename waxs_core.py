"""PVDF WAXS 分峰拟合与晶粒尺寸计算核心引擎（参考 Purushothaman et al., ACS Appl. Polym. Mater. 2024, 6, 8291–8305）。

功能模块：
  1. 数据解析：支持 .txt/.xy/.csv/.dat 自动识别编码、跳过表头及 NaN/Inf 行，以及手动粘贴。
  2. 预处理：区间裁切（默认 12°–25°）、多种基线扣除（贴底直线/端点直线/宽谱 PCHIP 样条/不扣）、面积归一化。
  3. 峰函数：Gaussian、Pearson VII (式 2.2)、Pseudo-Voigt；宽度参数统一为真实 FWHM (°)。
  4. 晶相预设：仅保留预设1（β/γ 共存四峰）与预设3（α+β+γ 全晶相混合），支持自由增删与启用切换。
  5. 两步有界非线性拟合（scipy.optimize.least_squares trf）+ NNLS 初值估计 + Hit Bounds & Dependency 诊断。
  6. Scherrer 晶粒尺寸（可选扣除仪器展宽，默认关闭）+ 体积结晶度 χ_v 与 α/β/γ/非晶相含量汇总。
  7. 原子保存（临时文件 + fsync + 原子替换 + .bak 备份）及一站式 5 工作表 Excel / 多样品汇总导出。
"""
from __future__ import annotations

import csv
import dataclasses
import os
import re
import shutil
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterable

import numpy as np
from scipy.interpolate import PchipInterpolator
from scipy.optimize import least_squares, nnls
from scipy.special import gammaln

DEFAULT_K = 0.9
DEFAULT_LAMBDA_NM = 0.154189  # Cu Kα (nm)
DEFAULT_WIDE_ANCHORS = "9.5, 11.2, 25.2, 30.5"

PHASE_LIST = ["Amorphous", "α", "β", "γ"]
PHASE_LABELS = {
    "Amorphous": "非晶相 (Amorphous)",
    "α": "α 相",
    "β": "β 相",
    "γ": "γ 相",
}

FUNC_LABELS = {
    "gauss": "Gaussian",
    "pearson7": "Pearson VII",
    "pvoigt": "Pseudo-Voigt",
}

BASELINE_MODES = {
    "linear_tangent": "贴底直线 Linear（推荐）",
    "linear_endpoints": "首尾端点直线 Linear",
    "wide_spline": "宽谱谷底样条 Polyspline",
    "none": "不扣基线",
}

AREA_MODES = {
    "analytic": "解析峰面积（Origin 同口径）",
    "window": "裁切窗口内数值积分面积",
}

INST_MODES = {
    "gaussian": "高斯平方差 √(B_obs² − B_inst²)",
    "lorentzian": "洛伦兹线性 (B_obs − B_inst)",
}

PRESET_LABELS = {
    "preset_bg4": "预设1：β/γ 共存四峰（单步拉伸默认）",
    "preset_abg": "预设3：α+β+γ 全晶相混合预设（文献 Table 1）",
}


# ====================================================================== 文件安全写入
def atomic_write_text(path: Path | str, text: str, keep_backup: bool = False, encoding: str = "utf-8") -> None:
    """临时文件写入 + fsync + 原子替换，可选保留上一版有效 .bak 备份。"""
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_name(f".{p.name}.{os.getpid()}.tmp")
    with open(tmp, "w", encoding=encoding, newline="\n") as f:
        f.write(text)
        f.flush()
        try:
            os.fsync(f.fileno())
        except OSError:
            pass
    if keep_backup and p.exists() and p.stat().st_size > 0:
        bak = p.with_name(p.name + ".bak")
        try:
            shutil.copy2(p, bak)
        except OSError:
            pass
    os.replace(tmp, p)


# ====================================================================== 数据结构
@dataclass
class PeakSpec:
    enabled: bool = True
    name: str = "新子峰"
    phase: str = "β"            # Amorphous / α / β / γ
    func: str = "pearson7"      # gauss / pearson7 / pvoigt
    xc: float = 20.80
    xc_min: float = 20.50
    xc_max: float = 21.10
    fix_xc: bool = False
    fwhm: float = 0.90
    fwhm_min: float = 0.30
    fwhm_max: float = 2.50
    fix_fwhm: bool = False
    m: float = 2.0              # Pearson VII 指数 m (>0.5) 或 Pseudo-Voigt η ([0,1])
    m_min: float = 0.8
    m_max: float = 10.0
    fix_m: bool = True
    h_init: float = 0.0         # <=0 时自动通过 NNLS 估算初值

    def copy(self) -> "PeakSpec":
        return dataclasses.replace(self)

    def to_json(self) -> dict:
        return dataclasses.asdict(self)

    @staticmethod
    def from_json(d: dict) -> "PeakSpec":
        names = {f.name for f in dataclasses.fields(PeakSpec)}
        return PeakSpec(**{k: v for k, v in d.items() if k in names})


@dataclass
class WaxsOptions:
    crop_min: float = 12.0
    crop_max: float = 25.0
    baseline_mode: str = "linear_tangent"
    wide_anchors: str = DEFAULT_WIDE_ANCHORS
    clamp_neg: bool = False
    area_mode: str = "analytic"
    two_step: bool = True
    scherrer_k: float = DEFAULT_K
    wavelength_nm: float = DEFAULT_LAMBDA_NM
    use_inst_broadening: bool = False   # 默认关闭
    b_inst_deg: float = 0.10
    inst_mode: str = "gaussian"
    preset_key: str = "preset_bg4"

    def to_json(self) -> dict:
        return dataclasses.asdict(self)

    @staticmethod
    def from_json(d: dict) -> "WaxsOptions":
        names = {f.name for f in dataclasses.fields(WaxsOptions)}
        return WaxsOptions(**{k: v for k, v in d.items() if k in names})


@dataclass
class SampleRecord:
    name: str
    x: np.ndarray               # 原始 2θ (°)
    y: np.ndarray               # 原始强度
    source: str = ""
    note: str = ""
    modality: str = "WAXS"      # 预留 FT-IR / Raman 扩展
    options: WaxsOptions = field(default_factory=WaxsOptions)
    peaks: list[PeakSpec] = field(default_factory=list)

    def __post_init__(self):
        if not self.peaks:
            self.peaks = make_preset(self.options.preset_key)

    @property
    def n(self) -> int:
        return int(len(self.x))

    @property
    def x_min(self) -> float:
        return float(self.x[0]) if len(self.x) else float("nan")

    @property
    def x_max(self) -> float:
        return float(self.x[-1]) if len(self.x) else float("nan")

    def key(self) -> tuple:
        if self.n == 0:
            return (self.name, 0)
        return (
            self.name,
            self.n,
            round(float(self.x[0]), 5),
            round(float(self.x[-1]), 5),
            round(float(np.sum(self.y)), 4),
        )

    def to_json(self) -> dict:
        return {
            "name": self.name,
            "x": [float(v) for v in self.x],
            "y": [float(v) for v in self.y],
            "source": self.source,
            "note": self.note,
            "modality": self.modality,
            "options": self.options.to_json(),
            "peaks": [p.to_json() for p in self.peaks],
        }

    @staticmethod
    def from_json(d: dict) -> "SampleRecord":
        opts = WaxsOptions.from_json(d.get("options", {}))
        pks = [PeakSpec.from_json(p) for p in d.get("peaks", [])] or make_preset(opts.preset_key)
        return SampleRecord(
            name=str(d.get("name", "sample")),
            x=np.asarray(d.get("x", []), dtype=float),
            y=np.asarray(d.get("y", []), dtype=float),
            source=str(d.get("source", "")),
            note=str(d.get("note", "")),
            modality=str(d.get("modality", "WAXS")),
            options=opts,
            peaks=pks,
        )


@dataclass
class PreprocessResult:
    x_raw: np.ndarray
    y_raw: np.ndarray
    base_full: np.ndarray
    x_crop: np.ndarray
    y_crop_raw: np.ndarray
    baseline: np.ndarray
    y_sub: np.ndarray
    area_before_norm: float
    y_norm: np.ndarray
    mode: str
    anchors_used: list[tuple[float, float]] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)


@dataclass
class PeakFitItem:
    index: int
    name: str
    phase: str
    func: str
    xc: float
    fix_xc: bool
    xc_min: float
    xc_max: float
    fwhm_obs: float
    fwhm_corr: float
    w_origin_2sigma: float
    fix_fwhm: bool
    fwhm_min: float
    fwhm_max: float
    m: float
    fix_m: bool
    h_norm: float
    h_raw: float
    area_analytic_norm: float
    area_analytic_raw: float
    area_window_norm: float
    area_window_raw: float
    area_used_norm: float
    area_pct: float             # 占全谱总面积比例 (%)
    area_in_cr_pct: float       # 晶区内相对比例 (%，不含非晶相；非晶峰为 NaN)
    d_scherrer_nm: float
    scherrer_note: str
    hit_bounds: list[str]
    hit_fwhm_bound: bool
    max_dependency: float
    curve_norm: np.ndarray
    curve_raw: np.ndarray


@dataclass
class FitResult:
    ok: bool
    message: str
    prep: PreprocessResult
    options: WaxsOptions
    peaks: list[PeakFitItem]
    y_fit_norm: np.ndarray
    resid_norm: np.ndarray
    y_cr_norm: np.ndarray
    y_fit_raw: np.ndarray
    resid_raw: np.ndarray
    r2: float
    adj_r2: float
    rmse_norm: float
    rmse_raw: float
    area_am_used: float
    area_cr_used: float
    chi_v_pct: float
    amorphous_pct: float
    phase_total_pct: dict[str, float]
    phase_in_cr_pct: dict[str, float]
    max_dependency: float
    warnings: list[str]
    n_free_params: int
    nfev: int


# ====================================================================== 晶相预设（仅预设1 与 预设3）
def make_preset(key: str) -> list[PeakSpec]:
    if key == "preset_abg":
        return [
            PeakSpec(
                enabled=True, name="非晶弥散峰 (Amorphous)", phase="Amorphous", func="gauss",
                xc=18.667, xc_min=18.45, xc_max=18.85, fix_xc=True,
                fwhm=6.70, fwhm_min=4.00, fwhm_max=8.00, fix_fwhm=False,
                m=2.0, m_min=0.8, m_max=10.0, fix_m=True,
            ),
            PeakSpec(
                enabled=True, name="α (100)", phase="α", func="pearson7",
                xc=17.86, xc_min=17.60, xc_max=18.05, fix_xc=False,
                fwhm=0.65, fwhm_min=0.25, fwhm_max=1.40, fix_fwhm=False,
                m=2.0, m_min=0.8, m_max=10.0, fix_m=True,
            ),
            PeakSpec(
                enabled=True, name="α (020)", phase="α", func="pearson7",
                xc=18.38, xc_min=18.20, xc_max=18.55, fix_xc=False,
                fwhm=0.65, fwhm_min=0.25, fwhm_max=1.40, fix_fwhm=False,
                m=2.0, m_min=0.8, m_max=10.0, fix_m=True,
            ),
            PeakSpec(
                enabled=False, name="γ (020)", phase="γ", func="pearson7",
                xc=18.50, xc_min=18.30, xc_max=18.65, fix_xc=False,
                fwhm=1.20, fwhm_min=0.40, fwhm_max=1.60, fix_fwhm=False,
                m=2.0, m_min=0.8, m_max=10.0, fix_m=True,
            ),
            PeakSpec(
                enabled=True, name="α (110)", phase="α", func="pearson7",
                xc=20.11, xc_min=19.85, xc_max=20.25, fix_xc=False,
                fwhm=0.75, fwhm_min=0.25, fwhm_max=1.50, fix_fwhm=False,
                m=2.0, m_min=0.8, m_max=10.0, fix_m=True,
            ),
            PeakSpec(
                enabled=True, name="γ (110)/(101)", phase="γ", func="pearson7",
                xc=20.35, xc_min=20.15, xc_max=20.58, fix_xc=False,
                fwhm=1.30, fwhm_min=0.50, fwhm_max=2.00, fix_fwhm=False,
                m=2.0, m_min=0.8, m_max=10.0, fix_m=True,
            ),
            PeakSpec(
                enabled=True, name="β (110)/(200)", phase="β", func="pearson7",
                xc=20.78, xc_min=20.62, xc_max=21.00, fix_xc=False,
                fwhm=0.85, fwhm_min=0.35, fwhm_max=1.45, fix_fwhm=False,
                m=2.0, m_min=0.8, m_max=10.0, fix_m=True,
            ),
        ]
    # 默认预设1：β/γ 共存四峰（单步拉伸）
    return [
        PeakSpec(
            enabled=True, name="非晶弥散峰 (Amorphous)", phase="Amorphous", func="gauss",
            xc=18.667, xc_min=18.55, xc_max=18.75, fix_xc=True,
            fwhm=6.70, fwhm_min=4.20, fwhm_max=7.50, fix_fwhm=False,
            m=2.0, m_min=0.8, m_max=10.0, fix_m=True,
        ),
        PeakSpec(
            enabled=True, name="γ (020)", phase="γ", func="pearson7",
            xc=18.50, xc_min=18.30, xc_max=18.65, fix_xc=False,
            fwhm=1.30, fwhm_min=0.60, fwhm_max=1.60, fix_fwhm=False,
            m=2.0, m_min=0.8, m_max=10.0, fix_m=True,
        ),
        PeakSpec(
            enabled=True, name="γ (110)/(101)", phase="γ", func="pearson7",
            xc=20.30, xc_min=20.10, xc_max=20.55, fix_xc=False,
            fwhm=1.50, fwhm_min=0.60, fwhm_max=2.00, fix_fwhm=False,
            m=2.0, m_min=0.8, m_max=10.0, fix_m=True,
        ),
        PeakSpec(
            enabled=True, name="β (110)/(200)", phase="β", func="pearson7",
            xc=20.80, xc_min=20.65, xc_max=20.95, fix_xc=False,
            fwhm=0.86, fwhm_min=0.40, fwhm_max=1.40, fix_fwhm=False,
            m=2.0, m_min=0.8, m_max=10.0, fix_m=True,
        ),
    ]


# ====================================================================== 解析器
_NUM_RE = re.compile(r"[-+]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][-+]?\d+)?")


def _decode_bytes(raw: bytes) -> str:
    for enc in ("utf-8-sig", "gbk", "utf-16", "latin-1"):
        try:
            return raw.decode(enc)
        except Exception:
            continue
    return raw.decode("utf-8", errors="replace")


def parse_xy_text(text: str) -> tuple[np.ndarray, np.ndarray]:
    """解析两列数值文本（Tab / 空格 / 逗号 / 分号），自动跳过表头、注释与 NaN/Inf 行。"""
    xs: list[float] = []
    ys: list[float] = []
    for raw_ln in text.splitlines():
        ln = raw_ln.strip()
        if not ln or ln.startswith(("#", "%", "//", ";")):
            continue
        if re.search(r"\b(?:nan|inf)\b", ln, flags=re.IGNORECASE):
            continue
        parts = [p for p in re.split(r"[\s,;]+", ln) if p]
        if len(parts) < 2:
            continue
        try:
            x = float(parts[0])
            y = float(parts[1])
        except ValueError:
            continue
        if np.isfinite(x) and np.isfinite(y):
            xs.append(x)
            ys.append(y)
    if len(xs) < 5:
        raise ValueError("有效 (2θ, 强度) 数据点不足（少于 5 点）。请确认文本包含至少两列数值。")
    xa = np.asarray(xs, dtype=float)
    ya = np.asarray(ys, dtype=float)
    order = np.argsort(xa, kind="mergesort")
    xa, ya = xa[order], ya[order]
    # 合并重复 2θ（取均值）
    ux, inv = np.unique(xa, return_inverse=True)
    if len(ux) < len(xa):
        uy = np.zeros_like(ux)
        cnt = np.zeros_like(ux)
        np.add.at(uy, inv, ya)
        np.add.at(cnt, inv, 1.0)
        xa, ya = ux, uy / cnt
    return xa, ya


def parse_spectrum_file(path: Path | str, options: WaxsOptions | None = None) -> SampleRecord:
    p = Path(path)
    text = _decode_bytes(p.read_bytes())
    x, y = parse_xy_text(text)
    opt = dataclasses.replace(options) if options is not None else WaxsOptions()
    return SampleRecord(
        name=p.stem,
        x=x,
        y=y,
        source=str(p),
        options=opt,
        peaks=make_preset(opt.preset_key),
    )


def parse_pasted_xy(name: str, text: str, options: WaxsOptions | None = None) -> SampleRecord:
    x, y = parse_xy_text(text)
    opt = dataclasses.replace(options) if options is not None else WaxsOptions()
    return SampleRecord(
        name=(name or "").strip() or "manual_waxs",
        x=x,
        y=y,
        source="manual",
        options=opt,
        peaks=make_preset(opt.preset_key),
    )


# ====================================================================== 预处理（裁切 / 基线 / 面积归一化）
def _lower_hull_tangent(x: np.ndarray, y: np.ndarray) -> tuple[np.ndarray, list[tuple[float, float]]]:
    """在窗口 [x[0], x[-1]] 内求使 y - L(x) >= 0 且 ∫L(x)dx 最大的下凸包切线。"""
    n = len(x)
    # Andrew's monotone chain lower hull
    hull: list[int] = []
    for i in range(n):
        while len(hull) >= 2:
            i1, i2 = hull[-2], hull[-1]
            cross = (x[i2] - x[i1]) * (y[i] - y[i1]) - (y[i2] - y[i1]) * (x[i] - x[i1])
            if cross <= 0:
                hull.pop()
            else:
                break
        hull.append(i)
    if len(hull) < 2:
        line = np.full_like(x, float(np.min(y)))
        return line, [(float(x[0]), float(line[0])), (float(x[-1]), float(line[-1]))]

    x_mid = 0.5 * (x[0] + x[-1])
    best_seg = (hull[0], hull[-1])
    for k in range(len(hull) - 1):
        a, b = hull[k], hull[k + 1]
        if x[a] <= x_mid <= x[b]:
            best_seg = (a, b)
            break
    i1, i2 = best_seg
    if x[i2] == x[i1]:
        line = np.full_like(x, float(min(y[i1], y[i2])))
    else:
        slope = (y[i2] - y[i1]) / (x[i2] - x[i1])
        line = y[i1] + slope * (x - x[i1])
    anchors = [(float(x[i1]), float(y[i1])), (float(x[i2]), float(y[i2]))]
    return line, anchors


def parse_anchor_list(text: str) -> list[float]:
    vals = []
    for tok in re.split(r"[\s,;，；]+", str(text).strip()):
        if not tok:
            continue
        try:
            v = float(tok)
            if np.isfinite(v):
                vals.append(v)
        except ValueError:
            continue
    return sorted(set(vals))


def preprocess_waxs(x_raw: np.ndarray, y_raw: np.ndarray, opt: WaxsOptions) -> PreprocessResult:
    if len(x_raw) < 5:
        raise ValueError("原始数据点不足。")
    if opt.crop_max <= opt.crop_min:
        raise ValueError("裁切上限必须大于下限。")
    m = (x_raw >= opt.crop_min) & (x_raw <= opt.crop_max)
    x_crop = x_raw[m]
    y_crop_raw = y_raw[m]
    if len(x_crop) < 8:
        raise ValueError(f"裁切区间 [{opt.crop_min:g}°, {opt.crop_max:g}°] 内数据点不足（仅 {len(x_crop)} 点）。")

    warns: list[str] = []
    anchors_used: list[tuple[float, float]] = []
    mode = opt.baseline_mode if opt.baseline_mode in BASELINE_MODES else "linear_tangent"
    base_full = np.zeros_like(x_raw)

    if mode == "linear_tangent":
        baseline, anchors_used = _lower_hull_tangent(x_crop, y_crop_raw)
        if len(anchors_used) == 2 and x_crop[-1] > x_crop[0]:
            (x1, y1), (x2, y2) = anchors_used
            if x2 != x1:
                base_full = y1 + (y2 - y1) * (x_raw - x1) / (x2 - x1)
            else:
                base_full = np.full_like(x_raw, y1)
    elif mode == "linear_endpoints":
        x1, y1 = float(x_crop[0]), float(y_crop_raw[0])
        x2, y2 = float(x_crop[-1]), float(y_crop_raw[-1])
        anchors_used = [(x1, y1), (x2, y2)]
        slope = (y2 - y1) / (x2 - x1)
        baseline = y1 + slope * (x_crop - x1)
        base_full = y1 + slope * (x_raw - x1)
    elif mode == "wide_spline":
        req = parse_anchor_list(opt.wide_anchors)
        valid_anchors: list[tuple[float, float]] = []
        for a in req:
            win = (x_raw >= a - 0.35) & (x_raw <= a + 0.35)
            if np.any(win):
                idx_min = int(np.argmin(y_raw[win]))
                xw = float(x_raw[win][idx_min])
                yw = float(y_raw[win][idx_min])
                valid_anchors.append((xw, yw))
        if len(valid_anchors) < 2:
            warns.append("宽谱锚点落在数据范围外的过多，已自动退回贴底直线 Linear 基线。")
            baseline, anchors_used = _lower_hull_tangent(x_crop, y_crop_raw)
            if len(anchors_used) == 2 and anchors_used[1][0] != anchors_used[0][0]:
                (x1, y1), (x2, y2) = anchors_used
                base_full = y1 + (y2 - y1) * (x_raw - x1) / (x2 - x1)
        else:
            valid_anchors.sort(key=lambda t: t[0])
            ax = np.array([t[0] for t in valid_anchors])
            ay = np.array([t[1] for t in valid_anchors])
            ux, uidx = np.unique(ax, return_index=True)
            uy = ay[uidx]
            if len(ux) == 1:
                base_full = np.full_like(x_raw, float(uy[0]))
            elif len(ux) == 2:
                slope = (uy[1] - uy[0]) / (ux[1] - ux[0])
                base_full = uy[0] + slope * (x_raw - ux[0])
            else:
                # 使用保形三次插值 PCHIP，防止普通 B-Spline 在短区间向上拱起吞峰
                interp = PchipInterpolator(ux, uy, extrapolate=True)
                base_full = interp(x_raw)
            baseline = base_full[m]
            anchors_used = [(float(a), float(b)) for a, b in zip(ux, uy)]
    else:
        baseline = np.zeros_like(x_crop)
        base_full = np.zeros_like(x_raw)

    y_sub = y_crop_raw - baseline
    if opt.clamp_neg:
        y_sub = np.maximum(y_sub, 0.0)
    else:
        y_peak = float(np.max(y_sub))
        y_min = float(np.min(y_sub))
        if y_peak > 0 and y_min < -0.01 * y_peak:
            warns.append(f"扣基线后出现明显负值（最小值 {y_min:.4g}，约为峰高 {100.0 * y_min / y_peak:.1f}%），建议改用「贴底直线 Linear」。")

    area_tot = float(np.trapezoid(y_sub, x_crop))
    if not np.isfinite(area_tot) or area_tot <= 0:
        raise ValueError(f"扣基线后积分总面积非正（A_tot={area_tot:.4g}），请检查裁切区间与基线模式。")
    y_norm = y_sub / area_tot
    return PreprocessResult(
        x_raw=x_raw, y_raw=y_raw, base_full=base_full,
        x_crop=x_crop, y_crop_raw=y_crop_raw, baseline=baseline, y_sub=y_sub,
        area_before_norm=area_tot, y_norm=y_norm,
        mode=mode, anchors_used=anchors_used, warnings=warns,
    )


# ====================================================================== 峰函数与解析面积
def eval_peak(x: np.ndarray, func: str, h: float, xc: float, fwhm: float, m: float = 2.0) -> np.ndarray:
    """计算子峰强度（宽度参数 fwhm 统一为真实 FWHM (°)，基线偏置 y0 = 0）。"""
    fwhm = max(float(fwhm), 1e-6)
    u = (x - xc) / fwhm
    if func == "gauss":
        return h * np.exp(-4.0 * np.log(2.0) * u * u)
    if func == "pearson7":
        m_safe = max(float(m), 0.51)
        alpha = 2.0 ** (1.0 / m_safe) - 1.0
        return h * np.power(1.0 + 4.0 * alpha * u * u, -m_safe)
    if func == "pvoigt":
        eta = float(np.clip(m, 0.0, 1.0))
        lor = 1.0 / (1.0 + 4.0 * u * u)
        gau = np.exp(-4.0 * np.log(2.0) * u * u)
        return h * (eta * lor + (1.0 - eta) * gau)
    raise ValueError(f"未知峰型：{func}")


def analytic_area(func: str, h: float, fwhm: float, m: float = 2.0) -> float:
    """(-∞, +∞) 解析积分面积。"""
    fwhm = max(float(fwhm), 1e-6)
    if func == "gauss":
        return float(h * fwhm * np.sqrt(np.pi / (4.0 * np.log(2.0))))
    if func == "pearson7":
        m_safe = max(float(m), 0.51)
        alpha = 2.0 ** (1.0 / m_safe) - 1.0
        log_ratio = float(gammaln(m_safe - 0.5) - gammaln(m_safe))
        return float(h * fwhm * np.sqrt(np.pi) * np.exp(log_ratio) / (2.0 * np.sqrt(alpha)))
    if func == "pvoigt":
        eta = float(np.clip(m, 0.0, 1.0))
        a_lor = np.pi / 2.0
        a_gau = np.sqrt(np.pi / (4.0 * np.log(2.0)))
        return float(h * fwhm * (eta * a_lor + (1.0 - eta) * a_gau))
    raise ValueError(f"未知峰型：{func}")


def calc_scherrer(
    xc_deg: float,
    fwhm_obs_deg: float,
    k: float = DEFAULT_K,
    wavelength_nm: float = DEFAULT_LAMBDA_NM,
    use_inst: bool = False,
    b_inst_deg: float = 0.0,
    inst_mode: str = "gaussian",
) -> tuple[float, float, str]:
    """计算 Scherrer 晶粒尺寸 D (nm)。返回 (fwhm_corr_deg, D_nm, note)。"""
    if not (np.isfinite(xc_deg) and np.isfinite(fwhm_obs_deg) and fwhm_obs_deg > 0):
        return float("nan"), float("nan"), "FWHM无效"
    if use_inst and b_inst_deg > 0:
        if fwhm_obs_deg <= b_inst_deg:
            return float("nan"), float("nan"), "FWHM≤仪器展宽"
        if inst_mode == "lorentzian":
            fwhm_corr = fwhm_obs_deg - b_inst_deg
        else:
            fwhm_corr = float(np.sqrt(fwhm_obs_deg ** 2 - b_inst_deg ** 2))
        note = "已扣仪器展宽"
    else:
        fwhm_corr = float(fwhm_obs_deg)
        note = ""
    theta = np.deg2rad(xc_deg / 2.0)
    b_rad = np.deg2rad(fwhm_corr)
    denom = b_rad * np.cos(theta)
    if denom <= 0:
        return fwhm_corr, float("nan"), "角度无效"
    d_nm = float(k * wavelength_nm / denom)
    return fwhm_corr, d_nm, note


# ====================================================================== 两步有界分峰拟合
def _sanitize_peak(p: PeakSpec) -> PeakSpec:
    p = p.copy()
    p.xc_min = float(min(p.xc_min, p.xc_max))
    p.xc_max = float(max(p.xc_min, p.xc_max))
    p.xc = float(np.clip(p.xc, p.xc_min, p.xc_max))
    p.fwhm_min = max(0.05, float(min(p.fwhm_min, p.fwhm_max)))
    p.fwhm_max = max(p.fwhm_min, float(max(p.fwhm_min, p.fwhm_max)))
    p.fwhm = float(np.clip(p.fwhm, p.fwhm_min, p.fwhm_max))
    if p.func == "pvoigt":
        p.m_min = float(np.clip(min(p.m_min, p.m_max), 0.0, 1.0))
        p.m_max = float(np.clip(max(p.m_min, p.m_max), 0.0, 1.0))
        p.m = float(np.clip(p.m, p.m_min, p.m_max))
    else:
        p.m_min = max(0.55, float(min(p.m_min, p.m_max)))
        p.m_max = max(p.m_min, float(max(p.m_min, p.m_max)))
        p.m = float(np.clip(p.m, p.m_min, p.m_max))
    return p


def _calc_dependencies(jac: np.ndarray | None) -> np.ndarray:
    if jac is None or jac.size == 0:
        return np.array([])
    n_p = jac.shape[1]
    if n_p == 1:
        return np.array([0.0])
    norms = np.linalg.norm(jac, axis=0)
    norms = np.where(norms > 1e-15, norms, 1.0)
    Jn = jac / norms
    G = Jn.T @ Jn
    try:
        C = np.linalg.pinv(G)
        diag_prod = np.diag(C) * np.diag(G)
        deps = 1.0 - 1.0 / np.maximum(diag_prod, 1.0)
        return np.clip(deps, 0.0, 0.999999)
    except np.linalg.LinAlgError:
        return np.full(n_p, float("nan"))


def fit_waxs_peaks(
    rec: SampleRecord,
    opt: WaxsOptions | None = None,
    peaks: list[PeakSpec] | None = None,
) -> FitResult:
    opt = dataclasses.replace(opt if opt is not None else rec.options)
    all_peaks = peaks if peaks is not None else rec.peaks
    active = [_sanitize_peak(p) for p in all_peaks if p.enabled]
    if not active:
        raise ValueError("至少需要启用 1 个子峰才能执行分峰拟合。")

    prep = preprocess_waxs(rec.x, rec.y, opt)
    x = prep.x_crop
    y = prep.y_norm
    n_pts = len(x)
    k_peaks = len(active)
    y_max = float(max(np.max(y), 1e-6))
    h_upper = 5.0 * y_max

    # 使用 NNLS 为所有启用峰（或 h_init<=0 的峰）估算可靠初始峰高
    basis = np.column_stack([eval_peak(x, p.func, 1.0, p.xc, p.fwhm, p.m) for p in active])
    h_nnls, _ = nnls(basis, np.maximum(y, 0.0))
    cur_params: list[dict] = []
    for idx, p in enumerate(active):
        h0 = float(p.h_init) if (p.h_init > 0 and p.h_init <= h_upper) else float(max(h_nnls[idx], 1e-4 * y_max))
        h0 = float(np.clip(h0, 0.0, h_upper))
        cur_params.append({"h": h0, "xc": p.xc, "fwhm": p.fwhm, "m": p.m})

    def run_stage(release_xc: bool, release_m: bool):
        names: list[tuple[int, str]] = []
        p0, lb, ub = [], [], []
        for idx, p in enumerate(active):
            cp = cur_params[idx]
            # 峰高永远参与拟合
            names.append((idx, "h"))
            p0.append(float(np.clip(cp["h"], 0.0, h_upper)))
            lb.append(0.0)
            ub.append(h_upper)
            if not p.fix_fwhm and p.fwhm_max > p.fwhm_min:
                names.append((idx, "fwhm"))
                p0.append(float(np.clip(cp["fwhm"], p.fwhm_min, p.fwhm_max)))
                lb.append(p.fwhm_min)
                ub.append(p.fwhm_max)
            if release_xc and (not p.fix_xc) and p.xc_max > p.xc_min:
                names.append((idx, "xc"))
                p0.append(float(np.clip(cp["xc"], p.xc_min, p.xc_max)))
                lb.append(p.xc_min)
                ub.append(p.xc_max)
            if release_m and p.func != "gauss" and (not p.fix_m) and p.m_max > p.m_min:
                names.append((idx, "m"))
                p0.append(float(np.clip(cp["m"], p.m_min, p.m_max)))
                lb.append(p.m_min)
                ub.append(p.m_max)
        if not names:
            return None, [], 0

        def residual(theta: np.ndarray) -> np.ndarray:
            tmp = [dict(c) for c in cur_params]
            for val, (i_pk, key) in zip(theta, names):
                tmp[i_pk][key] = float(val)
            pred = np.zeros_like(x)
            for i_pk, p in enumerate(active):
                c = tmp[i_pk]
                pred += eval_peak(x, p.func, c["h"], c["xc"], c["fwhm"], c["m"])
            return pred - y

        sol = least_squares(
            residual,
            np.asarray(p0, dtype=float),
            bounds=(np.asarray(lb, dtype=float), np.asarray(ub, dtype=float)),
            method="trf",
            ftol=1e-10,
            xtol=1e-10,
            gtol=1e-10,
            max_nfev=3000,
        )
        for val, (i_pk, key) in zip(sol.x, names):
            cur_params[i_pk][key] = float(val)
        return sol, names, int(sol.nfev)

    total_nfev = 0
    if opt.two_step:
        _, _, n1 = run_stage(release_xc=False, release_m=False)
        total_nfev += n1
    sol, free_names, n2 = run_stage(release_xc=True, release_m=True)
    total_nfev += n2

    deps = _calc_dependencies(sol.jac if sol is not None else None)
    dep_by_peak: dict[int, list[float]] = {i: [] for i in range(k_peaks)}
    for (i_pk, _key), dv in zip(free_names, deps):
        if np.isfinite(dv):
            dep_by_peak[i_pk].append(float(dv))

    # 生成细网格用于窗口积分面积
    x_fine = np.linspace(float(x[0]), float(x[-1]), 2001)
    y_fit = np.zeros_like(x)
    y_cr = np.zeros_like(x)
    raw_items: list[dict] = []
    warns = list(prep.warnings)

    area_scale = prep.area_before_norm
    tol = 1e-4

    for idx, p in enumerate(active):
        c = cur_params[idx]
        curve = eval_peak(x, p.func, c["h"], c["xc"], c["fwhm"], c["m"])
        y_fit += curve
        if p.phase != "Amorphous":
            y_cr += curve
        a_inf = analytic_area(p.func, c["h"], c["fwhm"], c["m"])
        a_win = float(np.trapezoid(eval_peak(x_fine, p.func, c["h"], c["xc"], c["fwhm"], c["m"]), x_fine))
        a_used = a_win if opt.area_mode == "window" else a_inf

        hits: list[str] = []
        hit_fwhm = False
        if (not p.fix_xc) and p.xc_max > p.xc_min:
            if c["xc"] <= p.xc_min + tol:
                hits.append("中心↓")
            elif c["xc"] >= p.xc_max - tol:
                hits.append("中心↑")
        if (not p.fix_fwhm) and p.fwhm_max > p.fwhm_min:
            if c["fwhm"] <= p.fwhm_min + tol:
                hits.append("FWHM↓")
                hit_fwhm = True
            elif c["fwhm"] >= p.fwhm_max - tol:
                hits.append("FWHM↑")
                hit_fwhm = True
        if p.func != "gauss" and (not p.fix_m) and p.m_max > p.m_min:
            if c["m"] <= p.m_min + tol:
                hits.append("m↓")
            elif c["m"] >= p.m_max - tol:
                hits.append("m↑")

        if p.phase != "Amorphous":
            fwhm_corr, d_nm, s_note = calc_scherrer(
                c["xc"], c["fwhm"],
                k=opt.scherrer_k, wavelength_nm=opt.wavelength_nm,
                use_inst=opt.use_inst_broadening, b_inst_deg=opt.b_inst_deg, inst_mode=opt.inst_mode,
            )
            if hit_fwhm:
                s_note = (s_note + "；" if s_note else "") + "FWHM触及边界*"
        else:
            fwhm_corr, d_nm, s_note = float("nan"), float("nan"), ""

        w_origin = (c["fwhm"] / np.sqrt(4.0 * np.log(2.0))) if p.func == "gauss" else c["fwhm"]
        max_dep = max(dep_by_peak[idx]) if dep_by_peak[idx] else 0.0
        raw_items.append({
            "spec": p, "c": c, "curve": curve,
            "a_inf": a_inf, "a_win": a_win, "a_used": a_used,
            "hits": hits, "hit_fwhm": hit_fwhm,
            "fwhm_corr": fwhm_corr, "d_nm": d_nm, "s_note": s_note,
            "w_origin": float(w_origin), "max_dep": float(max_dep),
        })

    a_am = sum(it["a_used"] for it in raw_items if it["spec"].phase == "Amorphous")
    a_cr = sum(it["a_used"] for it in raw_items if it["spec"].phase != "Amorphous")
    a_sum = a_am + a_cr

    phase_area = {ph: 0.0 for ph in PHASE_LIST}
    items: list[PeakFitItem] = []
    for idx, it in enumerate(raw_items):
        p = it["spec"]
        c = it["c"]
        phase_area[p.phase] = phase_area.get(p.phase, 0.0) + it["a_used"]
        pct = (100.0 * it["a_used"] / a_sum) if a_sum > 0 else float("nan")
        in_cr_pct = (100.0 * it["a_used"] / a_cr) if (p.phase != "Amorphous" and a_cr > 0) else float("nan")
        items.append(PeakFitItem(
            index=idx + 1, name=p.name, phase=p.phase, func=p.func,
            xc=c["xc"], fix_xc=p.fix_xc, xc_min=p.xc_min, xc_max=p.xc_max,
            fwhm_obs=c["fwhm"], fwhm_corr=it["fwhm_corr"], w_origin_2sigma=it["w_origin"],
            fix_fwhm=p.fix_fwhm, fwhm_min=p.fwhm_min, fwhm_max=p.fwhm_max,
            m=c["m"], fix_m=p.fix_m,
            h_norm=c["h"], h_raw=c["h"] * area_scale,
            area_analytic_norm=it["a_inf"], area_analytic_raw=it["a_inf"] * area_scale,
            area_window_norm=it["a_win"], area_window_raw=it["a_win"] * area_scale,
            area_used_norm=it["a_used"], area_pct=pct, area_in_cr_pct=in_cr_pct,
            d_scherrer_nm=it["d_nm"], scherrer_note=it["s_note"],
            hit_bounds=it["hits"], hit_fwhm_bound=it["hit_fwhm"],
            max_dependency=it["max_dep"],
            curve_norm=it["curve"], curve_raw=it["curve"] * area_scale,
        ))
        if it["hits"]:
            warns.append(f"{p.name} 触及约束边界（{', '.join(it['hits'])}）")

    resid = y_fit - y
    ss_res = float(np.sum(resid ** 2))
    ss_tot = float(np.sum((y - np.mean(y)) ** 2))
    r2 = 1.0 - ss_res / ss_tot if ss_tot > 0 else float("nan")
    n_free = len(free_names)
    adj_r2 = 1.0 - (1.0 - r2) * (n_pts - 1) / max(n_pts - n_free - 1, 1) if np.isfinite(r2) else float("nan")
    rmse_norm = float(np.sqrt(np.mean(resid ** 2)))
    rmse_raw = rmse_norm * area_scale
    max_dep_all = float(max(deps)) if len(deps) and np.any(np.isfinite(deps)) else 0.0
    if max_dep_all > 0.99:
        warns.append(f"最大参数相关性 Dependency={max_dep_all:.4f} (>0.99)，建议固定 m 或收紧重叠峰范围。")

    chi_v = (100.0 * a_cr / a_sum) if a_sum > 0 else float("nan")
    am_pct = (100.0 * a_am / a_sum) if a_sum > 0 else float("nan")
    phase_total_pct = {ph: (100.0 * phase_area.get(ph, 0.0) / a_sum if a_sum > 0 else float("nan")) for ph in PHASE_LIST}
    phase_in_cr_pct = {ph: (100.0 * phase_area.get(ph, 0.0) / a_cr if a_cr > 0 else float("nan")) for ph in ("α", "β", "γ")}

    ok = bool(sol.success) if sol is not None else True
    msg = sol.message if sol is not None else "所有参数已固定，仅完成面积与尺寸评估。"
    return FitResult(
        ok=ok, message=msg, prep=prep, options=opt, peaks=items,
        y_fit_norm=y_fit, resid_norm=resid, y_cr_norm=y_cr,
        y_fit_raw=y_fit * area_scale, resid_raw=resid * area_scale,
        r2=r2, adj_r2=adj_r2, rmse_norm=rmse_norm, rmse_raw=rmse_raw,
        area_am_used=a_am, area_cr_used=a_cr,
        chi_v_pct=chi_v, amorphous_pct=am_pct,
        phase_total_pct=phase_total_pct, phase_in_cr_pct=phase_in_cr_pct,
        max_dependency=max_dep_all, warnings=warns,
        n_free_params=n_free, nfev=total_nfev,
    )


def scan_pearson_m(rec: SampleRecord, m_values=(1.0, 2.0, 4.0, 10.0)) -> list[dict]:
    """对 Pearson VII 指数 m 做敏感性检验（对应指南表 7）。"""
    out = []
    for mv in m_values:
        pks = []
        for p in rec.peaks:
            pc = p.copy()
            if pc.enabled and pc.phase != "Amorphous":
                pc.func = "pearson7"
                pc.m = float(mv)
                pc.fix_m = True
            pks.append(pc)
        res = fit_waxs_peaks(rec, rec.options, pks)
        beta_d = next((pk.d_scherrer_nm for pk in res.peaks if pk.phase == "β" and np.isfinite(pk.d_scherrer_nm)), float("nan"))
        gamma_d = next((pk.d_scherrer_nm for pk in res.peaks if pk.phase == "γ" and "110" in pk.name and np.isfinite(pk.d_scherrer_nm)), float("nan"))
        out.append({
            "m": float(mv),
            "chi_v_pct": res.chi_v_pct,
            "amorphous_pct": res.amorphous_pct,
            "alpha_pct": res.phase_in_cr_pct.get("α", float("nan")),
            "beta_pct": res.phase_in_cr_pct.get("β", float("nan")),
            "gamma_pct": res.phase_in_cr_pct.get("γ", float("nan")),
            "beta_d_nm": beta_d,
            "gamma_d_nm": gamma_d,
            "r2": res.r2,
            "rmse_norm": res.rmse_norm,
            "warnings": "；".join(res.warnings),
        })
    return out


# ====================================================================== 导出（5 工作表 Excel + 批量汇总 + CSV）
def _safe_name(s: str) -> str:
    return re.sub(r"[^\w\u4e00-\u9fff()+-]+", "_", s).strip("_")[:24] or "peak"


def _clean_row(row: Iterable):
    return [None if (isinstance(v, (float, np.floating)) and not np.isfinite(v)) else (float(v) if isinstance(v, np.floating) else v) for v in row]


def write_csv(path: Path | str, header: list[str], rows: list[list]):
    with open(path, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f)
        w.writerow(header)
        for r in rows:
            w.writerow(["" if (isinstance(v, (float, np.floating)) and not np.isfinite(v)) else v for v in r])


def write_waxs_report_xlsx(path: Path | str, rec: SampleRecord, res: FitResult):
    """导出一站式 5 工作表 Excel 报告：
      1. 定量汇总与分峰参数
      2. 原始数据
      3. 裁切与扣基线数据
      4. 面积归一化数据
      5. 分峰拟合逐点数据（含总拟合、残差及每个子峰各自归一化与原始标度曲线）
    """
    from openpyxl import Workbook
    from openpyxl.styles import Font, PatternFill

    wb = Workbook()
    opt = res.options
    prep = res.prep

    hdr_fill = PatternFill(start_color="1D4658", end_color="1D4658", fill_type="solid")
    hdr_font = Font(color="FFFFFF", bold=True)
    sec_fill = PatternFill(start_color="E8F1F5", end_color="E8F1F5", fill_type="solid")
    sec_font = Font(color="1D4658", bold=True)

    # ---- Sheet 1: 定量汇总与分峰参数
    ws1 = wb.active
    ws1.title = "定量汇总与分峰参数"
    ws1.append(["项目", "数值 / 设置", "说明 / 单位"])
    for c in ws1[1]:
        c.fill, c.font = hdr_fill, hdr_font

    meta_rows = [
        ["样品名称", rec.name, ""],
        ["源文件", rec.source, ""],
        ["裁切区间 2θ", f"{opt.crop_min:g} – {opt.crop_max:g}", "度 (°)"],
        ["基线扣除模式", BASELINE_MODES.get(opt.baseline_mode, opt.baseline_mode), ""],
        ["宽谱样条锚点", opt.wide_anchors if opt.baseline_mode == "wide_spline" else "—", "度 (°)"],
        ["归一化前总面积 A_tot", prep.area_before_norm, "原始强度 × 度"],
        ["面积统计口径", AREA_MODES.get(opt.area_mode, opt.area_mode), ""],
        ["两步分步收敛", "是" if opt.two_step else "否", "先固定 xc/m，再放开收敛"],
        ["Scherrer 形状因子 K", opt.scherrer_k, "默认 0.9"],
        ["X 射线波长 λ", opt.wavelength_nm, "nm（Cu Kα = 0.154189）"],
        ["是否扣除仪器展宽", "是" if opt.use_inst_broadening else "否（默认关闭）", ""],
        ["仪器展宽 B_inst", opt.b_inst_deg if opt.use_inst_broadening else 0.0, f"° ({INST_MODES.get(opt.inst_mode, opt.inst_mode)})"],
        ["拟合 R² / Adj R²", f"{res.r2:.6f} / {res.adj_r2:.6f}", ""],
        ["残差 RMSE (归一化 / 原始)", f"{res.rmse_norm:.6f} / {res.rmse_raw:.4f}", ""],
        ["最大参数相关性 Dependency", res.max_dependency, ">0.99 提示共线性较强"],
        ["总体积结晶度 χ_v (%)", res.chi_v_pct, "ΣA_cr / (ΣA_cr + A_am) × 100%"],
        ["非晶相含量 (%)", res.amorphous_pct, "A_am / (ΣA_cr + A_am) × 100%"],
        ["α 相含量 F(α) — 晶区内 (%)", res.phase_in_cr_pct.get("α", float("nan")), f"不含非晶相 (ΣA_α / ΣA_cr)；占全谱: {res.phase_total_pct.get('α', 0.0):.2f}%"],
        ["β 相含量 F(β) — 晶区内 (%)", res.phase_in_cr_pct.get("β", float("nan")), f"不含非晶相 (ΣA_β / ΣA_cr)；占全谱: {res.phase_total_pct.get('β', 0.0):.2f}%"],
        ["γ 相含量 F(γ) — 晶区内 (%)", res.phase_in_cr_pct.get("γ", float("nan")), f"不含非晶相 (ΣA_γ / ΣA_cr)；占全谱: {res.phase_total_pct.get('γ', 0.0):.2f}%"],
        ["诊断提醒", "；".join(res.warnings) if res.warnings else "无异常", ""],
    ]
    for r in meta_rows:
        ws1.append(_clean_row(r))

    ws1.append([])
    title_row_idx = ws1.max_row + 1
    ws1.append(["分峰拟合参数、面积占比与 Scherrer 尺寸明细"])
    ws1.cell(title_row_idx, 1).fill = sec_fill
    ws1.cell(title_row_idx, 1).font = sec_font

    pk_hdr = [
        "峰序", "峰名称", "相归属", "峰型",
        "中心2θ_deg", "中心固定", "中心范围",
        "FWHM_obs_deg", "FWHM_corr_deg", "Origin宽度w_2sigma_deg", "FWHM范围",
        "形指数m_或_eta", "峰高H_norm", "峰高H_raw",
        "解析面积_norm", "解析面积_raw", "窗口面积_norm", "窗口面积_raw",
        "晶区内占比_pct", "占全谱面积_pct", "Scherrer尺寸D_nm", "触及边界", "最大相关性Dependency", "备注",
    ]
    ws1.append(pk_hdr)
    for c in ws1[ws1.max_row]:
        c.fill, c.font = hdr_fill, hdr_font

    for pk in res.peaks:
        ws1.append(_clean_row([
            pk.index, pk.name, pk.phase, FUNC_LABELS.get(pk.func, pk.func),
            pk.xc, "是" if pk.fix_xc else "否", f"[{pk.xc_min:g}, {pk.xc_max:g}]",
            pk.fwhm_obs, pk.fwhm_corr, pk.w_origin_2sigma, f"[{pk.fwhm_min:g}, {pk.fwhm_max:g}]",
            pk.m if pk.func != "gauss" else None, pk.h_norm, pk.h_raw,
            pk.area_analytic_norm, pk.area_analytic_raw, pk.area_window_norm, pk.area_window_raw,
            pk.area_in_cr_pct, pk.area_pct, pk.d_scherrer_nm,
            ", ".join(pk.hit_bounds) if pk.hit_bounds else "",
            pk.max_dependency, pk.scherrer_note,
        ]))

    # ---- Sheet 2: 原始数据
    ws2 = wb.create_sheet("原始数据")
    ws2.append(["序号", "TwoTheta_raw_deg", "Intensity_raw"])
    for c in ws2[1]:
        c.fill, c.font = hdr_fill, hdr_font
    for i, (xv, yv) in enumerate(zip(prep.x_raw, prep.y_raw), 1):
        ws2.append(_clean_row([i, xv, yv]))

    # ---- Sheet 3: 裁切与扣基线数据
    ws3 = wb.create_sheet("裁切与扣基线数据")
    ws3.append(["序号", "TwoTheta_crop_deg", "Intensity_crop_raw", "Baseline", "Intensity_subtracted"])
    for c in ws3[1]:
        c.fill, c.font = hdr_fill, hdr_font
    for i, (xv, yc, bl, ys) in enumerate(zip(prep.x_crop, prep.y_crop_raw, prep.baseline, prep.y_sub), 1):
        ws3.append(_clean_row([i, xv, yc, bl, ys]))

    # ---- Sheet 4: 面积归一化数据
    ws4 = wb.create_sheet("面积归一化数据")
    ws4.append(["序号", "TwoTheta_crop_deg", "Intensity_subtracted", "Area_Before_Norm", "Intensity_area_normalized"])
    for c in ws4[1]:
        c.fill, c.font = hdr_fill, hdr_font
    for i, (xv, ys, yn) in enumerate(zip(prep.x_crop, prep.y_sub, prep.y_norm), 1):
        ws4.append(_clean_row([i, xv, ys, prep.area_before_norm, yn]))

    # ---- Sheet 5: 分峰拟合逐点数据
    ws5 = wb.create_sheet("分峰拟合逐点数据")
    pk_norm_cols = [f"P{pk.index}_{_safe_name(pk.name)}_norm" for pk in res.peaks]
    pk_raw_cols = [f"P{pk.index}_{_safe_name(pk.name)}_raw" for pk in res.peaks]
    ws5.append(
        ["TwoTheta_crop_deg", "Intensity_norm_meas", "Intensity_norm_fit_total", "Residual_norm", "Crystalline_Sum_norm"]
        + pk_norm_cols
        + ["Intensity_raw_sub_meas", "Intensity_raw_fit_total", "Residual_raw"]
        + pk_raw_cols
    )
    for c in ws5[1]:
        c.fill, c.font = hdr_fill, hdr_font
    for i in range(len(prep.x_crop)):
        row_vals = [
            prep.x_crop[i], prep.y_norm[i], res.y_fit_norm[i], res.resid_norm[i], res.y_cr_norm[i],
        ]
        row_vals.extend(pk.curve_norm[i] for pk in res.peaks)
        row_vals.extend([prep.y_sub[i], res.y_fit_raw[i], res.resid_raw[i]])
        row_vals.extend(pk.curve_raw[i] for pk in res.peaks)
        ws5.append(_clean_row(row_vals))

    wb.save(path)


def write_batch_summary_xlsx(path: Path | str, items: list[tuple[SampleRecord, FitResult | None]]):
    from openpyxl import Workbook
    from openpyxl.styles import Font, PatternFill

    wb = Workbook()
    ws = wb.active
    ws.title = "多样品对比汇总"
    hdr = [
        "序号", "样品名", "裁切区间", "基线模式", "面积口径", "扣仪器展宽", "B_inst_deg",
        "R2", "RMSE_norm", "体积结晶度_chi_v_pct", "非晶相_pct",
        "F_alpha_晶内_pct", "F_beta_晶内_pct", "F_gamma_晶内_pct",
        "alpha_占全谱_pct", "beta_占全谱_pct", "gamma_占全谱_pct",
        "beta主峰中心_deg", "beta尺寸D_nm", "gamma主峰中心_deg", "gamma尺寸D_nm",
        "诊断与边界提醒",
    ]
    ws.append(hdr)
    fill = PatternFill(start_color="1D4658", end_color="1D4658", fill_type="solid")
    font = Font(color="FFFFFF", bold=True)
    for c in ws[1]:
        c.fill, c.font = fill, font

    for idx, (rec, res) in enumerate(items, 1):
        if res is None:
            ws.append([idx, rec.name, f"{rec.options.crop_min:g}-{rec.options.crop_max:g}", "", "", "", "", None, None, None, None, None, None, None, None, None, None, None, None, None, None, "尚未拟合"])
            continue
        opt = res.options
        bp = next((pk for pk in res.peaks if pk.phase == "β"), None)
        gp = max((pk for pk in res.peaks if pk.phase == "γ"), key=lambda z: z.area_used_norm, default=None)
        ws.append(_clean_row([
            idx, rec.name, f"{opt.crop_min:g}-{opt.crop_max:g}",
            BASELINE_MODES.get(opt.baseline_mode, opt.baseline_mode),
            AREA_MODES.get(opt.area_mode, opt.area_mode),
            "是" if opt.use_inst_broadening else "否",
            opt.b_inst_deg if opt.use_inst_broadening else 0.0,
            res.r2, res.rmse_norm, res.chi_v_pct, res.amorphous_pct,
            res.phase_in_cr_pct.get("α", float("nan")), res.phase_in_cr_pct.get("β", float("nan")), res.phase_in_cr_pct.get("γ", float("nan")),
            res.phase_total_pct.get("α", 0.0), res.phase_total_pct.get("β", 0.0), res.phase_total_pct.get("γ", 0.0),
            bp.xc if bp else float("nan"), bp.d_scherrer_nm if bp else float("nan"),
            gp.xc if gp else float("nan"), gp.d_scherrer_nm if gp else float("nan"),
            "；".join(res.warnings) if res.warnings else "无异常",
        ]))
    wb.save(path)
