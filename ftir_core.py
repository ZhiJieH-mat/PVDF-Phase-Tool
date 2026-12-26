"""PVDF 透射红外（Transmission FTIR）晶相分析核心引擎（无 GUI 依赖）

功能：
  1. 多格式读取：原生 Bruker OPUS 二进制（.0/.1/.2 等，魔数 \\x0a\\x0a\\xfe\\xfe）、
     ASCII 文本谱（.dpt/.csv/.txt/.xy/.dat/.asc）及 Excel（.xlsx）。
  2. 预处理与质检：自动/手动 T% → A 转换、指纹区与 1150–1250 cm⁻¹ 吸光度饱和检测、
     Savitzky-Golay 平滑、局部线性基线与全局稀疏 ALS 基线。
  3. 三步定性诊断与避坑决策树（基于 ftir_peak_db.json）：
     - 本体校验（881/1071/1176/1401 cm⁻¹）
     - 专属峰检测（含 614 cm⁻¹ 有序 γ 相警示、600 cm⁻¹ 非晶警示、1275 cm⁻¹ 肩峰陷阱）
     - 840*/510* 归属反推
  4. 四模式定量引擎：
     - 模式 1：Cai (2017) 快速相对定量法（763/840* + P2VHR）
     - 模式 2：1140–1320 cm⁻¹ 约束多高斯分峰 + Mireja & Khakhar (2023) 积分系数比值法
     - 模式 3：902.5 cm⁻¹ 非晶肩峰定量（求 t_am、χ_am、χ_c 及全膜绝对相含量）
     - 模式 4：四相纯标准谱 NNLS 全谱拟合（支持屏蔽饱和区与线性基线项）
  5. Excel 导出：单样品 5 表报告与多样品批量对比汇总。
"""
from __future__ import annotations

import json
import math
import os
import re
import shutil
import struct
import sys
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
from scipy import sparse
from scipy.optimize import curve_fit, lsq_linear, nnls
from scipy.signal import find_peaks, savgol_filter
from scipy.sparse.linalg import spsolve

# 默认物理常数（加载 ftir_peak_db.json 后覆盖/对齐）
K_840_STAR = 77000.0
K_763 = 61000.0
C_AM_STAR = 0.02624
K_BAR_AM_740 = 106900.0
K_BAR_AM_902_5 = 352300.0
K_BAR_ALPHA_764 = 729300.0
K_BAR_ALPHA_795 = 180400.0
K_BAR_BETA_1277 = 6697000.0
K_BAR_GAMMA_1234_1250 = 4588000.0

OPUS_MAGIC = b"\n\n\xfe\xfe"

Y_MODES = {
    "auto": "自动识别",
    "absorbance": "吸光度 A",
    "transmittance_pct": "透射率 T%",
    "transmittance_frac": "透射率 T (0–1)",
}

BASELINE_MODES = {
    "local": "局部线性基线",
    "als": "全局 ALS 基线",
}

QUANT_MODES = {
    "auto": "自动推荐",
    "cai2017": "模式 1：Cai 2017 (P2VHR)",
    "deconv2023": "模式 2：局部分峰 2023",
    "amorphous_902": "模式 3：902.5 非晶定量",
    "nnls_pure": "模式 4：四相纯谱 NNLS",
}

ALPHA_PEAK_MODES = {
    "auto": "自动 (763/795)",
    "on": "强制包含",
    "off": "强制排除",
}

AM_MODELS = {
    "3g_881_902": "三峰 (877/881/902.5)",
    "2p_881_902": "双峰 (PV881+G902.5)",
    "pure_am_ref": "纯非晶谱 902.5 自标定",
}

PURE_PHASE_KEYS = ("amorphous", "alpha", "beta", "gamma")
PURE_PHASE_LABELS = {
    "amorphous": "Amorphous 非晶相",
    "alpha": "α 相",
    "beta": "β 相",
    "gamma": "γ 相",
}

_PEAK_DB_CACHE: dict[str, Any] | None = None


def _resource_dir() -> Path:
    if getattr(sys, "frozen", False) and hasattr(sys, "_MEIPASS"):
        return Path(sys._MEIPASS)  # type: ignore[attr-defined]
    return Path(__file__).resolve().parent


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


def load_peak_db(path: Path | str | None = None, force_reload: bool = False) -> dict[str, Any]:
    """加载 PVDF FTIR 特征峰知识库 ftir_peak_db.json。"""
    global _PEAK_DB_CACHE
    global K_840_STAR, K_763, C_AM_STAR
    global K_BAR_AM_740, K_BAR_AM_902_5, K_BAR_ALPHA_764, K_BAR_ALPHA_795
    global K_BAR_BETA_1277, K_BAR_GAMMA_1234_1250

    if _PEAK_DB_CACHE is not None and path is None and not force_reload:
        return _PEAK_DB_CACHE

    candidates = [Path(path)] if path is not None else [
        _resource_dir() / "ftir_peak_db.json",
        Path(__file__).resolve().parent / "ftir_peak_db.json",
        Path(__file__).resolve().parent / "pvdf_peak_db.json",
    ]
    db_path = next((p for p in candidates if p.exists()), None)
    if db_path is None:
        raise FileNotFoundError(f"未找到 FTIR 特征峰知识库 ftir_peak_db.json：{candidates}")

    db = json.loads(db_path.read_text(encoding="utf-8"))
    consts = db.get("metadata", {}).get("constants", {})
    cai = consts.get("Cai_2017_Gregorio_1994", {})
    mir = consts.get("Mireja_Khakhar_2023", {})
    kbar = mir.get("K_bar_cm_per_mol", {})

    K_840_STAR = float(cai.get("K_840_star_cm2_per_mol", K_840_STAR))
    K_763 = float(cai.get("K_763_cm2_per_mol", K_763))
    C_AM_STAR = float(mir.get("C_am_star_mol_per_cm3", C_AM_STAR))
    K_BAR_AM_740 = float(kbar.get("am_740", K_BAR_AM_740))
    K_BAR_AM_902_5 = float(kbar.get("am_902_5", K_BAR_AM_902_5))
    K_BAR_ALPHA_764 = float(kbar.get("alpha_764", K_BAR_ALPHA_764))
    K_BAR_ALPHA_795 = float(kbar.get("alpha_795", K_BAR_ALPHA_795))
    K_BAR_BETA_1277 = float(kbar.get("beta_1277", K_BAR_BETA_1277))
    K_BAR_GAMMA_1234_1250 = float(kbar.get("gamma_1234_1250_combined", K_BAR_GAMMA_1234_1250))

    if path is None:
        _PEAK_DB_CACHE = db
    return db


# 模块导入时尝试同步一次知识库常数
try:
    load_peak_db()
except Exception:
    pass


# ====================================================================== 数据结构
@dataclass
class FtirOptions:
    y_mode: str = "auto"                # auto / absorbance / transmittance_pct / transmittance_frac
    smooth_enabled: bool = True
    smooth_window: int = 9
    smooth_polyorder: int = 3
    baseline_mode: str = "local"        # local / als
    als_lam: float = 1e5
    als_p: float = 0.01
    sat_threshold: float = 2.0
    quant_mode: str = "auto"            # auto / cai2017 / deconv2023 / amorphous_902 / nnls_pure
    alpha_peak_mode: str = "auto"       # auto / on / off
    deconv_beta_double: bool = True     # 模式 2：β 1275 同中心双高斯（窄+宽，Mireja 2023）
    deconv_sub_amorphous: bool = False  # 模式 2 可选：纯非晶谱差谱扣除（902.5 cm⁻¹ 归零）
    thickness_um: float = 0.0
    am_model: str = "3g_881_902"        # 3g_881_902 / 2p_881_902
    nnls_win_min: float = 450.0
    nnls_win_max: float = 1500.0
    nnls_mask_saturated: bool = True
    nnls_include_baseline: bool = True
    nnls_ref_thickness_um: float = 1.0

    def to_json(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_json(cls, d: dict[str, Any] | None) -> "FtirOptions":
        if not isinstance(d, dict):
            return cls()
        kw = {}
        valid = {f.name for f in cls.__dataclass_fields__.values()}
        for k, v in d.items():
            if k in valid:
                kw[k] = v
        opt = cls(**kw)
        if opt.y_mode not in Y_MODES:
            opt.y_mode = "auto"
        if opt.baseline_mode not in BASELINE_MODES:
            opt.baseline_mode = "local"
        if opt.quant_mode not in QUANT_MODES:
            opt.quant_mode = "auto"
        if opt.alpha_peak_mode not in ALPHA_PEAK_MODES:
            opt.alpha_peak_mode = "auto"
        if opt.am_model not in AM_MODELS:
            opt.am_model = "3g_881_902"
        return opt


@dataclass
class FtirRecord:
    name: str
    source_path: str
    file_format: str
    wavenumber: list[float]
    intensity: list[float]
    meta: dict[str, Any] = field(default_factory=dict)
    opt: FtirOptions = field(default_factory=FtirOptions)
    checked: bool = True

    def to_json(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "source_path": self.source_path,
            "file_format": self.file_format,
            "wavenumber": [float(v) for v in self.wavenumber],
            "intensity": [float(v) for v in self.intensity],
            "meta": dict(self.meta),
            "opt": self.opt.to_json(),
            "checked": bool(self.checked),
        }

    @classmethod
    def from_json(cls, d: dict[str, Any]) -> "FtirRecord":
        return cls(
            name=str(d.get("name", "spectrum")),
            source_path=str(d.get("source_path", "")),
            file_format=str(d.get("file_format", "ASCII")),
            wavenumber=[float(v) for v in d.get("wavenumber", [])],
            intensity=[float(v) for v in d.get("intensity", [])],
            meta=dict(d.get("meta", {})),
            opt=FtirOptions.from_json(d.get("opt")),
            checked=bool(d.get("checked", True)),
        )


@dataclass
class PureSpectraLibrary:
    ref_thickness_um: float = 1.0
    phases: dict[str, dict[str, Any]] = field(default_factory=dict)

    def loaded_phases(self) -> list[str]:
        out = []
        for k in PURE_PHASE_KEYS:
            item = self.phases.get(k)
            if isinstance(item, dict) and len(item.get("wavenumber", [])) >= 10 and len(item.get("absorbance", [])) == len(item.get("wavenumber", [])):
                out.append(k)
        return out

    def is_complete(self) -> bool:
        return len(self.loaded_phases()) == len(PURE_PHASE_KEYS)

    def set_phase(self, key: str, name: str, source: str, wavenumber: np.ndarray | list[float], absorbance: np.ndarray | list[float]) -> None:
        if key not in PURE_PHASE_KEYS:
            raise ValueError(f"未知晶相键：{key}")
        wn = np.asarray(wavenumber, dtype=float)
        ab = np.asarray(absorbance, dtype=float)
        ok = np.isfinite(wn) & np.isfinite(ab)
        wn, ab = wn[ok], ab[ok]
        if len(wn) < 10:
            raise ValueError(f"纯谱数据点过少（{len(wn)} < 10）。")
        order = np.argsort(wn)
        wn, ab = wn[order], ab[order]
        self.phases[key] = {
            "name": str(name),
            "source": str(source),
            "wavenumber": wn.tolist(),
            "absorbance": ab.tolist(),
        }

    def clear_phase(self, key: str) -> None:
        self.phases.pop(key, None)

    def clear(self) -> None:
        self.phases.clear()

    def to_json(self) -> dict[str, Any]:
        return {
            "ref_thickness_um": float(self.ref_thickness_um),
            "phases": dict(self.phases),
        }

    @classmethod
    def from_json(cls, d: dict[str, Any] | None) -> "PureSpectraLibrary":
        if not isinstance(d, dict):
            return cls()
        ref_t = float(d.get("ref_thickness_um", 1.0) or 1.0)
        if ref_t <= 0:
            ref_t = 1.0
        phases: dict[str, dict[str, Any]] = {}
        raw_p = d.get("phases", {})
        if isinstance(raw_p, dict):
            for k in PURE_PHASE_KEYS:
                item = raw_p.get(k)
                if isinstance(item, dict) and item.get("wavenumber") and item.get("absorbance"):
                    phases[k] = {
                        "name": str(item.get("name", k)),
                        "source": str(item.get("source", "")),
                        "wavenumber": [float(v) for v in item["wavenumber"]],
                        "absorbance": [float(v) for v in item["absorbance"]],
                    }
        return cls(ref_thickness_um=ref_t, phases=phases)

    def save(self, path: Path | str) -> None:
        atomic_write_text(path, json.dumps(self.to_json(), ensure_ascii=False), keep_backup=True)

    @classmethod
    def load(cls, path: Path | str) -> "PureSpectraLibrary":
        p = Path(path)
        if not p.exists():
            return cls()
        try:
            return cls.from_json(json.loads(p.read_text(encoding="utf-8")))
        except Exception:
            return cls()


@dataclass
class FtirAnalysisResult:
    prep: dict[str, Any]
    shoulder: dict[str, Any]
    fea: dict[str, Any]
    diagnosis: dict[str, Any]
    mode1_cai: dict[str, Any]
    mode2_deconv: dict[str, Any]
    mode3_amorphous: dict[str, Any]
    mode4_nnls: dict[str, Any]
    active_mode: str
    active_mode_label: str
    F_alpha: float
    F_beta: float
    F_gamma: float
    F_EA: float
    active_R2: float
    auto_reason: str = ""
    warnings: list[str] = field(default_factory=list)
    quality: dict[str, Any] = field(default_factory=dict)


# ====================================================================== 文件读取
def is_opus_file(path: Path | str) -> bool:
    """检查文件前 4 字节是否为 Bruker OPUS 魔数 \\n\\n\\xfe\\xfe。"""
    try:
        with open(path, "rb") as f:
            return f.read(4) == OPUS_MAGIC
    except OSError:
        return False


def _parse_opus_params(chunk: bytes) -> dict[str, Any]:
    pos = 0
    out: dict[str, Any] = {}
    n = len(chunk)
    while pos + 8 <= n:
        name = chunk[pos : pos + 4].split(b"\x00")[0].decode("latin1", errors="replace").strip()
        if not name or name == "END":
            break
        ptype, rsize = struct.unpack_from("<HH", chunk, pos + 4)
        pos += 8
        nbytes = rsize * 2
        if pos + nbytes > n:
            break
        raw = chunk[pos : pos + nbytes]
        pos += nbytes
        if ptype == 0 and nbytes >= 4:
            val: Any = struct.unpack_from("<i", raw, 0)[0]
        elif ptype == 1 and nbytes >= 8:
            val = struct.unpack_from("<d", raw, 0)[0]
        elif ptype in (2, 3, 4):
            val = raw.split(b"\x00")[0].decode("latin1", errors="replace").strip()
        else:
            val = raw
        out[name] = val
    return out


def read_opus_file(path: Path | str) -> FtirRecord:
    """纯 Python 解析 Bruker OPUS 二进制光谱文件（无需第三方库）。"""
    p = Path(path)
    data = p.read_bytes()
    if len(data) < 24 or data[:4] != OPUS_MAGIC:
        raise ValueError(f"不是有效的 Bruker OPUS 文件：{p.name}")

    _magic, _version = struct.unpack_from("<4sd", data, 0)
    ptr_first, _max_blocks, num_blocks = struct.unpack_from("<3I", data, 12)
    if ptr_first + num_blocks * 12 > len(data):
        raise ValueError(f"OPUS 块目录越界：{p.name}")

    blocks: list[tuple[int, int, int]] = []
    by_type: dict[int, tuple[int, int]] = {}
    for i in range(num_blocks):
        btype, blen_words, bptr = struct.unpack_from("<3I", data, ptr_first + i * 12)
        blen = blen_words * 4
        if bptr + blen <= len(data):
            blocks.append((btype, blen, bptr))
            by_type[btype] = (blen, bptr)

    # 扫描所有参数块，提取仪器元数据与备用匹配
    meta: dict[str, Any] = {}
    param_blocks: dict[int, dict[str, Any]] = {}
    for btype, blen, bptr in blocks:
        chunk = data[bptr : bptr + blen]
        if b"END\x00" in chunk or b"FXV\x00" in chunk or b"NPT\x00" in chunk:
            pm = _parse_opus_params(chunk)
            if pm:
                param_blocks[btype] = pm
                for mk in ("INS", "RES", "DAT", "TIM", "SNM", "DXU", "SFM", "APT", "BMS", "DTC", "SRC"):
                    if mk in pm and mk not in meta and not isinstance(pm[mk], (bytes, bytearray)):
                        meta[mk] = pm[mk]

    # 按优先级选择光谱数据块
    candidates: list[tuple[int, str]] = [
        (0x0000100F, "AB"),
        (0x0000080F, "TR"),
        (0x0000180F, "KM"),
    ]
    for btype, _blen, _bptr in blocks:
        if (btype & 0x0F) == 0x0F and (btype & 0x10) == 0 and btype not in (0x100F, 0x080F, 0x180F):
            candidates.append((btype, f"SPEC_0x{btype:04X}"))
    candidates.append((0x00000407, "Sm"))

    chosen_data = None
    chosen_params = None
    chosen_label = ""
    for btype, label in candidates:
        if btype not in by_type:
            continue
        dlen, dptr = by_type[btype]
        pm = param_blocks.get(btype | 0x10)
        if pm is None or "NPT" not in pm or "FXV" not in pm or "LXV" not in pm:
            # 按 NPT * 4 == dlen 备用匹配
            pm = None
            for pt_k, pt_v in param_blocks.items():
                if "NPT" in pt_v and "FXV" in pt_v and "LXV" in pt_v:
                    try:
                        if int(pt_v["NPT"]) * 4 == dlen and pt_k != btype:
                            pm = pt_v
                            break
                    except Exception:
                        continue
        if pm is not None and int(pm.get("NPT", 0)) >= 10:
            chosen_data = (dlen, dptr)
            chosen_params = pm
            chosen_label = label
            break

    if chosen_data is None or chosen_params is None:
        raise ValueError(f"OPUS 文件中未找到可解析的光谱数据块：{p.name}")

    dlen, dptr = chosen_data
    npt = int(chosen_params["NPT"])
    if dptr + npt * 4 > len(data) or npt * 4 > dlen:
        raise ValueError(f"OPUS 光谱数据长度异常（NPT={npt}, blen={dlen}）：{p.name}")

    fxv = float(chosen_params["FXV"])
    lxv = float(chosen_params["LXV"])
    csf = float(chosen_params.get("CSF", 1.0) or 1.0)
    y = np.frombuffer(data, dtype="<f4", count=npt, offset=dptr).astype(np.float64) * csf
    wn = np.linspace(fxv, lxv, npt)

    meta["opus_data_type"] = chosen_label
    meta["opus_npt"] = npt
    meta["opus_fxv"] = fxv
    meta["opus_lxv"] = lxv
    if "DAT" in chosen_params:
        meta["DAT"] = chosen_params["DAT"]
    if "TIM" in chosen_params:
        meta["TIM"] = chosen_params["TIM"]
    if "DXU" in chosen_params:
        meta["DXU"] = chosen_params["DXU"]

    return FtirRecord(
        name=p.name,
        source_path=str(p),
        file_format=f"OPUS({chosen_label})",
        wavenumber=wn.tolist(),
        intensity=y.tolist(),
        meta=meta,
    )


def _decode_text_auto(path: Path) -> str:
    raw = path.read_bytes()
    for enc in ("utf-8-sig", "utf-8", "gb18030", "latin-1"):
        try:
            return raw.decode(enc)
        except UnicodeDecodeError:
            continue
    return raw.decode("latin-1", errors="replace")


def _detect_y_hint_from_header(header_text: str) -> str:
    """根据表头文本推断纵坐标物理量（absorbance / transmittance_pct / transmittance / ''）。"""
    h = str(header_text or "").strip().lower()
    if not h:
        return ""
    if any(tok in h for tok in ("%t", "t%", "t(%)", "transmittance (%)", "transmittance%", "透射率(%)", "透过率(%)")):
        return "transmittance_pct"
    if any(tok in h for tok in ("transmittance", "transm", "透射", "透过")) or re.search(r"\btr\b", h):
        return "transmittance"
    if any(tok in h for tok in ("absorbance", "吸光度")) or re.search(r"\babs\b", h):
        return "absorbance"
    return ""


def _parse_two_col_text(text: str) -> tuple[np.ndarray, np.ndarray, str]:
    xs: list[float] = []
    ys: list[float] = []
    header_hint = ""
    splitter = re.compile(r"[,;\t\s]+")
    for line in text.splitlines():
        s = line.strip()
        if not s:
            continue
        if s.startswith("#") or s.startswith("//") or s.startswith(";"):
            if not header_hint:
                header_hint = _detect_y_hint_from_header(s)
            continue
        parts = [tok for tok in splitter.split(s) if tok]
        if len(parts) < 2:
            if not header_hint:
                header_hint = _detect_y_hint_from_header(s)
            continue
        try:
            xv = float(parts[0])
            yv = float(parts[1])
        except ValueError:
            if not header_hint:
                header_hint = _detect_y_hint_from_header(s)
            continue
        if math.isfinite(xv) and math.isfinite(yv):
            xs.append(xv)
            ys.append(yv)
    if len(xs) < 10:
        raise ValueError(f"有效两列数值点不足（仅识别到 {len(xs)} 点）。")
    return np.asarray(xs, dtype=float), np.asarray(ys, dtype=float), header_hint


def read_text_spectrum_file(path: Path | str) -> FtirRecord:
    p = Path(path)
    text = _decode_text_auto(p)
    wn, y, y_hint = _parse_two_col_text(text)
    ext = p.suffix.lower().lstrip(".").upper() or "TXT"
    meta = {"y_header_hint": y_hint} if y_hint else {}
    return FtirRecord(
        name=p.stem,
        source_path=str(p),
        file_format=ext,
        wavenumber=wn.tolist(),
        intensity=y.tolist(),
        meta=meta,
    )


def read_xlsx_spectrum_file(path: Path | str) -> FtirRecord:
    from openpyxl import load_workbook

    p = Path(path)
    wb = load_workbook(p, data_only=True, read_only=True)
    ws = wb.active
    xs: list[float] = []
    ys: list[float] = []
    y_hint = ""
    try:
        for row in ws.iter_rows(values_only=True):
            if not row or len(row) < 2:
                continue
            try:
                xv = float(row[0])
                yv = float(row[1])
            except (TypeError, ValueError):
                if not y_hint:
                    y_hint = _detect_y_hint_from_header(" ".join(str(c or "") for c in row[:3]))
                continue
            if math.isfinite(xv) and math.isfinite(yv):
                xs.append(xv)
                ys.append(yv)
    finally:
        wb.close()
    if len(xs) < 10:
        raise ValueError(f"Excel 中未找到足够的两列光谱数据（{len(xs)} 点）：{p.name}")
    meta = {"y_header_hint": y_hint} if y_hint else {}
    return FtirRecord(
        name=p.stem,
        source_path=str(p),
        file_format="XLSX",
        wavenumber=xs,
        intensity=ys,
        meta=meta,
    )


def read_ftir_file(path: Path | str) -> FtirRecord:
    """统一读取入口：自动识别 Bruker OPUS、Excel、ASCII 文本谱。"""
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f"文件不存在：{p}")
    if is_opus_file(p):
        return read_opus_file(p)
    if p.suffix.lower() in (".xlsx", ".xlsm"):
        return read_xlsx_spectrum_file(p)
    return read_text_spectrum_file(p)


def parse_pasted_ftir_text(name: str, text: str) -> FtirRecord:
    wn, y, y_hint = _parse_two_col_text(text)
    clean_name = name.strip() or "pasted_ftir"
    meta = {"y_header_hint": y_hint} if y_hint else {}
    return FtirRecord(
        name=clean_name,
        source_path="(manual paste)",
        file_format="PASTE",
        wavenumber=wn.tolist(),
        intensity=y.tolist(),
        meta=meta,
    )


def _match_phase_col(header: str) -> str | None:
    h = str(header or "").strip().lower()
    if not h:
        return None
    if any(tok in h for tok in ("amorphous", "amorph", "非晶", "无定形")) or h in ("am", "a_am", "c_am"):
        return "amorphous"
    if any(tok in h for tok in ("alpha", "α")) or re.search(r"\b(a|al)\b", h):
        return "alpha"
    if any(tok in h for tok in ("beta", "β")) or re.search(r"\b(b|be)\b", h):
        return "beta"
    if any(tok in h for tok in ("gamma", "γ")) or re.search(r"\b(g|ga)\b", h):
        return "gamma"
    return None


def load_pure_spectra_multi_file(path: Path | str) -> dict[str, dict[str, Any]]:
    """从单个多列 .csv/.txt/.xlsx 文件解析四相纯谱（自动匹配表头）。"""
    p = Path(path)
    rows: list[list[Any]] = []
    if p.suffix.lower() in (".xlsx", ".xlsm"):
        from openpyxl import load_workbook

        wb = load_workbook(p, data_only=True, read_only=True)
        try:
            ws = wb.active
            for r in ws.iter_rows(values_only=True):
                if r and any(v is not None for v in r):
                    rows.append(list(r))
        finally:
            wb.close()
    else:
        text = _decode_text_auto(p)
        for line in text.splitlines():
            s = line.strip()
            if not s or s.startswith("#"):
                continue
            if "," in s:
                parts = [t.strip() for t in s.split(",")]
            elif ";" in s:
                parts = [t.strip() for t in s.split(";")]
            elif "\t" in s:
                parts = [t.strip() for t in s.split("\t")]
            else:
                parts = [t.strip() for t in re.split(r"\s+", s)]
            if len(parts) >= 2:
                rows.append(parts)

    if len(rows) < 11:
        raise ValueError("多列纯谱文件行数不足。")

    header = [str(c or "").strip() for c in rows[0]]
    wn_col = 0
    for idx, h in enumerate(header):
        hl = h.lower()
        if any(k in hl for k in ("wave", "wn", "cm", "波数", "freq", "x")):
            wn_col = idx
            break

    phase_cols: dict[str, int] = {}
    for idx, h in enumerate(header):
        if idx == wn_col:
            continue
        pk = _match_phase_col(h)
        if pk and pk not in phase_cols:
            phase_cols[pk] = idx

    # 若无有效表头且恰好 5 列，按 [wn, amorphous, alpha, beta, gamma] 兜底
    data_start = 1
    try:
        float(rows[0][wn_col])
        is_first_numeric = True
    except (TypeError, ValueError):
        is_first_numeric = False
    if is_first_numeric:
        data_start = 0
    if not phase_cols:
        if len(rows[0]) >= 5:
            other = [i for i in range(len(rows[0])) if i != wn_col][:4]
            phase_cols = dict(zip(PURE_PHASE_KEYS, other))
        else:
            raise ValueError("未能从表头识别四相列（请包含 amorphous/alpha/beta/gamma 或按 5 列排列：波数, 非晶, α, β, γ）。")

    out: dict[str, dict[str, Any]] = {}
    wn_vals: list[float] = []
    col_vals: dict[str, list[float]] = {k: [] for k in phase_cols}
    for r in rows[data_start:]:
        if len(r) <= max([wn_col] + list(phase_cols.values())):
            continue
        try:
            xv = float(r[wn_col])
            ys = {k: float(r[ci]) for k, ci in phase_cols.items()}
        except (TypeError, ValueError):
            continue
        if math.isfinite(xv) and all(math.isfinite(v) for v in ys.values()):
            wn_vals.append(xv)
            for k, v in ys.items():
                col_vals[k].append(v)

    if len(wn_vals) < 10:
        raise ValueError("多列纯谱有效数据点不足。")
    wn_arr = np.asarray(wn_vals, dtype=float)
    order = np.argsort(wn_arr)
    wn_arr = wn_arr[order]
    for k, vals in col_vals.items():
        ya = np.asarray(vals, dtype=float)[order]
        # 自动 T% -> A 归一化
        if np.nanmax(ya) > 10.0 and np.nanpercentile(ya, 90) <= 105.0 and np.nanmin(ya) >= -5.0:
            ya = -np.log10(np.clip(ya / 100.0, 1e-4, 1.0))
        out[k] = {
            "name": f"{p.stem}:{header[phase_cols[k]] if not is_first_numeric else k}",
            "source": str(p),
            "wavenumber": wn_arr.tolist(),
            "absorbance": ya.tolist(),
        }
    return out


# ====================================================================== 预处理与基线
def als_baseline(y: np.ndarray, lam: float = 1e5, p: float = 0.01, niter: int = 10) -> np.ndarray:
    """非对称最小二乘（Asymmetric Least Squares）全局基线估计（稀疏矩阵实现）。"""
    ya = np.asarray(y, dtype=float)
    n = len(ya)
    if n < 10:
        return np.zeros_like(ya)
    lam_v = max(float(lam), 1.0)
    p_v = float(np.clip(p, 1e-5, 0.5))
    d_mat = sparse.diags([1.0, -2.0, 1.0], [0, -1, -2], shape=(n, n - 2), format="csc")
    dtd = lam_v * (d_mat @ d_mat.T)
    w = np.ones(n, dtype=float)
    z = ya.copy()
    for _ in range(niter):
        w_mat = sparse.diags(w, 0, shape=(n, n), format="csc")
        z = spsolve(w_mat + dtd, w * ya)
        w = p_v * (ya > z) + (1.0 - p_v) * (ya <= z)
    return np.asarray(z, dtype=float)


def _linear_baseline_subtract(
    x: np.ndarray,
    y: np.ndarray,
    edge_snap_cm: float = 0.0,
) -> tuple[np.ndarray, np.ndarray]:
    """两端直线基线扣除并截断负值；edge_snap_cm > 0 时在两端各 edge_snap_cm 范围内自动吸附极小值峰谷。"""
    if len(x) < 2 or x[-1] == x[0]:
        return np.maximum(y, 0.0), np.zeros_like(y)
    i_left, i_right = 0, len(x) - 1
    if edge_snap_cm > 0.0 and (x[-1] - x[0]) > 2.5 * edge_snap_cm:
        lm = x <= (x[0] + edge_snap_cm)
        rm = x >= (x[-1] - edge_snap_cm)
        if np.any(lm):
            i_left = int(np.argmin(y[lm]))
        if np.any(rm):
            r_idxs = np.flatnonzero(rm)
            i_right = int(r_idxs[int(np.argmin(y[rm]))])
        if i_right <= i_left:
            i_left, i_right = 0, len(x) - 1
    x0, y0 = float(x[i_left]), float(y[i_left])
    x1, y1 = float(x[i_right]), float(y[i_right])
    slope = (y1 - y0) / (x1 - x0) if x1 != x0 else 0.0
    baseline = y0 + slope * (x - x0)
    return np.maximum(y - baseline, 0.0), baseline


def preprocess_spectrum(
    wavenumber: np.ndarray | list[float],
    intensity: np.ndarray | list[float],
    opt: FtirOptions,
    meta: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """升序去重、纵坐标归一化为吸光度、饱和度质检、SG 平滑及可选全局 ALS 基线。"""
    wn = np.asarray(wavenumber, dtype=float)
    y = np.asarray(intensity, dtype=float)
    ok = np.isfinite(wn) & np.isfinite(y)
    wn, y = wn[ok], y[ok]
    if len(wn) < 15:
        raise ValueError("光谱有效数据点过少（< 15 点）。")

    order = np.argsort(wn)
    wn, y = wn[order], y[order]
    # 合并/去除严格重复波数
    uniq_wn, uniq_idx = np.unique(wn, return_index=True)
    if len(uniq_wn) < len(wn):
        wn, y = uniq_wn, y[uniq_idx]

    meta = meta or {}
    opus_type = str(meta.get("opus_data_type", "")).upper()
    y_hint = str(meta.get("y_header_hint", "")).lower()
    y_max = float(np.nanmax(y))
    y_min = float(np.nanmin(y))
    y_p90 = float(np.nanpercentile(y, 90))

    converted_mode = "none"
    y_resolved_label = "吸光度 A"
    ambiguous_y_unit = False
    if opt.y_mode == "absorbance":
        abs_raw = y.copy()
        y_resolved_label = "吸光度 A (手动)"
    elif opt.y_mode == "transmittance_pct":
        abs_raw = -np.log10(np.clip(y / 100.0, 1e-4, 1.0))
        converted_mode = "T% → A (手动)"
        y_resolved_label = "透射率 T% → A (手动)"
    elif opt.y_mode == "transmittance_frac":
        abs_raw = -np.log10(np.clip(y, 1e-4, 1.0))
        converted_mode = "T(0–1) → A (手动)"
        y_resolved_label = "透射率 T(0–1) → A (手动)"
    else:
        # 自动识别：优先信任 OPUS 块类型，其次信任文件表头关键词，最后按数值范围推断
        if opus_type == "AB":
            abs_raw = y.copy()
            y_resolved_label = "吸光度 A (OPUS)"
        elif opus_type == "TR":
            if y_max <= 1.5 and y_min >= -0.05:
                abs_raw = -np.log10(np.clip(y, 1e-4, 1.0))
                converted_mode = "OPUS T(0–1) → A (自动)"
                y_resolved_label = "透射率 T(0–1) → A (OPUS)"
            else:
                abs_raw = -np.log10(np.clip(y / 100.0, 1e-4, 1.0))
                converted_mode = "OPUS T% → A (自动)"
                y_resolved_label = "透射率 T% → A (OPUS)"
        elif y_hint == "absorbance":
            abs_raw = y.copy()
            y_resolved_label = "吸光度 A (表头识别)"
        elif y_hint in ("transmittance_pct", "transmittance"):
            if y_max <= 1.5 and y_min >= -0.05:
                abs_raw = -np.log10(np.clip(y, 1e-4, 1.0))
                converted_mode = "T(0–1) → A (表头识别)"
                y_resolved_label = "透射率 T(0–1) → A (表头识别)"
            else:
                abs_raw = -np.log10(np.clip(y / 100.0, 1e-4, 1.0))
                converted_mode = "T% → A (表头识别)"
                y_resolved_label = "透射率 T% → A (表头识别)"
        elif y_max > 10.0 and y_p90 <= 105.0 and y_min >= -5.0:
            abs_raw = -np.log10(np.clip(y / 100.0, 1e-4, 1.0))
            converted_mode = "T% → A (自动)"
            y_resolved_label = "透射率 T% → A (数值推断)"
        else:
            abs_raw = y.copy()
            y_resolved_label = "吸光度 A (默认)"
            if y_min >= -0.05 and 0.05 <= y_max <= 1.5:
                ambiguous_y_unit = True

    # 饱和度质检（基于原始未平滑吸光度）
    sat_thr = float(opt.sat_threshold)
    fp_mask = (wn >= 400.0) & (wn <= 1500.0)
    core_mask = (wn >= 1150.0) & (wn <= 1250.0)
    max_fp_abs = float(np.nanmax(abs_raw[fp_mask])) if np.any(fp_mask) else float(np.nanmax(abs_raw))
    max_fp_wn = float(wn[fp_mask][int(np.nanargmax(abs_raw[fp_mask]))]) if np.any(fp_mask) else float(wn[int(np.nanargmax(abs_raw))])
    max_core_abs = float(np.nanmax(abs_raw[core_mask])) if np.any(core_mask) else float("nan")
    max_core_wn = float(wn[core_mask][int(np.nanargmax(abs_raw[core_mask]))]) if np.any(core_mask) else float("nan")
    sat_warn = max_fp_abs > sat_thr
    core_sat_warn = bool(math.isfinite(max_core_abs) and max_core_abs > sat_thr)

    # Savitzky-Golay 平滑
    if opt.smooth_enabled and len(abs_raw) >= 5:
        win = int(opt.smooth_window)
        if win < 3:
            win = 3
        if win % 2 == 0:
            win += 1
        win = min(win, len(abs_raw) if len(abs_raw) % 2 == 1 else len(abs_raw) - 1)
        poly = int(max(1, min(opt.smooth_polyorder, win - 1)))
        abs_smooth = savgol_filter(abs_raw, window_length=win, polyorder=poly)
    else:
        win = 0
        poly = 0
        abs_smooth = abs_raw.copy()

    # 可选全局 ALS 基线
    if opt.baseline_mode == "als":
        bl_als = als_baseline(abs_smooth, lam=opt.als_lam, p=opt.als_p)
        abs_work = np.maximum(abs_smooth - bl_als, 0.0)
    else:
        bl_als = np.zeros_like(abs_smooth)
        abs_work = abs_smooth.copy()

    return {
        "wavenumber": wn,
        "y_input": y,
        "abs_raw": abs_raw,
        "abs_smooth": abs_smooth,
        "als_baseline": bl_als,
        "abs_work": abs_work,
        "converted_from_transmittance": converted_mode != "none",
        "conversion_note": converted_mode,
        "y_resolved_label": y_resolved_label,
        "ambiguous_y_unit": ambiguous_y_unit,
        "smooth_window_used": win,
        "smooth_poly_used": poly,
        "max_fingerprint_absorbance": max_fp_abs,
        "max_fingerprint_wn": max_fp_wn,
        "max_1150_1250_absorbance": max_core_abs,
        "max_1150_1250_wn": max_core_wn,
        "saturation_warning": sat_warn,
        "core_saturation_warning": core_sat_warn,
        "sat_threshold": sat_thr,
    }


# ====================================================================== 肩峰陷阱检测
def detect_1275_shoulder_trap(wn: np.ndarray, abs_y: np.ndarray) -> dict[str, Any]:
    """检测 1275 cm⁻¹ 是否退化为肩峰（无独立峰谷，导致 P2VHR 低估 β 相）。

    噪声基准改进：优先使用 1900–2200 cm⁻¹ 安静区估计二阶导标准差 bg_std，
    避免 1250 cm⁻¹ 附近的 γ 相强峰尾翼抬高整段 std(d2)。
    """
    mask = (wn >= 1250.0) & (wn <= 1295.0)
    x, y = wn[mask], abs_y[mask]
    if len(x) < 11:
        return {
            "has_distinct_peak": False,
            "has_peak_1275": False,
            "has_valley_1260": False,
            "has_d2_shoulder": False,
            "is_shoulder_trap": False,
            "d2_min_wn": float("nan"),
            "d2_min_val": float("nan"),
            "d2_threshold": float("nan"),
            "noise_source": "insufficient_points",
            "warning": None,
            "x_win": [],
            "y_win": [],
            "d2_win": [],
        }

    d1 = np.gradient(y, x)
    d2 = np.gradient(d1, x)

    peaks, _ = find_peaks(y)
    valleys, _ = find_peaks(-y)
    peak_wns = [float(x[p]) for p in peaks if 1270.0 <= x[p] <= 1282.0]
    valley_wns = [float(x[v]) for v in valleys if 1255.0 <= x[v] <= 1268.0]
    has_peak_1275 = len(peak_wns) > 0
    has_valley_1260 = len(valley_wns) > 0
    has_distinct_peak = has_peak_1275 and has_valley_1260

    # 在 1270–1282 查找 d2 负向极小值（优先局部极小值，否则取 1272–1280 最小值）
    d2_mins, _ = find_peaks(-d2)
    cand_mins = [(float(x[i]), float(d2[i])) for i in d2_mins if 1270.0 <= x[i] <= 1282.0]
    if cand_mins:
        d2_min_wn, d2_min_val = min(cand_mins, key=lambda t: t[1])
    else:
        tm = (x >= 1272.0) & (x <= 1280.0)
        if np.any(tm):
            sub_idx = int(np.argmin(d2[tm]))
            d2_min_wn = float(x[tm][sub_idx])
            d2_min_val = float(d2[tm][sub_idx])
        else:
            d2_min_wn, d2_min_val = float("nan"), float("nan")

    bg_mask = (wn >= 1900.0) & (wn <= 2200.0)
    loc_mask = (x >= 1265.0) & (x <= 1295.0)
    loc_std = float(np.std(d2[loc_mask])) if np.sum(loc_mask) >= 5 else float(np.std(d2))
    if np.sum(bg_mask) >= 30:
        d2_bg = np.gradient(np.gradient(abs_y[bg_mask], wn[bg_mask]), wn[bg_mask])
        bg_std = float(np.std(d2_bg)) + 1e-12
        thr = max(3.0 * bg_std, 0.25 * loc_std)
        noise_src = "quiet_1900_2200"
    else:
        thr = 0.5 * (float(np.std(d2)) + 1e-12)
        noise_src = "local_1250_1295"

    has_d2_shoulder = bool(math.isfinite(d2_min_val) and d2_min_val < -thr)
    is_shoulder_trap = (not has_distinct_peak) and has_d2_shoulder
    warning = (
        f"检测到 {d2_min_wn:.1f} cm⁻¹ 仅呈肩峰（无明显 1275/1260 峰谷，二阶导负峰 {d2_min_val:.2e}），"
        "传统 P2VHR 法会将 β 相低估为 0%，已推荐切换至【模式 2：多高斯分峰 + 2023 系数比值法】。"
        if is_shoulder_trap
        else None
    )
    return {
        "has_distinct_peak": has_distinct_peak,
        "has_peak_1275": has_peak_1275,
        "has_valley_1260": has_valley_1260,
        "peak_wns": peak_wns,
        "valley_wns": valley_wns,
        "has_d2_shoulder": has_d2_shoulder,
        "is_shoulder_trap": is_shoulder_trap,
        "d2_min_wn": d2_min_wn,
        "d2_min_val": d2_min_val,
        "d2_threshold": thr,
        "noise_source": noise_src,
        "warning": warning,
        "x_win": x.tolist(),
        "y_win": y.tolist(),
        "d2_win": d2.tolist(),
    }


# ====================================================================== 局部峰高与定性诊断
def _snap_valley_wn(wn: np.ndarray, abs_y: np.ndarray, default_wn: float, lo: float, hi: float) -> float:
    """在 [lo, hi] 窗口内查找吸光度极小值对应的波数作为基线锚点；窗口无效时回退 default_wn。"""
    if hi < lo:
        return default_wn
    m = (wn >= lo) & (wn <= hi)
    if not np.any(m):
        return default_wn
    sub_x = wn[m]
    sub_y = abs_y[m]
    return float(sub_x[int(np.argmin(sub_y))])


def _local_peak_stats(
    wn: np.ndarray,
    abs_y: np.ndarray,
    target_min: float,
    target_max: float,
    bl_min: float,
    bl_max: float,
    snap_half_win: float = 6.0,
) -> dict[str, Any]:
    if snap_half_win > 0.0:
        left_hi = min(bl_min + snap_half_win, target_min - 1.5)
        left_lo = min(bl_min - snap_half_win, left_hi)
        right_lo = max(bl_max - snap_half_win, target_max + 1.5)
        right_hi = max(bl_max + snap_half_win, right_lo)
        x_left = _snap_valley_wn(wn, abs_y, bl_min, left_lo, left_hi)
        x_right = _snap_valley_wn(wn, abs_y, bl_max, right_lo, right_hi)
        if x_right <= x_left:
            x_left, x_right = bl_min, bl_max
    else:
        x_left, x_right = bl_min, bl_max

    m = (wn >= x_left) & (wn <= x_right)
    if np.sum(m) < 5:
        m = (wn >= bl_min) & (wn <= bl_max)
    if np.sum(m) < 5:
        return {"height": 0.0, "obs_wn": float("nan"), "obs_abs": float("nan"), "bl_x": [], "bl_y": [], "x": [], "y": []}
    xs, ys = wn[m], abs_y[m]
    y_corr, bl = _linear_baseline_subtract(xs, ys)
    tm = (xs >= target_min) & (xs <= target_max)
    if not np.any(tm):
        return {"height": 0.0, "obs_wn": float("nan"), "obs_abs": float("nan"), "bl_x": [], "bl_y": [], "x": [], "y": []}
    sub_x, sub_y, sub_yc = xs[tm], ys[tm], y_corr[tm]
    idx = int(np.argmax(sub_yc))
    return {
        "height": float(sub_yc[idx]),
        "obs_wn": float(sub_x[idx]),
        "obs_abs": float(sub_y[idx]),
        "bl_x": [float(xs[0]), float(xs[-1])],
        "bl_y": [float(bl[0]), float(bl[-1])],
        "x": xs.tolist(),
        "y": ys.tolist(),
    }


def _check_band_presence(wn: np.ndarray, abs_y: np.ndarray, lo: float, hi: float, pad: float = 12.0, thr: float = 0.008) -> dict[str, Any]:
    bl_lo = lo - pad
    bl_hi = hi + pad
    st = _local_peak_stats(wn, abs_y, lo, hi, bl_lo, bl_hi)
    # 同时检查区间内是否有局部极大值
    m = (wn >= lo - 6.0) & (wn <= hi + 6.0)
    has_local_max = False
    if np.sum(m) >= 5:
        xs, ys = wn[m], abs_y[m]
        pks, _ = find_peaks(ys)
        has_local_max = any(lo <= xs[i] <= hi for i in pks)
    # 局部二阶导负曲率检查（识别弱肩峰）
    d2_shoulder = False
    if np.sum(m) >= 9:
        xs, ys = wn[m], abs_y[m]
        d2 = np.gradient(np.gradient(ys, xs), xs)
        tm = (xs >= lo) & (xs <= hi)
        if np.any(tm):
            bg_m = (wn >= 1900.0) & (wn <= 2200.0)
            if np.sum(bg_m) >= 30:
                bg_std = float(np.std(np.gradient(np.gradient(abs_y[bg_m], wn[bg_m]), wn[bg_m]))) + 1e-12
                d2_shoulder = float(np.min(d2[tm])) < -3.0 * bg_std
            else:
                d2_shoulder = float(np.min(d2[tm])) < -0.5 * (float(np.std(d2)) + 1e-12)
    h = st["height"]
    if has_local_max and h >= thr:
        status = "检出"
        detected = True
    elif h >= max(thr * 1.6, 0.015) and d2_shoulder:
        status = "检出(肩峰)"
        detected = True
    elif h >= max(thr * 3.0, 0.05):
        status = "检出(宽/斜坡)"
        detected = True
    else:
        status = "未检出"
        detected = False
    return {
        "detected": detected,
        "status": status,
        "obs_wn": st["obs_wn"],
        "obs_abs": st["obs_abs"],
        "local_height": h,
        "has_local_max": has_local_max,
        "d2_shoulder": d2_shoulder,
    }


def compute_f_ea_cai2017(wn: np.ndarray, abs_work: np.ndarray, use_local_bl: bool = True) -> dict[str, Any]:
    """使用 763 与 840* cm⁻¹ 计算总电活性相在晶相中的占比 F_EA (Cai 2017)。"""
    if use_local_bl:
        s763 = _local_peak_stats(wn, abs_work, 760.0, 767.0, 750.0, 775.0)
        s840 = _local_peak_stats(wn, abs_work, 833.0, 843.0, 780.0, 860.0)
        s795 = _local_peak_stats(wn, abs_work, 792.0, 798.0, 785.0, 805.0)
        i_763, i_840, i_795 = s763["height"], s840["height"], s795["height"]
    else:
        m763 = (wn >= 760.0) & (wn <= 767.0)
        m840 = (wn >= 833.0) & (wn <= 843.0)
        m795 = (wn >= 792.0) & (wn <= 798.0)
        i_763 = float(np.max(abs_work[m763])) if np.any(m763) else 0.0
        i_840 = float(np.max(abs_work[m840])) if np.any(m840) else 0.0
        i_795 = float(np.max(abs_work[m795])) if np.any(m795) else 0.0
        s763 = {"obs_wn": float(wn[m763][np.argmax(abs_work[m763])]) if np.any(m763) else float("nan"), "bl_x": [], "bl_y": []}
        s840 = {"obs_wn": float(wn[m840][np.argmax(abs_work[m840])]) if np.any(m840) else float("nan"), "bl_x": [], "bl_y": []}
        s795 = {"obs_wn": float(wn[m795][np.argmax(abs_work[m795])]) if np.any(m795) else float("nan"), "bl_x": [], "bl_y": []}

    denom = (K_840_STAR / K_763) * i_763 + i_840
    f_ea = (i_840 / denom) * 100.0 if denom > 0 else 0.0
    has_763 = i_763 > 0.01
    has_795 = i_795 > 0.01
    return {
        "F_EA_percent": float(f_ea),
        "I_763": float(i_763),
        "I_840": float(i_840),
        "I_795": float(i_795),
        "wn_763": float(s763["obs_wn"]),
        "wn_840": float(s840["obs_wn"]),
        "wn_795": float(s795["obs_wn"]),
        "bl_763": (s763["bl_x"], s763["bl_y"]),
        "bl_840": (s840["bl_x"], s840["bl_y"]),
        "has_763": has_763,
        "has_795": has_795,
        "has_alpha": bool(has_763 or has_795),
    }


def diagnose_peaks(
    wn: np.ndarray,
    abs_work: np.ndarray,
    db: dict[str, Any],
    shoulder_info: dict[str, Any],
    fea_info: dict[str, Any],
) -> dict[str, Any]:
    """三步定性诊断与“避坑”决策树。"""
    # Step 1：本体校验
    backbone_items = []
    bb_ok = 0
    for item in db.get("backbone_verification_peaks", []):
        lo, hi = float(item["range"][0]), float(item["range"][1])
        st = _check_band_presence(wn, abs_work, lo, hi, pad=18.0, thr=0.015)
        if st["detected"]:
            bb_ok += 1
        backbone_items.append({
            "center": float(item["center"]),
            "range": [lo, hi],
            "ped": item.get("ped", ""),
            "note": item.get("note", ""),
            **st,
        })
    backbone_total = len(backbone_items)
    backbone_pass = bb_ok >= min(3, backbone_total)

    # Step 2：特征峰逐一扫描
    peak_items = []
    by_wn: dict[float, dict[str, Any]] = {}
    for item in db.get("characteristic_peaks", []):
        w0 = float(item["wavenumber"])
        lo, hi = float(item["range"][0]), float(item["range"][1])
        if abs(w0 - 1275.0) < 1.0:
            st = _check_band_presence(wn, abs_work, lo, hi, pad=15.0, thr=0.006)
            if shoulder_info.get("has_distinct_peak"):
                st["detected"] = True
                st["status"] = "检出(独立峰)"
            elif shoulder_info.get("is_shoulder_trap"):
                st["detected"] = True
                st["status"] = "检出(肩峰)"
                if math.isfinite(shoulder_info.get("d2_min_wn", float("nan"))):
                    st["obs_wn"] = float(shoulder_info["d2_min_wn"])
        elif abs(w0 - 902.5) < 1.0:
            st = _check_band_presence(wn, abs_work, lo, hi, pad=15.0, thr=0.005)
            if not st["detected"] and st["d2_shoulder"]:
                st["detected"] = True
                st["status"] = "检出(肩峰)"
        elif abs(w0 - 764.0) < 1.0:
            st = _check_band_presence(wn, abs_work, lo, hi, pad=12.0, thr=0.008)
            st["local_height"] = float(fea_info["I_763"])
            if fea_info["has_763"]:
                st["detected"] = True
                st["status"] = "检出"
                st["obs_wn"] = float(fea_info["wn_763"])
            else:
                st["detected"] = False
                st["status"] = "未检出"
        elif abs(w0 - 795.0) < 1.0:
            st = _check_band_presence(wn, abs_work, lo, hi, pad=10.0, thr=0.008)
            st["local_height"] = float(fea_info["I_795"])
            if fea_info["has_795"]:
                st["detected"] = True
                st["status"] = "检出"
                st["obs_wn"] = float(fea_info["wn_795"])
            else:
                st["detected"] = False
                st["status"] = "未检出"
        elif abs(w0 - 840.0) < 1.0:
            st = _check_band_presence(wn, abs_work, lo, hi, pad=22.0, thr=0.01)
            st["local_height"] = float(fea_info["I_840"])
            if fea_info["I_840"] > 0.01:
                st["detected"] = True
                st["status"] = "检出"
                st["obs_wn"] = float(fea_info["wn_840"])
        else:
            st = _check_band_presence(wn, abs_work, lo, hi, pad=12.0, thr=0.008)

        rec = {
            "wavenumber": w0,
            "range": [lo, hi],
            "phase": item.get("phase", ""),
            "level": item.get("level", ""),
            "ped": item.get("ped", ""),
            "warning": item.get("warning"),
            "refs": item.get("refs", []),
            **st,
        }
        peak_items.append(rec)
        by_wn[w0] = rec

    has_764 = bool(by_wn.get(764.0, {}).get("detected", False))
    has_795 = bool(by_wn.get(795.0, {}).get("detected", False))
    has_614 = bool(by_wn.get(614.0, {}).get("detected", False))
    has_600 = bool(by_wn.get(600.0, {}).get("detected", False))
    has_1275 = bool(by_wn.get(1275.0, {}).get("detected", False))
    has_1234 = bool(by_wn.get(1234.0, {}).get("detected", False))
    has_811 = bool(by_wn.get(811.0, {}).get("detected", False))
    has_840 = bool(by_wn.get(840.0, {}).get("detected", False))
    has_510 = bool(by_wn.get(510.0, {}).get("detected", False))

    ordered_gamma_614_warning = None
    if has_614 and not (has_764 or has_795):
        ordered_gamma_614_warning = (
            "仅检出 614 cm⁻¹ 而未检出 763/795 cm⁻¹：高温退火后的高度有序 γ 相也会出现 614 cm⁻¹，"
            "切勿据此误判为 α 相！"
        )

    amorphous_600_warning = None
    if has_600:
        amorphous_600_warning = "检测到 ~600 cm⁻¹ 吸收（非晶区无序分子链振动），严禁误归为 β 相。"

    alpha_detected = has_764 or has_795
    beta_detected = has_1275
    gamma_detected = has_1234 or has_811

    # Step 3：840* 与 510* 归属反推
    if beta_detected and gamma_detected:
        ea_assignment = "β + γ 共存叠加"
    elif beta_detected and not gamma_detected:
        ea_assignment = "仅 β 相"
    elif gamma_detected and not beta_detected:
        ea_assignment = "仅 γ 相"
    else:
        ea_assignment = "未检出明显 1275/1234（无法反推）"

    obs_840 = by_wn.get(840.0, {}).get("obs_wn", float("nan"))
    obs_510 = by_wn.get(510.0, {}).get("obs_wn", float("nan"))

    summary_lines = [
        f"本体校验：{bb_ok}/{backbone_total} 个骨架共有峰检出（{'通过' if backbone_pass else '建议复核样品/基线'}）",
        f"α 相 (763/795)：{'检出' if alpha_detected else '未检出'}"
        + ("；仅见 614（警惕有序 γ）" if ordered_gamma_614_warning else ""),
        f"β 相 (1275)：{by_wn.get(1275.0, {}).get('status', '未检出')}",
        f"γ 相 (1234/811)：{'检出' if gamma_detected else '未检出'}",
        f"840* ({f'{obs_840:.1f}' if math.isfinite(obs_840) else '—'} cm⁻¹)"
        + (f" / 510* ({obs_510:.1f} cm⁻¹)" if has_510 and math.isfinite(obs_510) else "")
        + f" 归属反推：{ea_assignment}",
    ]

    return {
        "backbone_items": backbone_items,
        "backbone_detected_count": bb_ok,
        "backbone_total": backbone_total,
        "backbone_pass": backbone_pass,
        "peak_items": peak_items,
        "alpha_detected": alpha_detected,
        "beta_detected": beta_detected,
        "gamma_detected": gamma_detected,
        "has_614": has_614,
        "has_600": has_600,
        "has_840": has_840,
        "has_510": has_510,
        "ordered_gamma_614_warning": ordered_gamma_614_warning,
        "amorphous_600_warning": amorphous_600_warning,
        "ea_840_assignment": ea_assignment,
        "summary_lines": summary_lines,
    }


# ====================================================================== 四模式定量引擎
def _multi_gaussian(x: np.ndarray, *params: float) -> np.ndarray:
    y = np.zeros_like(x, dtype=float)
    for i in range(0, len(params), 3):
        amp, cen, sig = params[i], params[i + 1], params[i + 2]
        y += amp * np.exp(-0.5 * ((x - cen) / sig) ** 2)
    return y


def _pvoigt_plus_gaussian(x: np.ndarray, a1: float, c1: float, w1: float, eta1: float, a2: float, c2: float, s2: float) -> np.ndarray:
    g1 = np.exp(-math.log(2.0) * ((x - c1) / w1) ** 2)
    l1 = 1.0 / (1.0 + ((x - c1) / w1) ** 2)
    pv1 = a1 * (eta1 * l1 + (1.0 - eta1) * g1)
    g2 = a2 * np.exp(-0.5 * ((x - c2) / s2) ** 2)
    return pv1 + g2


def quantify_cai2017(
    wn: np.ndarray,
    abs_work: np.ndarray,
    fea: dict[str, Any],
    shoulder_info: dict[str, Any],
) -> dict[str, Any]:
    """模式 1：Cai (2017) 763/840* + P2VHR（1275/1260 & 1234/1225）快速相对定量。"""
    f_ea = float(fea["F_EA_percent"])
    f_alpha = max(0.0, 100.0 - f_ea)

    # 1275/1260 P2VHR（无独立峰谷时严格为 0，真实暴露肩峰陷阱）
    m_b = (wn >= 1250.0) & (wn <= 1295.0)
    xb, yb = wn[m_b], abs_work[m_b]
    a1275 = float(np.max(yb[(xb >= 1270.0) & (xb <= 1282.0)])) if np.any((xb >= 1270.0) & (xb <= 1282.0)) else float("nan")
    a1260 = float(np.min(yb[(xb >= 1255.0) & (xb <= 1268.0)])) if np.any((xb >= 1255.0) & (xb <= 1268.0)) else float("nan")
    if shoulder_info.get("has_distinct_peak") and math.isfinite(a1275) and math.isfinite(a1260):
        dh_beta = max(0.0, a1275 - a1260)
    else:
        dh_beta = 0.0

    # 1234/1225 P2VHR（检测 1230–1238 局部极大值与 1218–1229 局部极小值）
    m_g = (wn >= 1212.0) & (wn <= 1246.0)
    xg, yg = wn[m_g], abs_work[m_g]
    has_g_pair = False
    a1234 = float("nan")
    a1225 = float("nan")
    if len(xg) >= 9:
        gpks, _ = find_peaks(yg)
        gvals, _ = find_peaks(-yg)
        has_g_pk = any(1230.0 <= xg[i] <= 1238.0 for i in gpks)
        has_g_vl = any(1218.0 <= xg[i] <= 1229.0 for i in gvals)
        has_g_pair = has_g_pk and has_g_vl
        if np.any((xg >= 1230.0) & (xg <= 1238.0)):
            a1234 = float(np.max(yg[(xg >= 1230.0) & (xg <= 1238.0)]))
        if np.any((xg >= 1218.0) & (xg <= 1229.0)):
            a1225 = float(np.min(yg[(xg >= 1218.0) & (xg <= 1229.0)]))
    dh_gamma = max(0.0, a1234 - a1225) if (has_g_pair and math.isfinite(a1234) and math.isfinite(a1225)) else 0.0

    tot_dh = dh_beta + dh_gamma
    p2vhr_degenerate = tot_dh <= 1e-12 and f_ea > 0.0
    if tot_dh > 1e-12:
        f_beta = f_ea * (dh_beta / tot_dh)
        f_gamma = f_ea * (dh_gamma / tot_dh)
    else:
        f_beta = float("nan") if p2vhr_degenerate else 0.0
        f_gamma = float("nan") if p2vhr_degenerate else 0.0

    warnings: list[str] = []
    if shoulder_info.get("is_shoulder_trap"):
        warnings.append("P2VHR 1275 cm⁻¹ 退化为肩峰，ΔH_β' = 0（低估 β 相）。")
    if p2vhr_degenerate:
        warnings.append("1275/1260 与 1234/1225 均无独立峰谷，传统 P2VHR 无法拆分 β/γ，请切换至模式 2。")

    return {
        "F_alpha_percent": round(f_alpha, 4),
        "F_beta_percent": round(f_beta, 4) if math.isfinite(f_beta) else float("nan"),
        "F_gamma_percent": round(f_gamma, 4) if math.isfinite(f_gamma) else float("nan"),
        "F_EA_percent": round(f_ea, 4),
        "dH_beta": float(dh_beta),
        "dH_gamma": float(dh_gamma),
        "A_1275": a1275,
        "A_1260": a1260,
        "A_1234": a1234,
        "A_1225": a1225,
        "has_beta_pair": bool(shoulder_info.get("has_distinct_peak")),
        "has_gamma_pair": has_g_pair,
        "p2vhr_degenerate": p2vhr_degenerate,
        "warnings": warnings,
    }


def quantify_deconv_2023(
    wn: np.ndarray,
    abs_work: np.ndarray,
    fea: dict[str, Any],
    opt: FtirOptions,
    pure_lib: PureSpectraLibrary | None = None,
) -> dict[str, Any]:
    """模式 2：1140–1320 cm⁻¹ 约束多高斯分峰 + Mireja & Khakhar (2023) 积分系数比值法。

    当 opt.deconv_sub_amorphous=True 且纯谱库已加载非晶纯谱时，按 Mireja & Khakhar (2023) 流程：
    先按 902.5 cm⁻¹（900–905 cm⁻¹ 均值）归零且 1140–1320 cm⁻¹ 不出现明显负值求缩放系数 F，
    扣除 F·S_am 后再对纯晶相谱做约束多高斯分峰（同时移除内置非晶宽峰 ~1205）。
    """
    mask = (wn >= 1140.0) & (wn <= 1320.0)
    x, y_raw = wn[mask], abs_work[mask]
    if len(x) < 20:
        return {"ok": False, "error": "1140–1320 cm⁻¹ 区间数据点不足，无法分峰。"}

    if opt.baseline_mode == "local":
        y_corr, baseline = _linear_baseline_subtract(x, y_raw, edge_snap_cm=6.0)
    else:
        baseline = np.zeros_like(y_raw)
        y_corr = np.maximum(y_raw, 0.0)

    am_sub_requested = bool(opt.deconv_sub_amorphous)
    am_sub_used = False
    am_sub_factor = 0.0
    am_sub_clamped = False
    am_sub_warning: str | None = None
    am_sub_curve = np.zeros_like(y_corr)
    y_pre_am = y_corr.copy()

    if am_sub_requested:
        am_entry = pure_lib.phases.get("amorphous") if pure_lib is not None else None
        if isinstance(am_entry, dict) and len(am_entry.get("wavenumber", [])) >= 10:
            am_wn = np.asarray(am_entry["wavenumber"], dtype=float)
            am_ab = np.asarray(am_entry["absorbance"], dtype=float)
            m9 = (wn >= 858.0) & (wn <= 950.0)
            if np.sum(m9) >= 15 and float(np.min(am_wn)) <= 905.0 and float(np.max(am_wn)) >= 1320.0:
                x9, ys9 = wn[m9], abs_work[m9]
                ya9 = np.interp(x9, am_wn, am_ab)
                if opt.baseline_mode == "local":
                    ys9_c, _ = _linear_baseline_subtract(x9, ys9, edge_snap_cm=6.0)
                    ya9_c, _ = _linear_baseline_subtract(x9, ya9, edge_snap_cm=6.0)
                else:
                    ys9_c = np.maximum(ys9, 0.0)
                    ya9_c = np.maximum(ya9, 0.0)
                m902 = (x9 >= 900.0) & (x9 <= 905.0)
                denom_902 = float(np.mean(ya9_c[m902])) if np.any(m902) else 0.0
                num_902 = float(np.mean(ys9_c[m902])) if np.any(m902) else 0.0
                if denom_902 > 1e-6:
                    f_raw = max(0.0, num_902 / denom_902)
                    ya2 = np.interp(x, am_wn, am_ab)
                    if opt.baseline_mode == "local":
                        ya2_c, _ = _linear_baseline_subtract(x, ya2, edge_snap_cm=6.0)
                    else:
                        ya2_c = np.maximum(ya2, 0.0)
                    # 非负约束：1140–1320 cm⁻¹ 扣除后不出现明显负值（允许 0.5% 峰值噪声容差）
                    tol = 0.005 * (float(np.max(y_corr)) + 1e-6)
                    sig_mask = ya2_c > 0.01 * (float(np.max(ya2_c)) + 1e-6)
                    if np.any(sig_mask):
                        f_max = float(np.min((y_corr[sig_mask] + tol) / ya2_c[sig_mask]))
                        f_max = max(0.0, f_max)
                    else:
                        f_max = f_raw
                    if f_raw > f_max:
                        am_sub_factor = f_max
                        am_sub_clamped = True
                    else:
                        am_sub_factor = f_raw
                    am_sub_curve = am_sub_factor * ya2_c
                    y_corr = np.maximum(y_corr - am_sub_curve, 0.0)
                    am_sub_used = True
                else:
                    am_sub_warning = "纯非晶谱在 902.5 cm⁻¹ 处强度过弱，已回退至常规多高斯分峰。"
            else:
                am_sub_warning = "样本或纯非晶谱未完整覆盖 858–1320 cm⁻¹，无法执行 902.5 归零差谱扣除，已回退至常规模式 2。"
        else:
            am_sub_warning = "已勾选模式 2 纯非晶差谱扣除，但纯谱库尚未加载【Amorphous 非晶相】纯谱，已自动回退至内置非晶宽峰拟合。"

    ymax = float(np.max(y_corr)) + 1e-6
    if opt.alpha_peak_mode == "on":
        include_alpha = True
    elif opt.alpha_peak_mode == "off":
        include_alpha = False
    else:
        include_alpha = bool(fea.get("has_alpha", False))

    use_beta_double = bool(opt.deconv_beta_double)
    single_components = [
        ("backbone_1176", "骨架 1176", "backbone", 0.7 * ymax, 1176.0, 12.0, (1165.0, 1188.0), (4.0, 26.0)),
        ("gamma_1234", "γ 主峰 1234", "γ", 0.4 * ymax, 1234.0, 8.0, (1226.0, 1239.0), (3.0, 18.0)),
        ("gamma_1250", "γ 肩峰 1250", "γ", 0.2 * ymax, 1250.0, 9.0, (1244.0, 1258.0), (3.0, 18.0)),
    ]
    if not am_sub_used:
        single_components.insert(1, ("amorphous_bg", "非晶宽峰 ~1205", "Amorphous", 0.3 * ymax, 1205.0, 22.0, (1190.0, 1225.0), (10.0, 42.0)))
    if include_alpha:
        insert_pos = 2 if not am_sub_used else 1
        single_components.insert(insert_pos, ("alpha_1209", "α 子峰 1209", "α", 0.2 * ymax, 1209.0, 7.0, (1204.0, 1216.0), (3.0, 15.0)))

    p0, lb, ub = [], [], []
    for _k, _lab, _ph, a0, c0, s0, (cl, cu), (sl, su) in single_components:
        p0.extend([a0, c0, s0])
        lb.extend([0.0, cl, sl])
        ub.extend([2.0 * ymax, cu, su])

    beta_cen_bounds = (1270.0, 1283.0)
    if use_beta_double:
        # Mireja & Khakhar (2023) Fig. 11：β 1275 采用同中心、不同半峰宽的双高斯（窄峰 + 宽峰）
        beta_sig1_bounds = (2.5, 10.0)
        beta_sig2_bounds = (8.0, 26.0)
        p0.extend([0.16 * ymax, 1276.0, 5.5, 0.08 * ymax, 14.0])
        lb.extend([0.0, beta_cen_bounds[0], beta_sig1_bounds[0], 0.0, beta_sig2_bounds[0]])
        ub.extend([2.0 * ymax, beta_cen_bounds[1], beta_sig1_bounds[1], 2.0 * ymax, beta_sig2_bounds[1]])

        n_single = len(single_components)

        def _fit_model(xv: np.ndarray, *params: float) -> np.ndarray:
            y_out = _multi_gaussian(xv, *params[: 3 * n_single])
            ab1, cb, sb1, ab2, sb2 = params[3 * n_single :]
            y_out += ab1 * np.exp(-0.5 * ((xv - cb) / sb1) ** 2)
            y_out += ab2 * np.exp(-0.5 * ((xv - cb) / sb2) ** 2)
            return y_out
    else:
        single_components.append(("beta_1275", "β 专属峰 1275", "β", 0.2 * ymax, 1276.0, 8.0, beta_cen_bounds, (3.0, 18.0)))
        p0.extend([0.2 * ymax, 1276.0, 8.0])
        lb.extend([0.0, beta_cen_bounds[0], 3.0])
        ub.extend([2.0 * ymax, beta_cen_bounds[1], 18.0])
        _fit_model = _multi_gaussian

    try:
        popt, _ = curve_fit(_fit_model, x, y_corr, p0=p0, bounds=(lb, ub), maxfev=30000)
    except Exception as ex:
        return {"ok": False, "error": f"多高斯分峰拟合未收敛：{ex}"}

    y_fit = _fit_model(x, *popt)
    resid = y_corr - y_fit
    ss_res = float(np.sum(resid ** 2))
    ss_tot = float(np.sum((y_corr - np.mean(y_corr)) ** 2)) + 1e-12
    r2 = 1.0 - ss_res / ss_tot
    rmse = float(np.sqrt(np.mean(resid ** 2)))

    areas: dict[str, float] = {}
    sub_curves: dict[str, list[float]] = {}
    peak_params: list[dict[str, Any]] = []
    sqrt_2pi = math.sqrt(2.0 * math.pi)
    for idx, (name, label, phase, _a0, _c0, _s0, (cl, cu), (sl, su)) in enumerate(single_components):
        amp, cen, sig = [float(v) for v in popt[3 * idx : 3 * idx + 3]]
        area = amp * sig * sqrt_2pi
        areas[name] = area
        sub_curves[name] = (amp * np.exp(-0.5 * ((x - cen) / sig) ** 2)).tolist()
        hit = (
            abs(cen - cl) < 0.05 or abs(cen - cu) < 0.05
            or abs(sig - sl) < 0.05 or abs(sig - su) < 0.05
        )
        peak_params.append({
            "key": name,
            "name": label,
            "phase": phase,
            "func": "Gaussian",
            "amp": amp,
            "center": cen,
            "sigma": sig,
            "fwhm": sig * 2.35482,
            "area": area,
            "bounds": f"cen[{cl:g},{cu:g}] σ[{sl:g},{su:g}]",
            "hit_bound": hit,
        })

    if use_beta_double:
        ab1, cb, sb1, ab2, sb2 = [float(v) for v in popt[3 * len(single_components) :]]
        area_b1 = ab1 * sb1 * sqrt_2pi
        area_b2 = ab2 * sb2 * sqrt_2pi
        areas["beta_1275_narrow"] = area_b1
        areas["beta_1275_broad"] = area_b2
        areas["beta_1275"] = area_b1 + area_b2
        sub_curves["beta_1275_narrow"] = (ab1 * np.exp(-0.5 * ((x - cb) / sb1) ** 2)).tolist()
        sub_curves["beta_1275_broad"] = (ab2 * np.exp(-0.5 * ((x - cb) / sb2) ** 2)).tolist()
        cen_hit = abs(cb - beta_cen_bounds[0]) < 0.05 or abs(cb - beta_cen_bounds[1]) < 0.05
        hit_b1 = cen_hit or (ab1 > 1e-4 and (abs(sb1 - 2.5) < 0.05 or abs(sb1 - 10.0) < 0.05))
        hit_b2 = cen_hit or (ab2 > 1e-4 and (abs(sb2 - 8.0) < 0.05 or abs(sb2 - 26.0) < 0.05))
        peak_params.append({
            "key": "beta_1275_narrow",
            "name": "β 窄峰 1275",
            "phase": "β",
            "func": "Gaussian(同中心窄)",
            "amp": ab1,
            "center": cb,
            "sigma": sb1,
            "fwhm": sb1 * 2.35482,
            "area": area_b1,
            "bounds": f"cen[{beta_cen_bounds[0]:g},{beta_cen_bounds[1]:g}] σ[2.5,10]",
            "hit_bound": hit_b1,
        })
        peak_params.append({
            "key": "beta_1275_broad",
            "name": "β 宽峰 1275",
            "phase": "β",
            "func": "Gaussian(同中心宽)",
            "amp": ab2,
            "center": cb,
            "sigma": sb2,
            "fwhm": sb2 * 2.35482,
            "area": area_b2,
            "bounds": f"cen[{beta_cen_bounds[0]:g},{beta_cen_bounds[1]:g}] σ[8,26]",
            "hit_bound": hit_b2,
        })

    hit_bound_count = sum(1 for pk in peak_params if pk["hit_bound"])
    crystal_hit_bound_count = sum(1 for pk in peak_params if pk["hit_bound"] and pk["phase"] in ("α", "β", "γ"))

    area_beta = areas["beta_1275"]
    area_gamma = areas["gamma_1234"] + areas["gamma_1250"]
    term_beta = area_beta / K_BAR_BETA_1277
    term_gamma = area_gamma / K_BAR_GAMMA_1234_1250
    total_term = term_beta + term_gamma

    f_ea = float(fea["F_EA_percent"])
    if total_term > 0:
        r_bg = term_beta / max(term_gamma, 1e-18)
        f_beta = f_ea * (term_beta / total_term)
        f_gamma = f_ea * (term_gamma / total_term)
    else:
        r_bg = 0.0
        f_beta, f_gamma = 0.0, 0.0
    f_alpha = max(0.0, 100.0 - f_ea)

    return {
        "ok": True,
        "include_alpha": include_alpha,
        "beta_double_gaussian": use_beta_double,
        "hit_bound_count": hit_bound_count,
        "crystal_hit_bound_count": crystal_hit_bound_count,
        "F_alpha_percent": round(f_alpha, 4),
        "F_beta_percent": round(f_beta, 4),
        "F_gamma_percent": round(f_gamma, 4),
        "F_EA_percent": round(f_ea, 4),
        "R_beta_gamma": float(r_bg),
        "area_beta_1275": float(area_beta),
        "area_gamma_1234_1250": float(area_gamma),
        "R2": round(r2, 5),
        "rmse": rmse,
        "areas": areas,
        "peak_params": peak_params,
        "x_window": x.tolist(),
        "y_raw": y_raw.tolist(),
        "baseline": baseline.tolist(),
        "y_pre_am": y_pre_am.tolist(),
        "y_corr": y_corr.tolist(),
        "y_fit": y_fit.tolist(),
        "residual": resid.tolist(),
        "sub_curves": sub_curves,
        "am_sub_requested": am_sub_requested,
        "am_sub_used": am_sub_used,
        "am_sub_factor": float(am_sub_factor),
        "am_sub_clamped": am_sub_clamped,
        "am_sub_warning": am_sub_warning,
        "am_sub_curve": am_sub_curve.tolist(),
    }


def quantify_amorphous_902(
    wn: np.ndarray,
    abs_work: np.ndarray,
    opt: FtirOptions,
    crystal_fractions: dict[str, float],
    pure_lib: PureSpectraLibrary | None = None,
) -> dict[str, Any]:
    """模式 3：902.5 cm⁻¹ 非晶肩峰分峰定量（Mireja & Khakhar 2023）。

    支持三种模型：
      - 3g_881_902：三高斯（收紧 881 骨架主峰上限至 882.5 cm⁻¹，防止吞并 902.5 肩峰）
      - 2p_881_902：Pseudo-Voigt 881 + Gaussian 902.5
      - pure_am_ref：直接以纯谱库 1 µm 纯非晶谱按 902.5 cm⁻¹ 归零自标定求 t_am
    """
    mask = (wn >= 858.0) & (wn <= 950.0)
    x, y_raw = wn[mask], abs_work[mask]
    if len(x) < 20:
        return {"ok": False, "error": "858–950 cm⁻¹ 区间数据点不足，无法拟合 902.5 cm⁻¹ 非晶峰。"}

    if opt.baseline_mode == "local":
        y_corr, baseline = _linear_baseline_subtract(x, y_raw, edge_snap_cm=6.0)
    else:
        baseline = np.zeros_like(y_raw)
        y_corr = np.maximum(y_raw, 0.0)

    ymax = float(np.max(y_corr)) + 1e-6
    sqrt_2pi = math.sqrt(2.0 * math.pi)
    model = opt.am_model
    peak_params: list[dict[str, Any]] = []
    sub_curves: dict[str, list[float]] = {}
    warnings: list[str] = []
    t_am_um_override: float | None = None

    if model == "pure_am_ref":
        am_entry = pure_lib.phases.get("amorphous") if pure_lib is not None else None
        if not (isinstance(am_entry, dict) and len(am_entry.get("wavenumber", [])) >= 10):
            warnings.append("纯谱库尚未加载【Amorphous 非晶相】纯谱，模式 3 已自动回退至三峰分峰模型。")
            model = "3g_881_902"

    try:
        if model == "pure_am_ref":
            am_entry = pure_lib.phases["amorphous"]  # type: ignore[index]
            am_wn = np.asarray(am_entry["wavenumber"], dtype=float)
            am_ab = np.asarray(am_entry["absorbance"], dtype=float)
            ya = np.interp(x, am_wn, am_ab)
            if opt.baseline_mode == "local":
                ya_c, _ = _linear_baseline_subtract(x, ya, edge_snap_cm=6.0)
            else:
                ya_c = np.maximum(ya, 0.0)
            m902 = (x >= 900.0) & (x <= 905.0)
            denom = float(np.mean(ya_c[m902])) if np.any(m902) else 0.0
            num = float(np.mean(y_corr[m902])) if np.any(m902) else 0.0
            if denom <= 1e-6:
                return {"ok": False, "error": "纯非晶参考谱在 902.5 cm⁻¹ 处强度不足，无法自标定。"}
            c_am = max(0.0, num / denom)
            am_curve = c_am * ya_c
            rem = np.maximum(y_corr - am_curve, 0.0)
            # 对扣除纯非晶谱后的剩余晶相 881 骨架峰做单高斯拟合以呈现完整重构与残差
            r_max = float(np.max(rem)) + 1e-6
            if r_max > 1e-3:
                popt_r, _ = curve_fit(
                    _multi_gaussian, x, rem,
                    p0=[0.9 * r_max, 880.5, 6.0],
                    bounds=([0.0, 875.0, 2.0], [2.0 * r_max, 885.0, 18.0]),
                    maxfev=15000,
                )
                a1, c1, s1 = [float(v) for v in popt_r]
                bb_curve = a1 * np.exp(-0.5 * ((x - c1) / s1) ** 2)
            else:
                a1, c1, s1 = 0.0, 880.5, 6.0
                bb_curve = np.zeros_like(x)
            y_fit = am_curve + bb_curve
            area_902 = float(np.trapezoid(am_curve[(x >= 890.0) & (x <= 935.0)], x[(x >= 890.0) & (x <= 935.0)]))
            ref_t = float(opt.nnls_ref_thickness_um if opt.nnls_ref_thickness_um > 0 else (pure_lib.ref_thickness_um if pure_lib else 1.0))
            t_am_um_override = float(c_am * ref_t)
            sub_curves["backbone_881"] = bb_curve.tolist()
            sub_curves["amorphous_ref"] = am_curve.tolist()
            peak_params = [
                {
                    "key": "backbone_881", "name": "晶相残余 881", "phase": "backbone",
                    "func": "Gaussian", "amp": a1, "center": c1,
                    "sigma": s1, "fwhm": s1 * 2.35482, "area": a1 * s1 * sqrt_2pi,
                    "bounds": "cen[875,885] σ[2,18]",
                    "hit_bound": abs(c1 - 875.0) < 0.05 or abs(c1 - 885.0) < 0.05,
                },
                {
                    "key": "amorphous_ref", "name": f"纯非晶参考谱 (F={c_am:.2f})", "phase": "Amorphous",
                    "func": "PureSpec(902.5归零)", "amp": float(np.max(am_curve)), "center": 902.5,
                    "sigma": float("nan"), "fwhm": float("nan"), "area": area_902,
                    "bounds": "900–905 cm⁻¹ 归零",
                    "hit_bound": False,
                },
            ]
        elif model == "2p_881_902":
            p0 = [0.9 * ymax, 880.5, 8.0, 0.4, 0.25 * ymax, 902.5, 10.0]
            lb = [0.0, 875.0, 3.0, 0.0, 0.0, 899.5, 4.5]
            ub = [2.0 * ymax, 882.5, 18.0, 1.0, 2.0 * ymax, 905.5, 22.0]
            popt, _ = curve_fit(_pvoigt_plus_gaussian, x, y_corr, p0=p0, bounds=(lb, ub), maxfev=25000)
            y_fit = _pvoigt_plus_gaussian(x, *popt)
            a1, c1, w1, eta1, a2, c2, s2 = [float(v) for v in popt]
            g1 = np.exp(-math.log(2.0) * ((x - c1) / w1) ** 2)
            l1 = 1.0 / (1.0 + ((x - c1) / w1) ** 2)
            pv1 = a1 * (eta1 * l1 + (1.0 - eta1) * g1)
            g2 = a2 * np.exp(-0.5 * ((x - c2) / s2) ** 2)
            area_881 = float(np.trapezoid(pv1, x))
            area_902 = a2 * s2 * sqrt_2pi
            sub_curves["backbone_881"] = pv1.tolist()
            sub_curves["amorphous_902"] = g2.tolist()
            peak_params = [
                {
                    "key": "backbone_881", "name": "骨架 881 (PV)", "phase": "backbone",
                    "func": f"Pseudo-Voigt(η={eta1:.2f})", "amp": a1, "center": c1,
                    "sigma": w1, "fwhm": w1 * 2.0, "area": area_881,
                    "bounds": "cen[875,882.5] w[3,18]",
                    "hit_bound": abs(c1 - 875.0) < 0.05 or abs(c1 - 882.5) < 0.05,
                },
                {
                    "key": "amorphous_902", "name": "非晶肩峰 902.5", "phase": "Amorphous",
                    "func": "Gaussian", "amp": a2, "center": c2,
                    "sigma": s2, "fwhm": s2 * 2.35482, "area": area_902,
                    "bounds": "cen[899.5,905.5] σ[4.5,22]",
                    "hit_bound": abs(c2 - 899.5) < 0.05 or abs(c2 - 905.5) < 0.05 or abs(s2 - 4.5) < 0.05,
                },
            ]
        else:
            # 三峰：收紧 881 骨架主峰上限至 882.5 cm⁻¹，防止向右滑偏吞并 902.5 非晶肩峰
            p0 = [0.2 * ymax, 872.0, 5.5, 0.85 * ymax, 880.5, 7.0, 0.25 * ymax, 902.5, 9.5]
            lb = [0.0, 864.0, 2.5, 0.0, 877.5, 3.0, 0.0, 899.5, 4.5]
            ub = [2.0 * ymax, 876.5, 13.0, 2.0 * ymax, 882.5, 13.0, 2.0 * ymax, 905.5, 20.0]
            popt, _ = curve_fit(_multi_gaussian, x, y_corr, p0=p0, bounds=(lb, ub), maxfev=25000)
            y_fit = _multi_gaussian(x, *popt)
            defs = [
                ("backbone_877", "骨架左翼 ~875", "backbone", 864.0, 876.5, 2.5, 13.0),
                ("backbone_884", "骨架主峰 881", "backbone", 877.5, 882.5, 3.0, 13.0),
                ("amorphous_902", "非晶肩峰 902.5", "Amorphous", 899.5, 905.5, 4.5, 20.0),
            ]
            for idx, (key, label, ph, cl, cu, sl, su) in enumerate(defs):
                amp, cen, sig = [float(v) for v in popt[3 * idx : 3 * idx + 3]]
                area = amp * sig * sqrt_2pi
                sub_curves[key] = (amp * np.exp(-0.5 * ((x - cen) / sig) ** 2)).tolist()
                peak_params.append({
                    "key": key, "name": label, "phase": ph, "func": "Gaussian",
                    "amp": amp, "center": cen, "sigma": sig, "fwhm": sig * 2.35482,
                    "area": area, "bounds": f"cen[{cl:g},{cu:g}] σ[{sl:g},{su:g}]",
                    "hit_bound": abs(cen - cl) < 0.05 or abs(cen - cu) < 0.05 or abs(sig - sl) < 0.05,
                })
            area_902 = peak_params[2]["area"]
    except Exception as ex:
        return {"ok": False, "error": f"902.5 cm⁻¹ 非晶峰拟合未收敛：{ex}"}

    resid = y_corr - y_fit
    ss_res = float(np.sum(resid ** 2))
    ss_tot = float(np.sum((y_corr - np.mean(y_corr)) ** 2)) + 1e-12
    r2 = 1.0 - ss_res / ss_tot
    rmse = float(np.sqrt(np.mean(resid ** 2)))

    # Beer–Lambert: A_bar = K_bar * C_am* * t_cm  -> t_um = A_bar / (K_bar * C_am*) * 1e4
    t_am_um = t_am_um_override if t_am_um_override is not None else float(area_902 / (K_BAR_AM_902_5 * C_AM_STAR) * 1e4)

    # 辅助参考：740 cm⁻¹ 非晶宽峰（722–755 cm⁻¹ 积分面积估算）
    # 当选用 pure_am_ref 时，740 同步按 1 µm 纯非晶参考谱自标定，保持与 902.5 标尺一致
    t_am_740_um = float("nan")
    area_740 = float("nan")
    m740 = (wn >= 722.0) & (wn <= 755.0)
    if np.sum(m740) >= 8:
        x7, y7 = wn[m740], abs_work[m740]
        yc7, _ = _linear_baseline_subtract(x7, y7, edge_snap_cm=4.0) if opt.baseline_mode == "local" else (np.maximum(y7, 0.0), np.zeros_like(y7))
        area_740 = float(np.trapezoid(yc7, x7))
        if model == "pure_am_ref" and pure_lib is not None and "amorphous" in pure_lib.phases:
            am_entry = pure_lib.phases["amorphous"]
            am_wn = np.asarray(am_entry["wavenumber"], dtype=float)
            am_ab = np.asarray(am_entry["absorbance"], dtype=float)
            ya7 = np.interp(x7, am_wn, am_ab)
            ya7_c, _ = _linear_baseline_subtract(x7, ya7, edge_snap_cm=4.0) if opt.baseline_mode == "local" else (np.maximum(ya7, 0.0), np.zeros_like(ya7))
            area_740_ref = float(np.trapezoid(ya7_c, x7))
            ref_t = float(opt.nnls_ref_thickness_um if opt.nnls_ref_thickness_um > 0 else pure_lib.ref_thickness_um)
            if area_740_ref > 1e-6:
                t_am_740_um = float((area_740 / area_740_ref) * ref_t)
            else:
                t_am_740_um = float(area_740 / (K_BAR_AM_740 * C_AM_STAR) * 1e4)
        else:
            t_am_740_um = float(area_740 / (K_BAR_AM_740 * C_AM_STAR) * 1e4)

    t_film = float(opt.thickness_um)
    chi_am = float("nan")
    chi_c = float("nan")
    abs_alpha = float("nan")
    abs_beta = float("nan")
    abs_gamma = float("nan")
    if t_film > 0:
        chi_am_raw = (t_am_um / t_film) * 100.0
        if chi_am_raw > 100.0:
            warnings.append(
                f"等效非晶厚度 t_am = {t_am_um:.2f} µm 超过输入膜厚 t = {t_film:.2f} µm（χ_am={chi_am_raw:.1f}%），"
                "可能原因：膜厚偏小、厚膜饱和或 902.5 肩峰受 881 拖尾影响。"
            )
        chi_am = chi_am_raw
        chi_c = 100.0 - chi_am_raw
        if chi_c > 0:
            fa = float(crystal_fractions.get("F_alpha", float("nan")))
            fb = float(crystal_fractions.get("F_beta", float("nan")))
            fg = float(crystal_fractions.get("F_gamma", float("nan")))
            if math.isfinite(fa):
                abs_alpha = chi_c * fa / 100.0
            if math.isfinite(fb):
                abs_beta = chi_c * fb / 100.0
            if math.isfinite(fg):
                abs_gamma = chi_c * fg / 100.0
    else:
        warnings.append("未输入实测膜厚 t (µm)，仅输出等效非晶厚度 t_am；输入膜厚后可计算 χ_am、χ_c 与全膜绝对相含量。")

    return {
        "ok": True,
        "model": model,
        "R2": round(r2, 5),
        "rmse": rmse,
        "area_902": float(area_902),
        "t_am_um": t_am_um,
        "area_740_ref": area_740,
        "t_am_740_ref_um": t_am_740_um,
        "thickness_um": t_film,
        "chi_am_pct": chi_am,
        "chi_c_pct": chi_c,
        "abs_alpha_pct": abs_alpha,
        "abs_beta_pct": abs_beta,
        "abs_gamma_pct": abs_gamma,
        "warnings": warnings,
        "peak_params": peak_params,
        "x_window": x.tolist(),
        "y_raw": y_raw.tolist(),
        "baseline": baseline.tolist(),
        "y_corr": y_corr.tolist(),
        "y_fit": y_fit.tolist(),
        "residual": resid.tolist(),
        "sub_curves": sub_curves,
    }


def quantify_nnls_pure(
    wn: np.ndarray,
    abs_raw: np.ndarray,
    abs_work: np.ndarray,
    opt: FtirOptions,
    pure_lib: PureSpectraLibrary | None,
) -> dict[str, Any]:
    """模式 4：四相纯标准谱 NNLS 全谱拟合（支持屏蔽饱和区与线性基线项；开启全局 ALS 基线时禁用）。"""
    if opt.baseline_mode == "als":
        return {
            "ready": bool(pure_lib is not None and pure_lib.is_complete()),
            "ok": False,
            "disabled_by_als": True,
            "loaded_phases": pure_lib.loaded_phases() if pure_lib is not None else [],
            "warning": "已开启全局 ALS 基线：为避免扣掉宽非晶包络及与内置线性基线冲突，模式 4（四相纯谱 NNLS）已禁用；请切回【局部线性基线】后再使用模式 4。",
        }

    if pure_lib is None or not pure_lib.is_complete():
        loaded = pure_lib.loaded_phases() if pure_lib is not None else []
        missing = [PURE_PHASE_LABELS[k] for k in PURE_PHASE_KEYS if k not in loaded]
        return {
            "ready": False,
            "ok": False,
            "loaded_phases": loaded,
            "warning": f"尚未完整加载四相纯标准谱（缺少：{'、'.join(missing)}）。请点击【管理四相纯谱库…】导入 Mireja (2023) 纯谱（Mendeley Data: sfbpt6sjb3）或自建标准谱。",
        }

    # 求波数交集
    lo = float(opt.nnls_win_min)
    hi = float(opt.nnls_win_max)
    if lo >= hi:
        lo, hi = 450.0, 1500.0
    for k in PURE_PHASE_KEYS:
        pw = np.asarray(pure_lib.phases[k]["wavenumber"], dtype=float)
        lo = max(lo, float(np.min(pw)))
        hi = min(hi, float(np.max(pw)))

    if hi - lo < 50.0:
        return {
            "ready": True,
            "ok": False,
            "warning": f"样本与四相纯谱在目标拟合区间的重叠波数过窄（{lo:.1f}–{hi:.1f} cm⁻¹）。",
        }

    win_mask = (wn >= lo) & (wn <= hi)
    x_all = wn[win_mask]
    y_all = abs_work[win_mask]
    y_raw_win = abs_raw[win_mask]
    if len(x_all) < 30:
        return {"ready": True, "ok": False, "warning": f"交集拟合区间数据点不足（{len(x_all)} 点）。"}

    # 插值四相纯谱
    s_cols = []
    for k in PURE_PHASE_KEYS:
        pw = np.asarray(pure_lib.phases[k]["wavenumber"], dtype=float)
        pa = np.asarray(pure_lib.phases[k]["absorbance"], dtype=float)
        s_cols.append(np.interp(x_all, pw, pa))
    s_mat_all = np.column_stack(s_cols)

    # 饱和区屏蔽
    sat_mask = np.zeros(len(x_all), dtype=bool)
    if opt.nnls_mask_saturated:
        sat_mask = y_raw_win > float(opt.sat_threshold)
        if np.sum(~sat_mask) < 50:
            sat_mask = np.zeros(len(x_all), dtype=bool)
    fit_mask = ~sat_mask
    masked_count = int(np.sum(sat_mask))

    x_fit = x_all[fit_mask]
    y_fit_obs = y_all[fit_mask]
    s_fit = s_mat_all[fit_mask]

    x_mid = 0.5 * (lo + hi)
    x_half = max(0.5 * (hi - lo), 1.0)
    x_norm_all = (x_all - x_mid) / x_half
    x_norm_fit = x_norm_all[fit_mask]

    try:
        if opt.nnls_include_baseline:
            a_fit = np.column_stack([s_fit, np.ones_like(x_norm_fit), x_norm_fit])
            a_all = np.column_stack([s_mat_all, np.ones_like(x_norm_all), x_norm_all])
            lb = np.array([0.0, 0.0, 0.0, 0.0, -np.inf, -np.inf])
            ub = np.array([np.inf, np.inf, np.inf, np.inf, np.inf, np.inf])
            sol = lsq_linear(a_fit, y_fit_obs, bounds=(lb, ub))
            coeffs_full = sol.x
            c_phases = coeffs_full[:4]
            bl_c0, bl_c1 = float(coeffs_full[4]), float(coeffs_full[5])
            y_recon_all = a_all @ coeffs_full
            bl_line_all = bl_c0 + bl_c1 * x_norm_all
        else:
            c_phases, _ = nnls(s_fit, y_fit_obs)
            bl_c0, bl_c1 = 0.0, 0.0
            y_recon_all = s_mat_all @ c_phases
            bl_line_all = np.zeros_like(x_all)
    except Exception as ex:
        return {"ready": True, "ok": False, "warning": f"NNLS 求解失败：{ex}"}

    y_recon_fit = y_recon_all[fit_mask]
    resid_all = y_all - y_recon_all
    resid_fit = y_fit_obs - y_recon_fit
    ss_res = float(np.sum(resid_fit ** 2))
    ss_tot = float(np.sum((y_fit_obs - np.mean(y_fit_obs)) ** 2)) + 1e-12
    r2 = 1.0 - ss_res / ss_tot
    rmse = float(np.sqrt(np.mean(resid_fit ** 2)))

    t_ref = float(opt.nnls_ref_thickness_um if opt.nnls_ref_thickness_um > 0 else pure_lib.ref_thickness_um)
    t_dict = {k: float(c_phases[i] * t_ref) for i, k in enumerate(PURE_PHASE_KEYS)}
    t_eq = float(sum(t_dict.values()))
    if t_eq > 0:
        chi_dict = {k: float(t_dict[k] / t_eq * 100.0) for k in PURE_PHASE_KEYS}
    else:
        chi_dict = {k: 0.0 for k in PURE_PHASE_KEYS}
    t_cr = t_dict["alpha"] + t_dict["beta"] + t_dict["gamma"]
    if t_cr > 0:
        f_alpha = float(t_dict["alpha"] / t_cr * 100.0)
        f_beta = float(t_dict["beta"] / t_cr * 100.0)
        f_gamma = float(t_dict["gamma"] / t_cr * 100.0)
    else:
        f_alpha = f_beta = f_gamma = 0.0
    f_ea = f_beta + f_gamma
    chi_c = 100.0 - chi_dict["amorphous"]

    phase_curves = {
        k: (c_phases[i] * s_mat_all[:, i]).tolist()
        for i, k in enumerate(PURE_PHASE_KEYS)
    }

    return {
        "ready": True,
        "ok": True,
        "R2": round(r2, 5),
        "rmse": rmse,
        "fit_range": [float(lo), float(hi)],
        "ref_thickness_um": t_ref,
        "masked_sat_count": masked_count,
        "total_points": int(len(x_all)),
        "include_baseline": bool(opt.nnls_include_baseline),
        "baseline_c0": bl_c0,
        "baseline_c1": bl_c1,
        "t_eq_um": t_eq,
        "t_phases_um": t_dict,
        "chi_phases_pct": chi_dict,
        "chi_am_pct": chi_dict["amorphous"],
        "chi_c_pct": chi_c,
        "F_alpha_percent": round(f_alpha, 4),
        "F_beta_percent": round(f_beta, 4),
        "F_gamma_percent": round(f_gamma, 4),
        "F_EA_percent": round(f_ea, 4),
        "coeffs": {k: float(c_phases[i]) for i, k in enumerate(PURE_PHASE_KEYS)},
        "x_window": x_all.tolist(),
        "y_obs": y_all.tolist(),
        "y_fit": y_recon_all.tolist(),
        "baseline_line": bl_line_all.tolist(),
        "residual": resid_all.tolist(),
        "sat_mask": sat_mask.tolist(),
        "phase_curves": phase_curves,
    }


# ====================================================================== 主分析调度
def analyze_ftir(
    rec: FtirRecord,
    pure_lib: PureSpectraLibrary | None = None,
    db: dict[str, Any] | None = None,
) -> FtirAnalysisResult:
    """运行完整 FTIR 分析流水线（预处理 + 诊断 + 肩峰 + 模式 1/2/3/4）。"""
    if db is None:
        db = load_peak_db()
    opt = rec.opt
    prep = preprocess_spectrum(rec.wavenumber, rec.intensity, opt, meta=rec.meta)
    wn = prep["wavenumber"]
    abs_raw = prep["abs_raw"]
    abs_work = prep["abs_work"]

    use_local_bl = opt.baseline_mode != "als"
    fea = compute_f_ea_cai2017(wn, abs_work, use_local_bl=use_local_bl)
    shoulder = detect_1275_shoulder_trap(wn, abs_work)
    diagnosis = diagnose_peaks(wn, abs_work, db, shoulder, fea)

    mode1 = quantify_cai2017(wn, abs_work, fea, shoulder)
    mode2 = quantify_deconv_2023(wn, abs_work, fea, opt, pure_lib=pure_lib)

    # 模式 3 默认使用模式 2 晶相内比例拆分绝对含量（失败时退回模式 1）
    if mode2.get("ok"):
        cr_ref = {
            "F_alpha": mode2["F_alpha_percent"],
            "F_beta": mode2["F_beta_percent"],
            "F_gamma": mode2["F_gamma_percent"],
        }
    else:
        cr_ref = {
            "F_alpha": mode1["F_alpha_percent"],
            "F_beta": mode1["F_beta_percent"],
            "F_gamma": mode1["F_gamma_percent"],
        }
    mode3 = quantify_amorphous_902(wn, abs_work, opt, cr_ref, pure_lib=pure_lib)
    mode4 = quantify_nnls_pure(wn, abs_raw, abs_work, opt, pure_lib)

    # 决定当前主展示模式
    req_mode = opt.quant_mode
    auto_reason = ""
    if req_mode == "auto":
        if shoulder.get("is_shoulder_trap") and mode2.get("ok"):
            active_mode = "deconv2023"
            auto_reason = "检测到 1275 cm⁻¹ 肩峰陷阱，已自动切换至模式 2（局部分峰 2023）。"
        elif mode1.get("p2vhr_degenerate") and mode2.get("ok"):
            active_mode = "deconv2023"
            auto_reason = "传统 P2VHR 无独立峰谷退化，已自动切换至模式 2（局部分峰 2023）。"
        elif mode2.get("ok"):
            active_mode = "deconv2023"
            auto_reason = "默认采用模式 2（局部分峰 2023），对比表同步列出模式 1–4。"
        else:
            active_mode = "cai2017"
            auto_reason = "模式 2 未收敛，回退至模式 1（Cai 2017）。"
    else:
        active_mode = req_mode

    warnings: list[str] = []
    if prep.get("saturation_warning"):
        msg = (
            f"检测到强吸收区吸光度饱和（指纹区最大 A = {prep['max_fingerprint_absorbance']:.2f}"
            f" @ {prep['max_fingerprint_wn']:.1f} cm⁻¹"
        )
        if prep.get("core_saturation_warning"):
            msg += f"；1150–1250 核心分峰区 A = {prep['max_1150_1250_absorbance']:.2f}"
        msg += f" > {prep['sat_threshold']:.2f}），薄膜可能偏厚，定量结果可能失真。"
        warnings.append(msg)
    if shoulder.get("warning"):
        warnings.append(shoulder["warning"])
    if diagnosis.get("ordered_gamma_614_warning"):
        warnings.append(diagnosis["ordered_gamma_614_warning"])
    if mode2.get("am_sub_warning"):
        warnings.append(mode2["am_sub_warning"])

    active_mode_label = QUANT_MODES.get(active_mode, active_mode)
    active_r2 = float("nan")
    fa = fb = fg = f_ea = float("nan")
    if active_mode == "cai2017":
        fa = float(mode1["F_alpha_percent"])
        fb = float(mode1["F_beta_percent"])
        fg = float(mode1["F_gamma_percent"])
        f_ea = float(mode1["F_EA_percent"])
        warnings.extend(mode1.get("warnings", []))
    elif active_mode == "nnls_pure":
        if mode4.get("ok"):
            fa = float(mode4["F_alpha_percent"])
            fb = float(mode4["F_beta_percent"])
            fg = float(mode4["F_gamma_percent"])
            f_ea = float(mode4["F_EA_percent"])
            active_r2 = float(mode4["R2"])
        else:
            active_mode_label = "模式 4：不可用 (ALS禁用)" if mode4.get("disabled_by_als") else "模式 4：未就绪"
            warnings.append(mode4.get("warning", "模式 4 未就绪。"))
    elif active_mode == "amorphous_902":
        if mode3.get("ok"):
            fa = float(cr_ref["F_alpha"])
            fb = float(cr_ref["F_beta"])
            fg = float(cr_ref["F_gamma"])
            f_ea = float(fea["F_EA_percent"])
            active_r2 = float(mode3["R2"])
            warnings.extend(mode3.get("warnings", []))
        else:
            active_mode_label = "模式 3：拟合失败"
            warnings.append(mode3.get("error", "模式 3 拟合失败。"))
    elif active_mode == "deconv2023":
        if mode2.get("ok"):
            fa = float(mode2["F_alpha_percent"])
            fb = float(mode2["F_beta_percent"])
            fg = float(mode2["F_gamma_percent"])
            f_ea = float(mode2["F_EA_percent"])
            active_r2 = float(mode2["R2"])
        else:
            active_mode_label = "模式 2：拟合失败"
            warnings.append(mode2.get("error", "模式 2 拟合失败。"))

    # 综合可信度与跨方法一致性体检
    q_items: list[dict[str, str]] = []
    if prep.get("saturation_warning"):
        q_items.append({"level": "bad", "label": "吸光度饱和", "detail": f"指纹区最大 A={prep['max_fingerprint_absorbance']:.2f} > {prep['sat_threshold']:g}"})
    if mode2.get("ok"):
        hb = int(mode2.get("hit_bound_count", 0))
        chb = int(mode2.get("crystal_hit_bound_count", 0))
        pks = mode2.get("peak_params", [])
        ntot = len(pks)
        hit_names = "、".join(pk["name"] for pk in pks if pk.get("hit_bound"))
        name_part = f"（{hit_names}）" if hit_names else ""
        if chb >= 2 or hb >= 3:
            q_items.append({"level": "bad", "label": "模式 2 参数触界", "detail": f"共 {ntot} 个子峰中有 {hb} 个触及边界{name_part}，含 {chb} 个晶相峰，分峰比例可能不稳定"})
            warnings.append(f"模式 2 分峰共 {ntot} 个子峰中有 {hb} 个触及边界{name_part}（含 {chb} 个晶相峰），晶相比例可能不稳定。")
        elif hb >= 1:
            q_items.append({"level": "warn", "label": "模式 2 参数触界", "detail": f"共 {ntot} 个子峰中有 {hb} 个触及边界{name_part}，建议核查峰型与基线"})
    if mode2.get("ok") and mode4.get("ok"):
        diff_b = abs(float(mode2["F_beta_percent"]) - float(mode4["F_beta_percent"]))
        if diff_b > 15.0:
            q_items.append({"level": "bad", "label": "β 相跨方法分歧", "detail": f"模式 2 ({mode2['F_beta_percent']:.1f}%) vs 模式 4 ({mode4['F_beta_percent']:.1f}%) 相差 {diff_b:.1f}%（核查参考谱温度/取向与非晶扣除）"})
            warnings.append(f"跨方法冲突：模式 2 与模式 4 的 F(β) 相差 {diff_b:.1f} 个百分点，请核查参考谱适用性与非晶背景。")
        elif diff_b > 8.0:
            q_items.append({"level": "warn", "label": "β 相跨方法偏差", "detail": f"模式 2 vs 模式 4 相差 {diff_b:.1f}%"})
    if mode3.get("ok") and mode4.get("ok") and opt.thickness_um > 0 and math.isfinite(mode3.get("chi_c_pct", float("nan"))):
        diff_c = abs(float(mode3["chi_c_pct"]) - float(mode4["chi_c_pct"]))
        if diff_c > 15.0:
            q_items.append({"level": "bad", "label": "结晶度跨方法分歧", "detail": f"模式 3 ({mode3['chi_c_pct']:.1f}%) vs 模式 4 ({mode4['chi_c_pct']:.1f}%) 相差 {diff_c:.1f}%"})
            warnings.append(f"结晶度冲突：模式 3 ({mode3['chi_c_pct']:.1f}%) 与模式 4 ({mode4['chi_c_pct']:.1f}%) 相差 {diff_c:.1f} 个百分点。")
        elif diff_c > 8.0:
            q_items.append({"level": "warn", "label": "结晶度偏差", "detail": f"模式 3 vs 模式 4 相差 {diff_c:.1f}%"})
    if mode4.get("ok") and opt.thickness_um > 0:
        t_err = abs(float(mode4["t_eq_um"]) - float(opt.thickness_um)) / float(opt.thickness_um) * 100.0
        if t_err > 20.0:
            q_items.append({"level": "bad", "label": "等效厚度偏差", "detail": f"NNLS t_eq={mode4['t_eq_um']:.2f} µm vs 实测 {opt.thickness_um:.2f} µm（差 {t_err:.1f}%）"})
        elif t_err > 10.0:
            q_items.append({"level": "warn", "label": "等效厚度偏差", "detail": f"t_eq={mode4['t_eq_um']:.2f} µm vs 实测 {opt.thickness_um:.2f} µm（差 {t_err:.1f}%）"})
    if mode3.get("ok"):
        t902 = float(mode3.get("t_am_um", float("nan")))
        t740 = float(mode3.get("t_am_740_ref_um", float("nan")))
        if math.isfinite(t902) and math.isfinite(t740) and min(t902, t740) > 0.05:
            ratio = max(t902, t740) / min(t902, t740)
            if ratio > 1.6:
                q_items.append({"level": "bad", "label": "非晶峰交叉偏差", "detail": f"902.5 ({t902:.2f} µm) vs 740 ({t740:.2f} µm) 相差 {ratio:.2f}×"})
            elif ratio > 1.3:
                q_items.append({"level": "warn", "label": "非晶峰交叉偏差", "detail": f"902.5 ({t902:.2f} µm) vs 740 ({t740:.2f} µm) 相差 {ratio:.2f}×"})

    n_bad = sum(1 for it in q_items if it["level"] == "bad")
    n_warn = sum(1 for it in q_items if it["level"] == "warn")
    if n_bad > 0 or n_warn >= 2:
        q_grade, q_summary = "low", f"综合定量可信度：较低（{n_bad} 项严重冲突，{n_warn} 项提示）"
    elif n_warn == 1:
        q_grade, q_summary = "medium", "综合定量可信度：中等（1 项预警，请结合残差复核）"
    else:
        q_grade, q_summary = "high", "综合定量可信度：良好（未发现显著跨方法冲突或参数触界）"
    quality = {
        "grade": q_grade,
        "summary": q_summary,
        "n_bad": n_bad,
        "n_warn": n_warn,
        "items": q_items,
    }

    return FtirAnalysisResult(
        prep=prep,
        shoulder=shoulder,
        fea=fea,
        diagnosis=diagnosis,
        mode1_cai=mode1,
        mode2_deconv=mode2,
        mode3_amorphous=mode3,
        mode4_nnls=mode4,
        active_mode=active_mode,
        active_mode_label=active_mode_label,
        F_alpha=fa,
        F_beta=fb,
        F_gamma=fg,
        F_EA=f_ea,
        active_R2=active_r2,
        auto_reason=auto_reason,
        warnings=warnings,
        quality=quality,
    )


# ====================================================================== Excel 导出
def _clean_cell(v: Any) -> Any:
    if isinstance(v, (float, np.floating)):
        return float(v) if math.isfinite(float(v)) else None
    if isinstance(v, (int, np.integer)):
        return int(v)
    return v


def _clean_row(row: list[Any]) -> list[Any]:
    return [_clean_cell(v) for v in row]


def _style_header(ws, row_idx: int, hdr_fill, hdr_font) -> None:
    for c in ws[row_idx]:
        c.fill = hdr_fill
        c.font = hdr_font


def _autosize_columns(ws, max_width: int = 44) -> None:
    for col in ws.columns:
        length = 8
        col_letter = col[0].column_letter
        for cell in col[:120]:
            if cell.value is None:
                continue
            length = max(length, min(max_width, len(str(cell.value)) + 2))
        ws.column_dimensions[col_letter].width = length


def write_ftir_report_xlsx(path: Path | str, rec: FtirRecord, res: FtirAnalysisResult) -> None:
    """导出单样品 5 表 Excel 报告（样式与 WAXS 报告一致）。"""
    from openpyxl import Workbook
    from openpyxl.styles import Font, PatternFill

    wb = Workbook()
    hdr_fill = PatternFill(start_color="1D4658", end_color="1D4658", fill_type="solid")
    hdr_font = Font(color="FFFFFF", bold=True)
    sec_fill = PatternFill(start_color="E8F1F5", end_color="E8F1F5", fill_type="solid")
    sec_font = Font(color="1D4658", bold=True)

    prep = res.prep
    opt = rec.opt
    m1, m2, m3, m4 = res.mode1_cai, res.mode2_deconv, res.mode3_amorphous, res.mode4_nnls

    # Sheet 1: 汇总与定性诊断
    ws1 = wb.active
    ws1.title = "汇总与定性诊断"
    ws1.append(["项目", "数值 / 状态", "说明 / 单位"])
    _style_header(ws1, 1, hdr_fill, hdr_font)
    info_rows = [
        ["样品名称", rec.name, ""],
        ["源文件", rec.source_path, ""],
        ["文件格式", rec.file_format, ""],
        ["纵坐标转换", prep.get("conversion_note", "none"), f"设定模式：{Y_MODES.get(opt.y_mode, opt.y_mode)}"],
        ["SG 平滑", f"窗口 {prep['smooth_window_used']}, 阶数 {prep['smooth_poly_used']}" if prep["smooth_window_used"] else "关闭", ""],
        ["基线模式", BASELINE_MODES.get(opt.baseline_mode, opt.baseline_mode), f"ALS λ={opt.als_lam:g}, p={opt.als_p:g}" if opt.baseline_mode == "als" else ""],
        ["指纹区最大吸光度", prep["max_fingerprint_absorbance"], f"@ {prep['max_fingerprint_wn']:.1f} cm⁻¹（阈值 {prep['sat_threshold']:g}）"],
        ["1150–1250 最大吸光度", prep["max_1150_1250_absorbance"], f"@ {prep['max_1150_1250_wn']:.1f} cm⁻¹" if math.isfinite(prep["max_1150_1250_wn"]) else ""],
        ["吸光度饱和预警", "是" if prep["saturation_warning"] else "否", ""],
        ["1275 肩峰陷阱预警", "是" if res.shoulder["is_shoulder_trap"] else "否", f"d2极小值={res.shoulder['d2_min_val']:.3e} @ {res.shoulder['d2_min_wn']:.1f} cm⁻¹"],
        ["当前激活模式", res.active_mode_label, res.auto_reason],
        ["综合可信度体检", res.quality.get("summary", "—"), "；".join(f"{it['label']}: {it['detail']}" for it in res.quality.get("items", []))],
        ["840*/510* 归属反推", res.diagnosis["ea_840_assignment"], ""],
        ["警示信息", "；".join(res.warnings) if res.warnings else "无", ""],
    ]
    for r in info_rows:
        ws1.append(_clean_row(r))

    ws1.append([])
    r_sec = ws1.max_row + 1
    ws1.append(["四模式定量结果对比（F(α)/F(β)/F(γ) 为晶相内归一化占比，不含非晶相）"])
    ws1.cell(r_sec, 1).fill, ws1.cell(r_sec, 1).font = sec_fill, sec_font
    ws1.append(["定量模式", "F_EA (%)", "F(α) (%)", "F(β) (%)", "F(γ) (%)", "R²", "额外指标"])
    _style_header(ws1, ws1.max_row, hdr_fill, hdr_font)
    ws1.append(_clean_row([
        "模式 1：Cai 2017 (P2VHR)", m1["F_EA_percent"], m1["F_alpha_percent"],
        m1["F_beta_percent"], m1["F_gamma_percent"], None,
        f"ΔH_β'={m1['dH_beta']:.4f}, ΔH_γ'={m1['dH_gamma']:.4f}",
    ]))
    if m2.get("ok"):
        extra2 = f"R(β/γ)={m2['R_beta_gamma']:.4f}, α1209={'开' if m2['include_alpha'] else '关'}"
        if m2.get("am_sub_used"):
            extra2 += f", 纯非晶差谱F={m2['am_sub_factor']:.3f}" + ("(限幅)" if m2.get("am_sub_clamped") else "")
        ws1.append(_clean_row([
            "模式 2：多高斯分峰 2023", m2["F_EA_percent"], m2["F_alpha_percent"],
            m2["F_beta_percent"], m2["F_gamma_percent"], m2["R2"],
            extra2,
        ]))
    if m3.get("ok"):
        extra3 = f"t_am={m3['t_am_um']:.3f} µm"
        if m3["thickness_um"] > 0:
            extra3 += f", χ_am={m3['chi_am_pct']:.2f}%, χ_c={m3['chi_c_pct']:.2f}%"
        ws1.append(_clean_row([
            "模式 3：902.5 非晶定量", res.fea["F_EA_percent"], None, None, None, m3["R2"], extra3,
        ]))
    if m4.get("ok"):
        ws1.append(_clean_row([
            "模式 4：四相纯谱 NNLS", m4["F_EA_percent"], m4["F_alpha_percent"],
            m4["F_beta_percent"], m4["F_gamma_percent"], m4["R2"],
            f"t_eq={m4['t_eq_um']:.3f} µm, χ_am={m4['chi_am_pct']:.2f}%, χ_c={m4['chi_c_pct']:.2f}%",
        ]))
    _autosize_columns(ws1)

    # Sheet 2: 全谱预处理数据
    ws2 = wb.create_sheet("全谱预处理数据")
    ws2.append(["波数 (cm⁻¹)", "原始输入值", "吸光度 A_raw", "SG平滑 A_smooth", "ALS基线", "分析用 A_work"])
    _style_header(ws2, 1, hdr_fill, hdr_font)
    wn = prep["wavenumber"]
    for i in range(len(wn)):
        ws2.append(_clean_row([
            wn[i], prep["y_input"][i], prep["abs_raw"][i],
            prep["abs_smooth"][i], prep["als_baseline"][i], prep["abs_work"][i],
        ]))
    _autosize_columns(ws2, 22)

    # Sheet 3: 1140-1320 分峰 (模式 2)
    ws3 = wb.create_sheet("1140-1320分峰(模式2)")
    if m2.get("ok"):
        ws3.append(["子峰键", "名称", "相归属", "中心 (cm⁻¹)", "σ (cm⁻¹)", "FWHM (cm⁻¹)", "幅值 A", "积分面积", "约束区间", "触及边界"])
        _style_header(ws3, 1, hdr_fill, hdr_font)
        for pk in m2["peak_params"]:
            ws3.append(_clean_row([
                pk["key"], pk["name"], pk["phase"], pk["center"], pk["sigma"],
                pk["fwhm"], pk["amp"], pk["area"], pk["bounds"], "是" if pk["hit_bound"] else "否",
            ]))
        ws3.append([])
        sub_keys = list(m2["sub_curves"].keys())
        ws3.append(["波数 (cm⁻¹)", "窗内原谱", "基线", "扣基线谱 y_corr", "总拟合 y_fit", "残差"] + sub_keys)
        _style_header(ws3, ws3.max_row, hdr_fill, hdr_font)
        for i in range(len(m2["x_window"])):
            ws3.append(_clean_row([
                m2["x_window"][i], m2["y_raw"][i], m2["baseline"][i],
                m2["y_corr"][i], m2["y_fit"][i], m2["residual"][i],
                *[m2["sub_curves"][k][i] for k in sub_keys],
            ]))
    else:
        ws3.append(["状态", m2.get("error", "未生成")])
    _autosize_columns(ws3, 24)

    # Sheet 4: 非晶 902 与 NNLS (模式 3 & 4)
    ws4 = wb.create_sheet("非晶902与NNLS(模式3&4)")
    ws4.append(["模式 3：902.5 cm⁻¹ 非晶肩峰分峰结果"])
    ws4.cell(1, 1).fill, ws4.cell(1, 1).font = sec_fill, sec_font
    if m3.get("ok"):
        ws4.append(["项目", "数值", "单位/备注"])
        _style_header(ws4, ws4.max_row, hdr_fill, hdr_font)
        for r in [
            ["拟合模型", AM_MODELS.get(m3["model"], m3["model"]), ""],
            ["R² / RMSE", f"{m3['R2']:.5f} / {m3['rmse']:.5f}", ""],
            ["902.5 积分面积", m3["area_902"], "A·cm⁻¹"],
            ["等效非晶厚度 t_am", m3["t_am_um"], "µm"],
            ["740 参考 t_am", m3["t_am_740_ref_um"], "µm (辅助参考)"],
            ["输入膜厚 t", m3["thickness_um"] if m3["thickness_um"] > 0 else None, "µm"],
            ["非晶含量 χ_am", m3["chi_am_pct"], "%"],
            ["结晶度 χ_c", m3["chi_c_pct"], "%"],
            ["全膜绝对 χ_α / χ_β / χ_γ", f"{m3['abs_alpha_pct']:.2f} / {m3['abs_beta_pct']:.2f} / {m3['abs_gamma_pct']:.2f}" if math.isfinite(m3["abs_alpha_pct"]) else "—", "%"],
        ]:
            ws4.append(_clean_row(r))
        ws4.append([])
        s3_keys = list(m3["sub_curves"].keys())
        ws4.append(["波数 (cm⁻¹)", "y_corr", "y_fit", "残差"] + s3_keys)
        _style_header(ws4, ws4.max_row, hdr_fill, hdr_font)
        for i in range(len(m3["x_window"])):
            ws4.append(_clean_row([
                m3["x_window"][i], m3["y_corr"][i], m3["y_fit"][i], m3["residual"][i],
                *[m3["sub_curves"][k][i] for k in s3_keys],
            ]))
    else:
        ws4.append(["状态", m3.get("error", "未生成")])

    ws4.append([])
    r_n = ws4.max_row + 1
    ws4.append(["模式 4：四相纯标准谱 NNLS 全谱拟合结果"])
    ws4.cell(r_n, 1).fill, ws4.cell(r_n, 1).font = sec_fill, sec_font
    if m4.get("ok"):
        ws4.append(["项目", "数值", "单位/备注"])
        _style_header(ws4, ws4.max_row, hdr_fill, hdr_font)
        for r in [
            ["拟合波数区间", f"{m4['fit_range'][0]:.1f} – {m4['fit_range'][1]:.1f}", "cm⁻¹"],
            ["屏蔽饱和点数", m4["masked_sat_count"], f"/ {m4['total_points']}"],
            ["R² / RMSE", f"{m4['R2']:.5f} / {m4['rmse']:.5f}", "非饱和区"],
            ["等效总膜厚 t_eq", m4["t_eq_um"], "µm"],
            ["t_am / t_α / t_β / t_γ", f"{m4['t_phases_um']['amorphous']:.3f} / {m4['t_phases_um']['alpha']:.3f} / {m4['t_phases_um']['beta']:.3f} / {m4['t_phases_um']['gamma']:.3f}", "µm"],
            ["χ_am / χ_α / χ_β / χ_γ", f"{m4['chi_phases_pct']['amorphous']:.2f} / {m4['chi_phases_pct']['alpha']:.2f} / {m4['chi_phases_pct']['beta']:.2f} / {m4['chi_phases_pct']['gamma']:.2f}", "% (全膜)"],
            ["晶相内 F(α) / F(β) / F(γ)", f"{m4['F_alpha_percent']:.2f} / {m4['F_beta_percent']:.2f} / {m4['F_gamma_percent']:.2f}", "% (不含非晶)"],
        ]:
            ws4.append(_clean_row(r))
    else:
        ws4.append(["状态", m4.get("warning", "尚未加载四相纯谱")])
    _autosize_columns(ws4, 28)

    # Sheet 5: 特征峰定性清单
    ws5 = wb.create_sheet("特征峰定性清单")
    ws5.append(["类型", "标准波数 (cm⁻¹)", "范围", "相归属", "状态", "实测波数 (cm⁻¹)", "局部峰高", "PED 振动归属", "警示/说明", "文献"])
    _style_header(ws5, 1, hdr_fill, hdr_font)
    for b in res.diagnosis["backbone_items"]:
        ws5.append(_clean_row([
            "本体骨架", b["center"], f"{b['range'][0]:g}–{b['range'][1]:g}", "骨架共有",
            b["status"], b["obs_wn"], b["local_height"], b["ped"], b["note"], "",
        ]))
    for pk in res.diagnosis["peak_items"]:
        ws5.append(_clean_row([
            "特征峰", pk["wavenumber"], f"{pk['range'][0]:g}–{pk['range'][1]:g}", pk["phase"],
            pk["status"], pk["obs_wn"], pk["local_height"], pk["ped"],
            pk["warning"] or "", ", ".join(pk["refs"]),
        ]))
    _autosize_columns(ws5, 42)

    wb.save(path)


def write_ftir_batch_summary_xlsx(path: Path | str, items: list[tuple[FtirRecord, FtirAnalysisResult | None]]) -> None:
    """导出多样品批量 FTIR 对比汇总 Excel。"""
    from openpyxl import Workbook
    from openpyxl.styles import Font, PatternFill

    wb = Workbook()
    ws = wb.active
    ws.title = "FTIR批量汇总"
    hdr_fill = PatternFill(start_color="1D4658", end_color="1D4658", fill_type="solid")
    hdr_font = Font(color="FFFFFF", bold=True)
    header = [
        "样品名", "格式", "T%转A", "指纹区最大A", "1150-1250最大A", "饱和预警", "1275肩峰陷阱",
        "840*归属反推", "F_EA(%)",
        "模式1_F(α)(%)", "模式1_F(β)(%)", "模式1_F(γ)(%)",
        "模式2_F(α)(%)", "模式2_F(β)(%)", "模式2_F(γ)(%)", "模式2_R²",
        "模式3_t_am(µm)", "模式3_膜厚(µm)", "模式3_χ_am(%)", "模式3_χ_c(%)", "模式3_R²",
        "模式4_t_eq(µm)", "模式4_χ_am(%)", "模式4_F(α)(%)", "模式4_F(β)(%)", "模式4_F(γ)(%)", "模式4_R²",
    ]
    ws.append(header)
    _style_header(ws, 1, hdr_fill, hdr_font)
    for rec, res in items:
        if res is None:
            ws.append([rec.name, rec.file_format, "未分析"])
            continue
        p = res.prep
        m1, m2, m3, m4 = res.mode1_cai, res.mode2_deconv, res.mode3_amorphous, res.mode4_nnls
        ws.append(_clean_row([
            rec.name, rec.file_format,
            "是" if p["converted_from_transmittance"] else "否",
            p["max_fingerprint_absorbance"], p["max_1150_1250_absorbance"],
            "是" if p["saturation_warning"] else "否",
            "是" if res.shoulder["is_shoulder_trap"] else "否",
            res.diagnosis["ea_840_assignment"], res.fea["F_EA_percent"],
            m1["F_alpha_percent"], m1["F_beta_percent"], m1["F_gamma_percent"],
            m2.get("F_alpha_percent"), m2.get("F_beta_percent"), m2.get("F_gamma_percent"), m2.get("R2"),
            m3.get("t_am_um"), m3.get("thickness_um") if m3.get("thickness_um", 0) > 0 else None,
            m3.get("chi_am_pct"), m3.get("chi_c_pct"), m3.get("R2"),
            m4.get("t_eq_um") if m4.get("ok") else None,
            m4.get("chi_am_pct") if m4.get("ok") else None,
            m4.get("F_alpha_percent") if m4.get("ok") else None,
            m4.get("F_beta_percent") if m4.get("ok") else None,
            m4.get("F_gamma_percent") if m4.get("ok") else None,
            m4.get("R2") if m4.get("ok") else None,
        ]))
    _autosize_columns(ws, 26)
    wb.save(path)
