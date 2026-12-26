"""PVDF 多晶型与 WAXS 分峰拟合桌面分析工具（PySide6）

参考：Purushothaman et al., ACS Appl. Polym. Mater. 2024, 6, 8291–8305
功能：
  1. WAXS 分峰与晶粒尺寸：裁切、基线扣除、面积归一化、Gaussian/Pearson VII/Pseudo-Voigt 混合拟合、
     Presets 1/3、Scherrer 晶粒尺寸（可选扣除仪器展宽，默认关闭）、α/β/γ 与非晶相定量、m 敏感性检验。
  2. 样品与阶段数据预览：多样品批量管理、跨样品对比汇总、原始/裁切/归一化/分峰逐点曲线检查与 5 表 Excel 导出。
  3. 2D 彩图与取向度：兼容 .ctxti / .edf 发表级 2D 伪彩图绘制、以及对标 Foxtrot/Origin 的 Polanyi/Herman 晶面取向度自动计算。
"""
from __future__ import annotations

import datetime
import json
import os
import shutil
import sys
import traceback
from pathlib import Path

os.environ.setdefault("QT_API", "pyside6")
import matplotlib
import numpy as np

matplotlib.use("QtAgg")
from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg as Canvas
from matplotlib.backends.backend_qtagg import NavigationToolbar2QT as Toolbar
from matplotlib.figure import Figure
from matplotlib.gridspec import GridSpec
from PySide6.QtCore import QSize, Qt, QTimer
from PySide6.QtGui import QBrush, QColor, QFont
from PySide6.QtWidgets import (
    QAbstractItemView,
    QApplication,
    QCheckBox,
    QComboBox,
    QDialog,
    QDoubleSpinBox,
    QFileDialog,
    QFormLayout,
    QFrame,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QLineEdit,
    QMainWindow,
    QMessageBox,
    QPlainTextEdit,
    QPushButton,
    QSplitter,
    QTableWidget,
    QTableWidgetItem,
    QTabWidget,
    QVBoxLayout,
    QWidget,
)

import ftir_core as F
import waxs_core as W
from ftir_tab import FtirTab
from waxs2d_tab import Waxs2DTab

# Explicit families enable per-glyph fallback for superscripts and scientific symbols.
matplotlib.rcParams["font.family"] = ["Microsoft YaHei", "DejaVu Sans"]
matplotlib.rcParams["axes.unicode_minus"] = False
matplotlib.rcParams["figure.facecolor"] = "#ffffff"
matplotlib.rcParams["axes.facecolor"] = "#ffffff"
matplotlib.rcParams["axes.edgecolor"] = "#c8d3db"
matplotlib.rcParams["axes.linewidth"] = 0.9
matplotlib.rcParams["axes.titlecolor"] = "#1f2d3d"
matplotlib.rcParams["axes.labelcolor"] = "#334155"
matplotlib.rcParams["xtick.color"] = "#475569"
matplotlib.rcParams["ytick.color"] = "#475569"
matplotlib.rcParams["grid.color"] = "#d8e1e8"
matplotlib.rcParams["grid.alpha"] = 0.45
matplotlib.rcParams["legend.framealpha"] = 0.92
matplotlib.rcParams["legend.edgecolor"] = "#d0d7de"

APP_DIR = (Path(sys.executable).resolve().parent / "PVDF_Phase_Tool_files" if getattr(sys, "frozen", False) else Path(__file__).resolve().parent)
APP_DIR.mkdir(exist_ok=True)
DATA_DIR = APP_DIR / "data"
EXPORT_DIR = APP_DIR / "exports"

PHASE_COLORS = {
    "Amorphous": "#2a9d5b",
    "α": "#7c3aed",
    "β": "#2563eb",
    "γ": "#d6531e",
}

APP_QSS = """
QMainWindow, QDialog {
    background-color: #f3f6f9;
    color: #1f2d3d;
}
QWidget {
    color: #1f2d3d;
}
QFrame[card="true"] {
    background-color: #ffffff;
    border: 1px solid #d8e1e8;
    border-radius: 6px;
}
QFrame[vline="true"] {
    background-color: #dce4eb;
    max-width: 1px;
    min-width: 1px;
    margin: 2px 4px;
}
QTabWidget::pane {
    border: 1px solid #d8e1e8;
    border-radius: 6px;
    background-color: #f8fafc;
    top: -1px;
}
QTabBar::tab {
    background-color: #e8eef3;
    color: #475569;
    border: 1px solid #d8e1e8;
    border-bottom: none;
    border-top-left-radius: 5px;
    border-top-right-radius: 5px;
    padding: 6px 14px;
    margin-right: 3px;
}
QTabBar::tab:hover {
    background-color: #f1f5f8;
    color: #1f2d3d;
}
QTabBar::tab:selected {
    background-color: #ffffff;
    color: #1d4658;
    font-weight: 600;
    border-top: 2px solid #2b5f75;
}
QPushButton {
    background-color: #ffffff;
    color: #1f2d3d;
    border: 1px solid #c5d1db;
    border-radius: 4px;
    padding: 4px 10px;
    min-height: 22px;
}
QPushButton:hover {
    background-color: #eef4f8;
    border-color: #2b5f75;
}
QPushButton:pressed {
    background-color: #dfe9f0;
}
QPushButton[accent="primary"] {
    background-color: #2b5f75;
    color: #ffffff;
    border: 1px solid #245063;
    font-weight: 600;
}
QPushButton[accent="primary"]:hover {
    background-color: #224d60;
}
QPushButton[accent="primary"]:pressed {
    background-color: #1b3d4d;
}
QPushButton[accent="danger"] {
    background-color: #fff6f6;
    color: #b91c1c;
    border: 1px solid #f2c6c6;
}
QPushButton[accent="danger"]:hover {
    background-color: #fde8e8;
    border-color: #dc2626;
}
QLineEdit, QComboBox, QDoubleSpinBox {
    background-color: #ffffff;
    border: 1px solid #cbd5e1;
    border-radius: 4px;
    padding: 2px 6px;
    min-height: 22px;
}
QLineEdit:focus, QComboBox:focus, QDoubleSpinBox:focus {
    border-color: #2b5f75;
}
QLineEdit:disabled, QComboBox:disabled, QDoubleSpinBox:disabled {
    background-color: #eef2f6;
    color: #94a3b8;
}
QTableWidget {
    background-color: #ffffff;
    alternate-background-color: #f8fafc;
    gridline-color: #e4ebf0;
    border: 1px solid #d8e1e8;
    border-radius: 5px;
    selection-background-color: #dcebf3;
    selection-color: #1f2d3d;
}
QHeaderView::section {
    background-color: #edf2f6;
    color: #334155;
    font-weight: 600;
    border: none;
    border-right: 1px solid #dce4eb;
    border-bottom: 1px solid #cfd9e2;
    padding: 4px 6px;
}
QToolBar {
    background-color: #ffffff;
    border: none;
    spacing: 2px;
    padding: 0px;
}
QToolButton {
    background-color: transparent;
    border: 1px solid transparent;
    border-radius: 4px;
    padding: 2px;
}
QToolButton:hover {
    background-color: #eef4f8;
    border-color: #c5d1db;
}
QToolButton:checked {
    background-color: #dcebf3;
    border-color: #2b5f75;
}
QPlainTextEdit {
    background-color: #fbfcfd;
    border: 1px solid #d8e1e8;
    border-radius: 5px;
}
QSplitter::handle {
    background-color: #dce4eb;
    border-radius: 2px;
}
QSplitter::handle:hover {
    background-color: #2b5f75;
}
QStatusBar {
    background-color: #edf2f6;
    border-top: 1px solid #d8e1e8;
    color: #334155;
}
"""


def fmt(x, digits=5) -> str:
    try:
        if x is None or not np.isfinite(x):
            return "—"
    except TypeError:
        return "—"
    return f"{float(x):.{digits}g}"


def make_card(margins=(10, 7, 10, 7), spacing=6):
    f = QFrame()
    f.setProperty("card", True)
    lay = QVBoxLayout(f)
    lay.setContentsMargins(*margins)
    lay.setSpacing(spacing)
    return f, lay


def make_vline():
    ln = QFrame()
    ln.setProperty("vline", True)
    return ln


def make_toolbar(canvas, parent):
    tb = Toolbar(canvas, parent)
    tb.setIconSize(QSize(18, 18))
    tb.setMaximumHeight(32)
    return tb


def style_axes(ax):
    ax.spines["top"].set_color("#e2e8f0")
    ax.spines["right"].set_color("#e2e8f0")
    ax.spines["left"].set_color("#b8c4ce")
    ax.spines["bottom"].set_color("#b8c4ce")
    ax.grid(True, color="#d8e1e8", alpha=0.45, linewidth=0.7)


def dspin(lo, hi, val, dec=2, step=0.1, suffix=""):
    s = QDoubleSpinBox()
    s.setRange(lo, hi)
    s.setDecimals(dec)
    s.setSingleStep(step)
    s.setValue(val)
    s.setSuffix(suffix)
    return s


def new_table(headers):
    t = QTableWidget(0, len(headers))
    t.setHorizontalHeaderLabels(headers)
    t.setAlternatingRowColors(True)
    t.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.ResizeToContents)
    t.verticalHeader().setVisible(False)
    t.verticalHeader().setDefaultSectionSize(26)
    return t


def ro_item(text, right=True, bold=False, fg=None, bg=None):
    it = QTableWidgetItem(text)
    it.setFlags(it.flags() & ~Qt.ItemFlag.ItemIsEditable)
    it.setTextAlignment((Qt.AlignmentFlag.AlignRight if right else Qt.AlignmentFlag.AlignLeft) | Qt.AlignmentFlag.AlignVCenter)
    if bold:
        f = it.font()
        f.setBold(True)
        it.setFont(f)
    if fg is not None:
        it.setForeground(QBrush(QColor(fg)))
    if bg is not None:
        it.setBackground(QBrush(QColor(bg)))
    return it


# ====================================================================== 手动粘贴对话框
class ManualPasteDialog(QDialog):
    def __init__(self, parent, n_next: int):
        super().__init__(parent)
        self.setWindowTitle("手动粘贴 WAXS/XRD 数据")
        self.resize(620, 520)
        lay = QVBoxLayout(self)
        form = QFormLayout()
        self.ed_name = QLineEdit(f"manual-WAXS-{n_next}")
        form.addRow("样品名称", self.ed_name)
        lay.addLayout(form)
        lay.addWidget(QLabel("粘贴两列数值（Tab / 空格 / 逗号分隔）：第 1 列为 2θ (°)，第 2 列为强度。\n"
                             "自动跳过文字表头、注释及 NaN/Inf 行。"))
        self.txt = QPlainTextEdit()
        lay.addWidget(self.txt, 1)
        hb = QHBoxLayout()
        ok = QPushButton("导入")
        ok.setProperty("accent", "primary")
        cancel = QPushButton("取消")
        ok.clicked.connect(self.accept)
        cancel.clicked.connect(self.reject)
        hb.addStretch(1)
        hb.addWidget(ok)
        hb.addWidget(cancel)
        lay.addLayout(hb)

    def build_record(self, default_opt: W.WaxsOptions) -> W.SampleRecord:
        return W.parse_pasted_xy(self.ed_name.text(), self.txt.toPlainText(), default_opt)


# ====================================================================== Pearson VII m 指数敏感性对话框
class MSensitivityDialog(QDialog):
    def __init__(self, parent, rec: W.SampleRecord, rows: list[dict], export_fn):
        super().__init__(parent)
        self.setWindowTitle(f"Pearson VII 指数 m 敏感性检验 · {rec.name}")
        self.resize(980, 560)
        self._rows = rows
        self._export_fn = export_fn
        lay = QVBoxLayout(self)
        lay.addWidget(QLabel("固定非晶 Gaussian 与当前窗口/基线参数，分别将各晶相峰设为 Pearson VII (m = 1, 2, 4, 10) 重新收敛，评估 χ_v 与晶粒尺寸敏感性。"))

        fig = Figure(figsize=(8.8, 3.0))
        canvas = Canvas(fig)
        ax1, ax2 = fig.add_subplot(121), fig.add_subplot(122)
        ms = [r["m"] for r in rows]
        ax1.plot(ms, [r["chi_v_pct"] for r in rows], "-o", c="#2b5f75", lw=1.8, label="体积结晶度 chi_v (%)")
        ax1.plot(ms, [r["amorphous_pct"] for r in rows], "--s", c="#2a9d5b", lw=1.4, label="非晶相 (%)")
        ax1.set_xlabel("Pearson VII 形指数 m")
        ax1.set_ylabel("含量 (%)")
        ax1.set_title("结晶度与非晶相随 m 变化", fontsize=10)
        style_axes(ax1)
        ax1.legend(fontsize=8)

        ax2.plot(ms, [r["beta_d_nm"] for r in rows], "-o", c="#2563eb", lw=1.8, label="beta 主峰 D (nm)")
        ax2.plot(ms, [r["gamma_d_nm"] for r in rows], "--^", c="#d6531e", lw=1.5, label="gamma (110) D (nm)")
        ax2.set_xlabel("Pearson VII 形指数 m")
        ax2.set_ylabel("Scherrer D (nm)")
        ax2.set_title("晶粒尺寸随 m 变化", fontsize=10)
        style_axes(ax2)
        ax2.legend(fontsize=8)
        fig.tight_layout()
        lay.addWidget(canvas, 3)

        cols = ["m (mu)", "体积结晶度 χ_v (%)", "非晶相 (%)", "F(α)晶内(%)", "F(β)晶内(%)", "F(γ)晶内(%)",
                "β 主峰 D (nm)", "γ(110) D (nm)", "R²", "RMSE(归一化)", "诊断提醒"]
        self._cols = cols
        t = new_table(cols)
        t.setRowCount(len(rows))
        for ri, r in enumerate(rows):
            vals = [
                f"{r['m']:g}", fmt(r["chi_v_pct"], 4), fmt(r["amorphous_pct"], 4),
                fmt(r["alpha_pct"], 4), fmt(r["beta_pct"], 4), fmt(r["gamma_pct"], 4),
                fmt(r["beta_d_nm"], 4), fmt(r["gamma_d_nm"], 4),
                f"{r['r2']:.6f}" if np.isfinite(r["r2"]) else "—",
                f"{r['rmse_norm']:.6f}" if np.isfinite(r["rmse_norm"]) else "—",
                r["warnings"],
            ]
            for ci, s in enumerate(vals):
                t.setItem(ri, ci, ro_item(s, right=ci != 10))
        lay.addWidget(t, 2)

        hb = QHBoxLayout()
        be = QPushButton("导出敏感性表…")
        be.setProperty("accent", "primary")
        be.clicked.connect(self._do_export)
        bc = QPushButton("关闭")
        bc.clicked.connect(self.accept)
        hb.addWidget(be)
        hb.addStretch(1)
        hb.addWidget(bc)
        lay.addLayout(hb)

    def _do_export(self):
        data = [[
            r["m"], r["chi_v_pct"], r["amorphous_pct"], r["alpha_pct"], r["beta_pct"], r["gamma_pct"],
            r["beta_d_nm"], r["gamma_d_nm"], r["r2"], r["rmse_norm"], r["warnings"],
        ] for r in self._rows]
        self._export_fn(self._cols, data, "WAXS_pearson_m_sensitivity.xlsx")


# ====================================================================== 主窗口
class MainWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("PVDF 多晶型分析工具（WAXS 分峰 · 2D 取向度 · 透射 FTIR）")
        self.resize(1400, 920)
        self.setAcceptDrops(True)
        self.recs: list[W.SampleRecord] = []
        self.results: dict[int, W.FitResult] = {}
        self.default_opt = W.WaxsOptions()
        self._busy = False
        self._records_load_failed = False
        self._records_load_error = ""
        self._recovery_prompted = True

        self.load_settings()
        self.load_records()
        self._build_ui()
        self.rebuild_sample_combo()
        self.refresh_all()
        if self._records_load_failed:
            self._recovery_prompted = False
            self.statusBar().showMessage("警告：records.json 读取失败，已锁定自动保存以保护原文件。")
        else:
            self.statusBar().showMessage("拖入 1D WAXS (.txt/.xy/.csv/.dat) 导入分峰；拖入 2D (.ctxti/.edf) 导入彩图；拖入 OPUS (.0) / .dpt 自动进入透射 FTIR。")

    def showEvent(self, e):
        super().showEvent(e)
        if self._records_load_failed and not self._recovery_prompted:
            self._recovery_prompted = True
            QTimer.singleShot(0, self._check_records_recovery)

    # ---------------------------------------------------------- 持久化（原子写入 + .bak 保护）
    def load_settings(self):
        p = DATA_DIR / "settings.json"
        if not p.exists():
            return
        try:
            o = json.loads(p.read_text(encoding="utf-8"))
            self.default_opt = W.WaxsOptions.from_json(o.get("default_opt", {}))
        except Exception:
            pass

    def save_settings(self):
        DATA_DIR.mkdir(exist_ok=True)
        payload = {"default_opt": self.default_opt.to_json()}
        W.atomic_write_text(DATA_DIR / "settings.json", json.dumps(payload, ensure_ascii=False, indent=2), keep_backup=True)

    def load_records(self):
        p = DATA_DIR / "records.json"
        if not p.exists():
            self.recs = []
            self._records_load_failed = False
            return
        try:
            raw = json.loads(p.read_text(encoding="utf-8"))
            if not isinstance(raw, list):
                raise ValueError("records.json 根对象不是列表")
            self.recs = [W.SampleRecord.from_json(item) for item in raw]
            self._records_load_failed = False
            self._records_load_error = ""
        except Exception as ex:
            self.recs = []
            self._records_load_failed = True
            self._records_load_error = str(ex)

    def restore_records_from_backup(self) -> bool:
        p = DATA_DIR / "records.json"
        bak = DATA_DIR / "records.json.bak"
        if not bak.exists():
            return False
        raw = json.loads(bak.read_text(encoding="utf-8"))
        if not isinstance(raw, list):
            raise ValueError("records.json.bak 根对象不是列表")
        recs = [W.SampleRecord.from_json(item) for item in raw]
        ts = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
        if p.exists():
            try:
                shutil.copy2(p, DATA_DIR / f"records.json.corrupt.{ts}")
            except OSError:
                pass
        self.recs = recs
        self.results.clear()
        self._records_load_failed = False
        self._records_load_error = ""
        self.save_records()
        self.rebuild_sample_combo()
        self.refresh_all()
        return True

    def _check_records_recovery(self):
        if not self._records_load_failed or not self.isVisible():
            return
        bak = DATA_DIR / "records.json.bak"
        has_bak = False
        n_bak = 0
        if bak.exists():
            try:
                o = json.loads(bak.read_text(encoding="utf-8"))
                if isinstance(o, list):
                    has_bak, n_bak = True, len(o)
            except Exception:
                has_bak = False
        box = QMessageBox(self)
        box.setIcon(QMessageBox.Icon.Warning)
        box.setWindowTitle("数据文件读取异常（已启用防覆盖保护）")
        msg = (
            f"读取 {DATA_DIR / 'records.json'} 失败：\n{self._records_load_error}\n\n"
            "为防止损坏文件被空列表覆盖，已暂时锁定自动保存。"
        )
        if has_bak:
            msg += f"\n\n检测到备份 records.json.bak（{n_bak} 个样品），是否恢复？"
            box.setText(msg)
            b_res = box.addButton("从备份恢复（推荐）", QMessageBox.ButtonRole.AcceptRole)
            box.addButton("保持空列表并锁定保存", QMessageBox.ButtonRole.RejectRole)
            box.setDefaultButton(b_res)
            box.exec()
            if box.clickedButton() == b_res:
                if self.restore_records_from_backup():
                    self.statusBar().showMessage(f"已从备份恢复 {len(self.recs)} 个样品。")
        else:
            box.setText(msg)
            b_keep = box.addButton("保留原文件并锁定保存", QMessageBox.ButtonRole.RejectRole)
            b_reset = box.addButton("备份损坏文件后重新开始", QMessageBox.ButtonRole.DestructiveRole)
            box.setDefaultButton(b_keep)
            box.exec()
            if box.clickedButton() == b_reset:
                ts = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
                try:
                    shutil.copy2(DATA_DIR / "records.json", DATA_DIR / f"records.json.corrupt.{ts}")
                except OSError:
                    pass
                self._records_load_failed = False
                self._records_load_error = ""
                self.save_records()

    def save_records(self):
        if self._records_load_failed:
            if hasattr(self, "statusBar"):
                self.statusBar().showMessage("records.json 读取异常，已禁止自动覆盖保存。")
            return
        DATA_DIR.mkdir(exist_ok=True)
        W.atomic_write_text(
            DATA_DIR / "records.json",
            json.dumps([r.to_json() for r in self.recs], ensure_ascii=False),
            keep_backup=True,
        )

    # ---------------------------------------------------------- 界面搭建
    def _build_ui(self):
        cw = QWidget()
        self.setCentralWidget(cw)
        root = QVBoxLayout(cw)
        root.setContentsMargins(10, 8, 10, 8)
        root.setSpacing(8)

        # ---- 顶栏样品与批量操作卡片
        top_card, top_lay = make_card((10, 7, 10, 7), 6)
        tbar = QHBoxLayout()
        tbar.addWidget(QLabel("<b>当前样品</b>"))
        self.cmb_sample = QComboBox()
        self.cmb_sample.setMinimumWidth(300)
        self.cmb_sample.currentIndexChanged.connect(self._on_sample_changed)
        tbar.addWidget(self.cmb_sample, 1)

        btn_imp = QPushButton("导入数据 (.txt/.xy/.csv)…")
        btn_imp.clicked.connect(self.import_dialog)
        tbar.addWidget(btn_imp)

        btn_paste = QPushButton("手动粘贴…")
        btn_paste.clicked.connect(self.manual_paste_dialog)
        tbar.addWidget(btn_paste)

        tbar.addWidget(make_vline())

        btn_batch = QPushButton("批量全部拟合")
        btn_batch.clicked.connect(self.batch_fit_all)
        tbar.addWidget(btn_batch)

        btn_exp5 = QPushButton("导出当前报告(5表)…")
        btn_exp5.setProperty("accent", "primary")
        btn_exp5.clicked.connect(self.export_current_report)
        tbar.addWidget(btn_exp5)

        btn_exps = QPushButton("导出多样品对比汇总…")
        btn_exps.clicked.connect(self.export_batch_summary)
        tbar.addWidget(btn_exps)

        top_lay.addLayout(tbar)
        self.waxs_top_card = top_card
        root.addWidget(top_card)

        self.tabs = QTabWidget()
        root.addWidget(self.tabs, 1)

        self._build_waxs_tab()
        self._build_data_tab()
        self.waxs2d_tab = Waxs2DTab(self, export_dir=EXPORT_DIR)
        self.tabs.addTab(self.waxs2d_tab, "2D 彩图与取向度")
        self.ftir_tab = FtirTab(self, data_dir=DATA_DIR, export_dir=EXPORT_DIR)
        self.tabs.addTab(self.ftir_tab, "透射红外 (FTIR)")
        self.tabs.currentChanged.connect(self._on_main_tab_changed)
        self._on_main_tab_changed(self.tabs.currentIndex())

    def _on_main_tab_changed(self, idx: int):
        self.waxs_top_card.setVisible(idx in (0, 1))
        if idx in (0, 1):
            self.refresh_data_tabs()

    def _build_waxs_tab(self):
        page = QWidget()
        lay = QVBoxLayout(page)
        lay.setContentsMargins(10, 8, 10, 8)
        lay.setSpacing(6)

        # ---- 参数控制卡片（两行清晰分组）
        ctrl_card, ctrl_lay = make_card((10, 7, 10, 7), 6)

        r1 = QHBoxLayout()
        r1.addWidget(QLabel("裁切区间 2θ"))
        self.spn_cmin = dspin(0.0, 120.0, self.default_opt.crop_min, 2, 0.5, "°")
        self.spn_cmin.setFixedWidth(82)
        self.spn_cmax = dspin(0.5, 140.0, self.default_opt.crop_max, 2, 0.5, "°")
        self.spn_cmax.setFixedWidth(82)
        r1.addWidget(self.spn_cmin)
        r1.addWidget(QLabel("～"))
        r1.addWidget(self.spn_cmax)

        r1.addWidget(make_vline())
        r1.addWidget(QLabel("基线模式"))
        self.cmb_bl = QComboBox()
        for k, lab in W.BASELINE_MODES.items():
            self.cmb_bl.addItem(lab, k)
        r1.addWidget(self.cmb_bl)

        r1.addWidget(QLabel("宽谱锚点(°)"))
        self.ed_anchors = QLineEdit(self.default_opt.wide_anchors)
        self.ed_anchors.setFixedWidth(145)
        self.ed_anchors.setToolTip("宽谱谷底样条模式下生效：在原谱各锚点 ±0.35° 内取最低点作 PCHIP 保形样条插值")
        r1.addWidget(self.ed_anchors)

        r1.addWidget(make_vline())
        r1.addWidget(QLabel("面积口径"))
        self.cmb_area = QComboBox()
        for k, lab in W.AREA_MODES.items():
            self.cmb_area.addItem(lab, k)
        r1.addWidget(self.cmb_area)

        self.chk_twostep = QCheckBox("两步分步收敛")
        self.chk_twostep.setChecked(self.default_opt.two_step)
        self.chk_twostep.setToolTip("先固定中心 2θ 与 m 收敛峰高和 FWHM，再放开未固定参数收敛（指南 Step 5）")
        r1.addWidget(self.chk_twostep)
        r1.addStretch(1)
        ctrl_lay.addLayout(r1)

        r2 = QHBoxLayout()
        r2.addWidget(QLabel("晶相预设"))
        self.cmb_preset = QComboBox()
        for k, lab in W.PRESET_LABELS.items():
            self.cmb_preset.addItem(lab, k)
        r2.addWidget(self.cmb_preset)

        btn_load_preset = QPushButton("载入预设")
        btn_load_preset.clicked.connect(self.apply_selected_preset)
        r2.addWidget(btn_load_preset)

        btn_reset = QPushButton("初始化参数")
        btn_reset.setToolTip("将当前样品的裁切区间、基线、Scherrer（关闭仪器展宽）及子峰参数全部恢复为默认初始值")
        btn_reset.clicked.connect(self.reset_parameters)
        r2.addWidget(btn_reset)

        r2.addWidget(make_vline())
        r2.addWidget(QLabel("晶相峰统一峰型"))
        self.cmb_cr_func = QComboBox()
        self.cmb_cr_func.addItem("Pearson VII", "pearson7")
        self.cmb_cr_func.addItem("Pseudo-Voigt", "pvoigt")
        btn_apply_func = QPushButton("应用")
        btn_apply_func.clicked.connect(self.apply_crystal_func)
        r2.addWidget(self.cmb_cr_func)
        r2.addWidget(btn_apply_func)

        r2.addWidget(make_vline())
        r2.addWidget(QLabel("Scherrer K"))
        self.spn_k = dspin(0.5, 2.0, self.default_opt.scherrer_k, 3, 0.05)
        self.spn_k.setFixedWidth(72)
        r2.addWidget(self.spn_k)

        r2.addWidget(QLabel("λ"))
        self.spn_lam = dspin(0.01, 1.0, self.default_opt.wavelength_nm, 6, 0.001, " nm")
        self.spn_lam.setFixedWidth(104)
        r2.addWidget(self.spn_lam)

        self.chk_inst = QCheckBox("扣除仪器展宽")
        self.chk_inst.setChecked(False)   # 默认关闭！
        self.chk_inst.setToolTip("默认关闭（不扣除仪器展宽，与 12 页指南一致）。若已测 LaB6/Si 标样，勾选并填入 B_inst 即可自动校正。")
        r2.addWidget(self.chk_inst)

        self.spn_binst = dspin(0.0, 2.0, self.default_opt.b_inst_deg, 3, 0.01, "°")
        self.spn_binst.setFixedWidth(76)
        self.spn_binst.setEnabled(False)
        r2.addWidget(self.spn_binst)

        self.cmb_inst_mode = QComboBox()
        self.cmb_inst_mode.addItem("高斯平方差", "gaussian")
        self.cmb_inst_mode.addItem("洛伦兹线性", "lorentzian")
        self.cmb_inst_mode.setEnabled(False)
        r2.addWidget(self.cmb_inst_mode)
        r2.addStretch(1)
        ctrl_lay.addLayout(r2)
        lay.addWidget(ctrl_card)

        # ---- KPI 摘要卡片
        kpi_card, kpi_lay = make_card((10, 6, 10, 6), 2)
        self.lbl_kpi = QLabel("请拖入 .txt / .xy / .csv / .dat 文件或点击「导入数据」。")
        self.lbl_kpi.setTextFormat(Qt.TextFormat.RichText)
        self.lbl_kpi.setWordWrap(True)
        kpi_lay.addWidget(self.lbl_kpi)
        self.lbl_warn = QLabel("")
        self.lbl_warn.setTextFormat(Qt.TextFormat.RichText)
        self.lbl_warn.setWordWrap(True)
        self.lbl_warn.setVisible(False)
        kpi_lay.addWidget(self.lbl_warn)
        lay.addWidget(kpi_card)

        # ---- 绑定控件变更
        for sp in (self.spn_cmin, self.spn_cmax, self.spn_k, self.spn_lam, self.spn_binst):
            sp.valueChanged.connect(self._on_opt_changed)
        for cb in (self.cmb_bl, self.cmb_area, self.cmb_inst_mode):
            cb.currentIndexChanged.connect(self._on_opt_changed)
        self.chk_twostep.toggled.connect(self._on_opt_changed)
        self.chk_inst.toggled.connect(self._on_inst_toggled)
        self.ed_anchors.editingFinished.connect(self._on_opt_changed)

        # ---- 主绘图 + 可编辑子峰表（可拖拽分隔条）
        vsplit = QSplitter(Qt.Orientation.Vertical)
        vsplit.setChildrenCollapsible(False)

        plot_card, plot_lay = make_card((6, 4, 6, 6), 2)
        self.fig = Figure(figsize=(12, 4.1))
        self.canvas = Canvas(self.fig)
        plot_lay.addWidget(make_toolbar(self.canvas, self))
        plot_lay.addWidget(self.canvas, 1)
        vsplit.addWidget(plot_card)

        bot_card, bot_lay = make_card((8, 6, 8, 6), 5)
        ab = QHBoxLayout()
        btn_fit = QPushButton("分步自动拟合（推荐）")
        btn_fit.setProperty("accent", "primary")
        btn_fit.clicked.connect(lambda: self.run_fit(force_two_step=True))
        ab.addWidget(btn_fit)

        btn_fit1 = QPushButton("单步直接拟合")
        btn_fit1.clicked.connect(lambda: self.run_fit(force_two_step=False))
        ab.addWidget(btn_fit1)

        ab.addWidget(make_vline())
        btn_add = QPushButton("+ 新增子峰")
        btn_add.clicked.connect(self.add_peak_row)
        ab.addWidget(btn_add)

        btn_del = QPushButton("− 删除选中峰")
        btn_del.setProperty("accent", "danger")
        btn_del.clicked.connect(self.delete_peak_row)
        ab.addWidget(btn_del)

        ab.addWidget(make_vline())
        btn_mscan = QPushButton("m 指数敏感性检验 (1/2/4/10)…")
        btn_mscan.clicked.connect(self.open_m_sensitivity)
        ab.addWidget(btn_mscan)

        ab.addStretch(1)
        ab.addWidget(QLabel("<span style='color:#64748b;font-size:11px;'>非晶峰建议固定 18.667°；FWHM 为真实半高宽；触及边界将标 * 提示</span>"))
        bot_lay.addLayout(ab)

        self.pk_cols = [
            "启用", "峰名", "相归属", "峰型",
            "中心2θ(°)", "固定", "下限", "上限",
            "FWHM(°)", "下限", "上限",
            "m / η", "固定m",
            "峰高(归)", "面积(归)", "晶内占比(%)", "Scherrer D(nm)", "Dep.",
        ]
        self.tbl_peaks = new_table(self.pk_cols)
        self.tbl_peaks.setMinimumHeight(185)
        self.tbl_peaks.itemChanged.connect(self._on_peak_item_changed)
        bot_lay.addWidget(self.tbl_peaks, 1)

        vsplit.addWidget(bot_card)
        vsplit.setStretchFactor(0, 5)
        vsplit.setStretchFactor(1, 3)
        vsplit.setSizes([410, 275])
        lay.addWidget(vsplit, 1)

        self.tabs.addTab(page, "WAXS 分峰与晶粒尺寸")

    def _build_data_tab(self):
        inner = QTabWidget()

        # 样品管理 + 跨样品汇总
        pg = QWidget()
        gl = QVBoxLayout(pg)
        hb = QHBoxLayout()
        for txt, fn, acc in (
            ("导入数据…", self.import_dialog, "primary"),
            ("手动粘贴…", self.manual_paste_dialog, ""),
            ("批量全部拟合", self.batch_fit_all, ""),
            ("删除选中样品", self.delete_selected_samples, "danger"),
            ("清空全部", self.clear_all_samples, "danger"),
        ):
            bt = QPushButton(txt)
            if acc:
                bt.setProperty("accent", acc)
            bt.clicked.connect(fn)
            hb.addWidget(bt)
        hb.addWidget(QLabel("  双击「#」列跳回分峰页；双击名称可重命名"))
        hb.addStretch(1)
        gl.addLayout(hb)
        self.tbl_samples = new_table([
            "#", "样品名称", "点数", "2θ 范围(°)", "裁切区间", "基线模式", "已拟合",
            "R²", "χ_v (%)", "非晶 (%)", "F(α)晶内(%)", "F(β)晶内(%)", "F(γ)晶内(%)", "β D(nm)", "诊断/提醒",
        ])
        self.tbl_samples.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
        self.tbl_samples.cellDoubleClicked.connect(self._on_sample_table_dbl)
        self.tbl_samples.itemChanged.connect(self._on_sample_table_edit)
        gl.addWidget(self.tbl_samples)
        inner.addTab(pg, "样品列表管理与对比汇总")

        # 原始数据
        self.tbl_raw = new_table(["序号", "2θ (°)", "原始强度"])
        inner.addTab(self.tbl_raw, "原始数据")

        # 裁切与扣基线
        self.tbl_crop = new_table(["序号", "2θ (°)", "裁切原始强度", "基线", "扣基线强度"])
        inner.addTab(self.tbl_crop, "裁切与扣基线")

        # 面积归一化
        self.tbl_norm = new_table(["序号", "2θ (°)", "扣基线强度", "归一化前总面积 A_tot", "面积归一化强度"])
        inner.addTab(self.tbl_norm, "面积归一化")

        # 分峰逐点曲线
        self.tbl_fitpts = new_table(["2θ (°)", "实测(归一化)", "总拟合(归一化)", "残差(归一化)"])
        inner.addTab(self.tbl_fitpts, "分峰逐点曲线")

        self.inner_tabs = inner
        self.tabs.addTab(inner, "样品与阶段数据预览")

    # ---------------------------------------------------------- 当前样品与同步
    def current_idx(self) -> int | None:
        d = self.cmb_sample.currentData()
        if d is None or not (0 <= int(d) < len(self.recs)):
            return None
        return int(d)

    def current(self) -> tuple[int, W.SampleRecord] | None:
        idx = self.current_idx()
        return None if idx is None else (idx, self.recs[idx])

    def rebuild_sample_combo(self, keep: int | None = None):
        prev = keep if keep is not None else self.cmb_sample.currentData()
        self._busy = True
        self.cmb_sample.clear()
        for i, r in enumerate(self.recs):
            self.cmb_sample.addItem(f"{i + 1:02d}  {r.name}  [{r.n}点, {r.x_min:.1f}°–{r.x_max:.1f}°]", i)
        pos = self.cmb_sample.findData(prev)
        self.cmb_sample.setCurrentIndex(pos if pos >= 0 else (0 if self.recs else -1))
        self._busy = False

    def _sync_controls_from_sample(self):
        cur = self.current()
        opt = cur[1].options if cur is not None else self.default_opt
        self._busy = True
        self.spn_cmin.setValue(opt.crop_min)
        self.spn_cmax.setValue(opt.crop_max)
        self.cmb_bl.setCurrentIndex(max(0, self.cmb_bl.findData(opt.baseline_mode)))
        self.ed_anchors.setText(opt.wide_anchors)
        self.ed_anchors.setEnabled(opt.baseline_mode == "wide_spline")
        self.cmb_area.setCurrentIndex(max(0, self.cmb_area.findData(opt.area_mode)))
        self.chk_twostep.setChecked(opt.two_step)
        self.cmb_preset.setCurrentIndex(max(0, self.cmb_preset.findData(opt.preset_key)))
        self.spn_k.setValue(opt.scherrer_k)
        self.spn_lam.setValue(opt.wavelength_nm)
        self.chk_inst.setChecked(opt.use_inst_broadening)
        self.spn_binst.setValue(opt.b_inst_deg)
        self.cmb_inst_mode.setCurrentIndex(max(0, self.cmb_inst_mode.findData(opt.inst_mode)))
        self.spn_binst.setEnabled(opt.use_inst_broadening)
        self.cmb_inst_mode.setEnabled(opt.use_inst_broadening)
        self._busy = False

    def _on_sample_changed(self, _):
        if self._busy:
            return
        self._sync_controls_from_sample()
        self.refresh_all()

    def _on_inst_toggled(self, on: bool):
        self.spn_binst.setEnabled(on)
        self.cmb_inst_mode.setEnabled(on)
        self._on_opt_changed()

    def _on_opt_changed(self, *_):
        if self._busy:
            return
        self.ed_anchors.setEnabled(self.cmb_bl.currentData() == "wide_spline")
        opt = W.WaxsOptions(
            crop_min=self.spn_cmin.value(),
            crop_max=self.spn_cmax.value(),
            baseline_mode=self.cmb_bl.currentData(),
            wide_anchors=self.ed_anchors.text().strip() or W.DEFAULT_WIDE_ANCHORS,
            area_mode=self.cmb_area.currentData(),
            two_step=self.chk_twostep.isChecked(),
            scherrer_k=self.spn_k.value(),
            wavelength_nm=self.spn_lam.value(),
            use_inst_broadening=self.chk_inst.isChecked(),
            b_inst_deg=self.spn_binst.value(),
            inst_mode=self.cmb_inst_mode.currentData(),
            preset_key=self.cmb_preset.currentData(),
        )
        self.default_opt = opt
        self.save_settings()
        cur = self.current()
        if cur is not None:
            idx, rec = cur
            rec.options = opt
            self.save_records()
            # 更改预处理或 Scherrer 参数后自动重算预览（若已有拟合结果则刷新重算）
            if idx in self.results:
                try:
                    self.results[idx] = W.fit_waxs_peaks(rec, rec.options, rec.peaks)
                except Exception:
                    self.results.pop(idx, None)
        self.refresh_all()

    # ---------------------------------------------------------- 预设、峰操作与拟合
    def apply_selected_preset(self):
        cur = self.current()
        if cur is None:
            return
        idx, rec = cur
        pkey = self.cmb_preset.currentData()
        rec.options.preset_key = pkey
        rec.peaks = W.make_preset(pkey)
        self.results.pop(idx, None)
        self.save_records()
        self.refresh_all()
        self.statusBar().showMessage(f"已为 {rec.name} 载入「{W.PRESET_LABELS[pkey]}」，点击「分步自动拟合」即可收敛。")

    def reset_parameters(self):
        """一键初始化当前样品的预处理、Scherrer（默认关闭仪器展宽）及所选预设的子峰初值/上下限。"""
        pkey = self.cmb_preset.currentData() or "preset_bg4"
        fresh_opt = W.WaxsOptions(preset_key=pkey)
        self.default_opt = fresh_opt
        self.save_settings()
        cur = self.current()
        if cur is not None:
            idx, rec = cur
            rec.options = W.WaxsOptions(preset_key=pkey)
            rec.peaks = W.make_preset(pkey)
            self.results.pop(idx, None)
            self.save_records()
        self._sync_controls_from_sample()
        self.refresh_all()
        self.statusBar().showMessage(
            f"已初始化全部参数为默认值（12°–25°、贴底直线、仪器展宽关闭、{W.PRESET_LABELS[pkey]}）。"
        )

    def apply_crystal_func(self):
        cur = self.current()
        if cur is None:
            return
        idx, rec = cur
        fk = self.cmb_cr_func.currentData()
        for p in rec.peaks:
            if p.phase != "Amorphous":
                p.func = fk
                if fk == "pvoigt":
                    p.m, p.m_min, p.m_max, p.fix_m = 0.5, 0.0, 1.0, False
                else:
                    p.m, p.m_min, p.m_max, p.fix_m = 2.0, 0.8, 10.0, True
        self.save_records()
        if idx in self.results:
            self.run_fit()
        else:
            self.refresh_all()

    def add_peak_row(self):
        cur = self.current()
        if cur is None:
            return
        idx, rec = cur
        rec.peaks.append(W.PeakSpec(
            enabled=True, name=f"晶相峰-{len(rec.peaks) + 1}", phase="α", func="pearson7",
            xc=20.11, xc_min=19.80, xc_max=20.40, fix_xc=False,
            fwhm=0.80, fwhm_min=0.25, fwhm_max=2.00, fix_fwhm=False,
            m=2.0, m_min=0.8, m_max=10.0, fix_m=True,
        ))
        self.results.pop(idx, None)
        self.save_records()
        self.refresh_all()

    def delete_peak_row(self):
        cur = self.current()
        if cur is None:
            return
        idx, rec = cur
        rows = sorted({ix.row() for ix in self.tbl_peaks.selectionModel().selectedRows()}, reverse=True)
        if not rows:
            return
        if len(rec.peaks) - len(rows) < 1:
            QMessageBox.information(self, "提示", "至少保留 1 个子峰。")
            return
        for r in rows:
            del rec.peaks[r]
        self.results.pop(idx, None)
        self.save_records()
        self.refresh_all()

    def run_fit(self, force_two_step: bool | None = None):
        cur = self.current()
        if cur is None:
            return
        idx, rec = cur
        opt = W.WaxsOptions.from_json(rec.options.to_json())
        if force_two_step is not None:
            opt.two_step = force_two_step
        QApplication.setOverrideCursor(Qt.CursorShape.WaitCursor)
        try:
            res = W.fit_waxs_peaks(rec, opt, rec.peaks)
            self.results[idx] = res
            self.statusBar().showMessage(
                f"拟合完成：{rec.name} · R²={res.r2:.5f} · χ_v={res.chi_v_pct:.2f}% · 迭代 {res.nfev} 次"
            )
        except Exception as ex:
            QMessageBox.warning(self, "拟合失败", str(ex))
        finally:
            QApplication.restoreOverrideCursor()
        self.refresh_all()

    def batch_fit_all(self):
        if not self.recs:
            return
        QApplication.setOverrideCursor(Qt.CursorShape.WaitCursor)
        ok_n = 0
        errs = []
        try:
            for idx, rec in enumerate(self.recs):
                try:
                    self.results[idx] = W.fit_waxs_peaks(rec, rec.options, rec.peaks)
                    ok_n += 1
                except Exception as ex:
                    errs.append(f"{rec.name}: {ex}")
        finally:
            QApplication.restoreOverrideCursor()
        self.refresh_all()
        msg = f"批量拟合完成：成功 {ok_n}/{len(self.recs)} 个样品。"
        if errs:
            QMessageBox.warning(self, "部分样品拟合失败", "\n".join(errs))
        self.statusBar().showMessage(msg)

    def open_m_sensitivity(self):
        cur = self.current()
        if cur is None:
            return
        _, rec = cur
        QApplication.setOverrideCursor(Qt.CursorShape.WaitCursor)
        try:
            rows = W.scan_pearson_m(rec, (1.0, 2.0, 4.0, 10.0))
        except Exception as ex:
            QMessageBox.warning(self, "敏感性检验失败", str(ex))
            return
        finally:
            QApplication.restoreOverrideCursor()
        dlg = MSensitivityDialog(self, rec, rows, self._export_simple)
        dlg.exec()

    # ---------------------------------------------------------- 刷新显示
    def refresh_all(self):
        self.refresh_waxs_kpi_and_plot()
        self.populate_peaks_table()
        self.refresh_data_tabs()

    def _safe_prep(self, rec: W.SampleRecord):
        try:
            return W.preprocess_waxs(rec.x, rec.y, rec.options), None
        except Exception as ex:
            return None, str(ex)

    def refresh_waxs_kpi_and_plot(self):
        self.fig.clear()
        cur = self.current()
        if cur is None:
            self.lbl_kpi.setText("无样品。请拖入 .txt / .xy / .csv / .dat 文件或点击「导入数据」。")
            self.lbl_warn.setVisible(False)
            self.canvas.draw_idle()
            return
        idx, rec = cur
        res = self.results.get(idx)
        prep, err = (res.prep, None) if res is not None else self._safe_prep(rec)
        if err is not None:
            self.lbl_kpi.setText(f"<span style='color:#b91c1c;'><b>预处理异常：</b>{err}</span>")
            self.lbl_warn.setVisible(False)
            self.canvas.draw_idle()
            return

        # KPI 摘要条
        inst_tag = f"已扣 B_inst={rec.options.b_inst_deg:g}°" if rec.options.use_inst_broadening else "未扣仪器展宽"
        if res is None:
            self.lbl_kpi.setText(
                f"<b>{rec.name}</b>　{rec.n} 点 ({rec.x_min:.2f}°–{rec.x_max:.2f}°)　｜　"
                f"裁切 {rec.options.crop_min:g}°–{rec.options.crop_max:g}° ({len(prep.x_crop)} 点)　｜　"
                f"A_tot = <b>{prep.area_before_norm:.4f}</b>　｜　{inst_tag}　｜　"
                f"<span style='color:#2b5f75;'>点击下方「分步自动拟合（推荐）」开始分峰计算</span>"
            )
            if prep.warnings:
                self.lbl_warn.setText("<span style='color:#b45309;'><b>提示：</b>" + "；".join(prep.warnings) + "</span>")
                self.lbl_warn.setVisible(True)
            else:
                self.lbl_warn.setVisible(False)
        else:
            bp = next((pk for pk in res.peaks if pk.phase == "β"), None)
            bp_s = f"β 主峰 D = <b>{bp.d_scherrer_nm:.2f}{' *' if bp.hit_fwhm_bound else ''} nm</b>" if (bp and np.isfinite(bp.d_scherrer_nm)) else "β D = —"
            fa = res.phase_in_cr_pct.get("α", float("nan"))
            fb = res.phase_in_cr_pct.get("β", float("nan"))
            fg = res.phase_in_cr_pct.get("γ", float("nan"))
            self.lbl_kpi.setText(
                f"<b>{rec.name}</b>　｜　"
                f"体积结晶度 χ_v = <span style='color:#1d4658;font-size:13px;'><b>{res.chi_v_pct:.2f}%</b></span>　｜　"
                f"非晶 = <b>{res.amorphous_pct:.2f}%</b>　｜　"
                f"晶内含量(不含非晶)：F(α) = <b>{fmt(fa, 4)}%</b> · "
                f"F(β) = <b>{fmt(fb, 4)}%</b> · "
                f"F(γ) = <b>{fmt(fg, 4)}%</b>　｜　"
                f"{bp_s}　｜　"
                f"R² = <b>{res.r2:.5f}</b> · RMSE = {res.rmse_norm:.5f} · {inst_tag}"
            )
            if res.warnings:
                self.lbl_warn.setText("<span style='color:#b45309;'><b>诊断提醒：</b>" + "；".join(res.warnings) + "</span>")
                self.lbl_warn.setVisible(True)
            else:
                self.lbl_warn.setText("<span style='color:#1e6f3d;'><b>诊断：</b>未发现边界碰撞或强共线性异常。</span>")
                self.lbl_warn.setVisible(True)

        # 左侧原谱 + 基线检查，右侧分峰拟合 + 残差
        gs = GridSpec(2, 2, figure=self.fig, width_ratios=[1.0, 1.85], height_ratios=[3.6, 1.1], hspace=0.14, wspace=0.22)
        ax_raw = self.fig.add_subplot(gs[:, 0])
        ax_fit = self.fig.add_subplot(gs[0, 1])
        ax_res = self.fig.add_subplot(gs[1, 1], sharex=ax_fit)

        # 左图：原始谱 + 裁切高亮 + 基线
        ax_raw.plot(prep.x_raw, prep.y_raw, c="#475569", lw=1.2, label="原始谱")
        ax_raw.axvspan(rec.options.crop_min, rec.options.crop_max, color="#dcebf3", alpha=0.55, label="裁切区间")
        if prep.mode != "none":
            m_vis = (prep.x_raw >= max(prep.x_raw[0], rec.options.crop_min - 5.0)) & (prep.x_raw <= min(prep.x_raw[-1], rec.options.crop_max + 5.0))
            ax_raw.plot(prep.x_raw[m_vis], prep.base_full[m_vis], c="#d6531e", lw=1.3, ls="--", label="基线")
            if prep.anchors_used:
                ax_raw.scatter([a[0] for a in prep.anchors_used], [a[1] for a in prep.anchors_used],
                               s=24, c="#d6531e", zorder=5, label="锚点")
        ax_raw.set_xlim(max(prep.x_raw[0], rec.options.crop_min - 5.0), min(prep.x_raw[-1], rec.options.crop_max + 8.0))
        m_y = (prep.x_raw >= ax_raw.get_xlim()[0]) & (prep.x_raw <= ax_raw.get_xlim()[1])
        if np.any(m_y):
            ymax = float(np.max(prep.y_raw[m_y]))
            ymin = float(min(np.min(prep.y_raw[m_y]), np.min(prep.baseline)))
            pad = 0.08 * (ymax - ymin or 1.0)
            ax_raw.set_ylim(ymin - pad, ymax + pad)
        ax_raw.set_xlabel("2θ (°)")
        ax_raw.set_ylabel("原始强度")
        ax_raw.set_title("原始谱与基线检查", fontsize=10)
        style_axes(ax_raw)
        ax_raw.legend(fontsize=7.5, loc="upper right")

        # 右上图：面积归一化数据 + 分峰结果
        ax_fit.plot(prep.x_crop, prep.y_norm, c="#334155", lw=1.4, label="实测 (归一化)")
        if res is not None:
            ax_fit.plot(prep.x_crop, res.y_fit_norm, c="#111827", lw=1.2, ls="--", label=f"总拟合 (R2={res.r2:.4f})")
            for pk in res.peaks:
                col = PHASE_COLORS.get(pk.phase, "#64748b")
                if pk.phase == "Amorphous":
                    ax_fit.fill_between(prep.x_crop, 0.0, pk.curve_norm, color=col, alpha=0.14)
                    ax_fit.plot(prep.x_crop, pk.curve_norm, c=col, lw=1.3, label=f"非晶 (全谱{pk.area_pct:.1f}%)")
                else:
                    lbl = f"{pk.name} (晶内{pk.area_in_cr_pct:.1f}%)" if np.isfinite(pk.area_in_cr_pct) else pk.name
                    ax_fit.plot(prep.x_crop, pk.curve_norm, c=col, lw=1.25, label=lbl)
            ax_res.plot(prep.x_crop, res.resid_norm, c="#64748b", lw=1.0)
            ax_res.axhline(0.0, c="#cbd5e1", lw=0.8)
            ax_res.set_ylabel("残差")
        else:
            ax_res.axhline(0.0, c="#cbd5e1", lw=0.8)
            ax_res.text(0.5, 0.5, "尚未拟合", transform=ax_res.transAxes, ha="center", va="center", color="#94a3b8", fontsize=9)
            ax_res.set_ylabel("残差")

        ax_fit.set_ylabel("归一化强度 (总面积=1)")
        ax_fit.set_title(f"{rec.name} · 面积归一化与混合分峰", fontsize=10)
        style_axes(ax_fit)
        ax_fit.legend(fontsize=7.2, ncol=2, loc="upper left")
        ax_fit.tick_params(labelbottom=False)
        ax_res.set_xlabel("2θ (°)")
        style_axes(ax_res)

        self.fig.subplots_adjust(left=0.065, right=0.985, top=0.91, bottom=0.12)
        self.canvas.draw_idle()

    def populate_peaks_table(self):
        t = self.tbl_peaks
        self._busy = True
        t.setRowCount(0)
        cur = self.current()
        if cur is None:
            self._busy = False
            return
        idx, rec = cur
        res = self.results.get(idx)
        # 按峰序匹配拟合结果（以 enabled 顺序对应）
        fit_map: dict[int, W.PeakFitItem] = {}
        if res is not None:
            en_idx = [i for i, p in enumerate(rec.peaks) if p.enabled]
            for pk_row, fi in zip(en_idx, res.peaks):
                fit_map[pk_row] = fi

        t.setRowCount(len(rec.peaks))
        for r_i, p in enumerate(rec.peaks):
            fi = fit_map.get(r_i)
            # 启用
            cb_en = QCheckBox()
            cb_en.setChecked(p.enabled)
            cb_en.stateChanged.connect(lambda st, row=r_i: self._peak_flag_changed(row, "enabled", st == Qt.CheckState.Checked.value))
            w_en = QWidget()
            hl = QHBoxLayout(w_en)
            hl.setContentsMargins(0, 0, 0, 0)
            hl.setAlignment(Qt.AlignmentFlag.AlignCenter)
            hl.addWidget(cb_en)
            t.setCellWidget(r_i, 0, w_en)

            t.setItem(r_i, 1, QTableWidgetItem(p.name))

            cmb_ph = QComboBox()
            for ph in W.PHASE_LIST:
                cmb_ph.addItem(ph, ph)
            cmb_ph.setCurrentIndex(max(0, cmb_ph.findData(p.phase)))
            cmb_ph.currentIndexChanged.connect(lambda _, row=r_i, box=cmb_ph: self._peak_combo_changed(row, "phase", box.currentData()))
            t.setCellWidget(r_i, 2, cmb_ph)

            cmb_fn = QComboBox()
            for fk, flab in W.FUNC_LABELS.items():
                cmb_fn.addItem(flab, fk)
            cmb_fn.setCurrentIndex(max(0, cmb_fn.findData(p.func)))
            cmb_fn.currentIndexChanged.connect(lambda _, row=r_i, box=cmb_fn: self._peak_combo_changed(row, "func", box.currentData()))
            t.setCellWidget(r_i, 3, cmb_fn)

            xc_val = fi.xc if fi else p.xc
            fwhm_val = fi.fwhm_obs if fi else p.fwhm
            m_val = fi.m if fi else p.m

            it_xc = QTableWidgetItem(f"{xc_val:.4f}")
            it_xc.setTextAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
            t.setItem(r_i, 4, it_xc)

            cb_fxc = QCheckBox()
            cb_fxc.setChecked(p.fix_xc)
            cb_fxc.stateChanged.connect(lambda st, row=r_i: self._peak_flag_changed(row, "fix_xc", st == Qt.CheckState.Checked.value))
            w_fxc = QWidget()
            h2 = QHBoxLayout(w_fxc)
            h2.setContentsMargins(0, 0, 0, 0)
            h2.setAlignment(Qt.AlignmentFlag.AlignCenter)
            h2.addWidget(cb_fxc)
            t.setCellWidget(r_i, 5, w_fxc)

            for c_i, val in ((6, p.xc_min), (7, p.xc_max), (8, fwhm_val), (9, p.fwhm_min), (10, p.fwhm_max), (11, m_val)):
                txt = "—" if (c_i == 11 and p.func == "gauss") else f"{val:.4f}" if c_i in (4, 8) else f"{val:g}"
                it = QTableWidgetItem(txt)
                it.setTextAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
                if fi and c_i == 8 and fi.hit_fwhm_bound:
                    it.setForeground(QBrush(QColor("#92400e")))
                    it.setBackground(QBrush(QColor("#fef3c7")))
                    it.setText(f"{fwhm_val:.4f}*")
                if c_i == 11 and p.func == "gauss":
                    it.setFlags(it.flags() & ~Qt.ItemFlag.ItemIsEditable)
                t.setItem(r_i, c_i, it)

            cb_fm = QCheckBox()
            cb_fm.setChecked(p.fix_m or p.func == "gauss")
            cb_fm.setEnabled(p.func != "gauss")
            cb_fm.stateChanged.connect(lambda st, row=r_i: self._peak_flag_changed(row, "fix_m", st == Qt.CheckState.Checked.value))
            w_fm = QWidget()
            h3 = QHBoxLayout(w_fm)
            h3.setContentsMargins(0, 0, 0, 0)
            h3.setAlignment(Qt.AlignmentFlag.AlignCenter)
            h3.addWidget(cb_fm)
            t.setCellWidget(r_i, 12, w_fm)

            if fi is not None:
                d_txt = "—" if fi.phase == "Amorphous" else (
                    f"{fi.d_scherrer_nm:.2f}{'*' if fi.hit_fwhm_bound else ''}" if np.isfinite(fi.d_scherrer_nm) else (fi.scherrer_note or "—")
                )
                d_fg = "#92400e" if fi.hit_fwhm_bound else ("#1d4658" if np.isfinite(fi.d_scherrer_nm) else None)
                d_bg = "#fef3c7" if fi.hit_fwhm_bound else None
                t.setItem(r_i, 13, ro_item(f"{fi.h_norm:.4f}"))
                t.setItem(r_i, 14, ro_item(f"{fi.area_used_norm:.4f}"))
                if fi.phase == "Amorphous":
                    it_pct = ro_item(f"非晶 {fi.area_pct:.2f}%", fg="#2a7a4b")
                    it_pct.setToolTip(f"非晶相占全谱总面积：{fi.area_pct:.2f}%（不计入晶内各相含量分母）")
                else:
                    it_pct = ro_item(f"{fi.area_in_cr_pct:.2f}%" if np.isfinite(fi.area_in_cr_pct) else "—", bold=True)
                    it_pct.setToolTip(f"晶区内占比（不含非晶）：{fi.area_in_cr_pct:.2f}%\n占全谱总面积：{fi.area_pct:.2f}%")
                t.setItem(r_i, 15, it_pct)
                t.setItem(r_i, 16, ro_item(d_txt, bold=(fi.phase != "Amorphous"), fg=d_fg, bg=d_bg))
                dep_fg = "#b91c1c" if fi.max_dependency > 0.99 else None
                t.setItem(r_i, 17, ro_item(f"{fi.max_dependency:.4f}", fg=dep_fg))
            else:
                for c_i in range(13, 18):
                    t.setItem(r_i, c_i, ro_item("—"))
        self._busy = False

    def _peak_flag_changed(self, row: int, attr: str, val: bool):
        cur = self.current()
        if cur is None or self._busy:
            return
        idx, rec = cur
        setattr(rec.peaks[row], attr, val)
        self.results.pop(idx, None)
        self.save_records()

    def _peak_combo_changed(self, row: int, attr: str, val: str):
        cur = self.current()
        if cur is None or self._busy:
            return
        idx, rec = cur
        p = rec.peaks[row]
        setattr(p, attr, val)
        if attr == "func":
            if val == "pvoigt":
                p.m, p.m_min, p.m_max, p.fix_m = 0.5, 0.0, 1.0, False
            elif val == "pearson7":
                p.m, p.m_min, p.m_max, p.fix_m = 2.0, 0.8, 10.0, True
            else:
                p.fix_m = True
        self.results.pop(idx, None)
        self.save_records()
        self.populate_peaks_table()

    def _on_peak_item_changed(self, it: QTableWidgetItem):
        if self._busy:
            return
        cur = self.current()
        if cur is None:
            return
        idx, rec = cur
        r, c = it.row(), it.column()
        p = rec.peaks[r]
        txt = it.text().strip().rstrip("*")
        try:
            if c == 1:
                p.name = txt or p.name
            elif c in (4, 6, 7, 8, 9, 10, 11):
                if c == 11 and p.func == "gauss":
                    return
                v = float(txt)
                if c == 4:
                    p.xc = v
                elif c == 6:
                    p.xc_min = v
                elif c == 7:
                    p.xc_max = v
                elif c == 8:
                    p.fwhm = max(0.05, v)
                elif c == 9:
                    p.fwhm_min = max(0.05, v)
                elif c == 10:
                    p.fwhm_max = max(0.05, v)
                elif c == 11:
                    p.m = v
        except ValueError:
            self.statusBar().showMessage("输入的数值无效，已还原。")
            self.populate_peaks_table()
            return
        self.results.pop(idx, None)
        self.save_records()

    # ---------------------------------------------------------- 数据预览与管理页
    def refresh_data_tabs(self):
        # 样品管理表始终更新
        self._busy = True
        ts = self.tbl_samples
        ts.setRowCount(len(self.recs))
        for i, rec in enumerate(self.recs):
            res = self.results.get(i)
            bp = next((pk for pk in res.peaks if pk.phase == "β"), None) if res else None
            cells = [
                ro_item(str(i + 1)),
                QTableWidgetItem(rec.name),
                ro_item(str(rec.n)),
                ro_item(f"{rec.x_min:.2f}–{rec.x_max:.2f}"),
                ro_item(f"{rec.options.crop_min:g}–{rec.options.crop_max:g}"),
                ro_item(W.BASELINE_MODES.get(rec.options.baseline_mode, rec.options.baseline_mode), right=False),
                ro_item("是" if res else "否", right=False, fg="#1e6f3d" if res else "#94a3b8"),
                ro_item(f"{res.r2:.5f}" if res else "—"),
                ro_item(f"{res.chi_v_pct:.2f}%" if res else "—", bold=bool(res)),
                ro_item(f"{res.amorphous_pct:.2f}%" if res else "—"),
                ro_item(f"{res.phase_in_cr_pct.get('α', float('nan')):.2f}%" if (res and np.isfinite(res.phase_in_cr_pct.get("α", float("nan")))) else "—"),
                ro_item(f"{res.phase_in_cr_pct.get('β', float('nan')):.2f}%" if (res and np.isfinite(res.phase_in_cr_pct.get("β", float("nan")))) else "—"),
                ro_item(f"{res.phase_in_cr_pct.get('γ', float('nan')):.2f}%" if (res and np.isfinite(res.phase_in_cr_pct.get("γ", float("nan")))) else "—"),
                ro_item(f"{bp.d_scherrer_nm:.2f}" if (bp and np.isfinite(bp.d_scherrer_nm)) else "—"),
                ro_item("；".join(res.warnings) if (res and res.warnings) else ("无异常" if res else "待拟合"), right=False),
            ]
            for c_i, item in enumerate(cells):
                ts.setItem(i, c_i, item)
        self._busy = False

        if self.tabs.currentIndex() != 1:
            return
        cur = self.current()
        if cur is None:
            for t in (self.tbl_raw, self.tbl_crop, self.tbl_norm, self.tbl_fitpts):
                t.setRowCount(0)
            return
        idx, rec = cur
        res = self.results.get(idx)
        prep, _ = (res.prep, None) if res is not None else self._safe_prep(rec)
        sub_idx = self.inner_tabs.currentIndex()

        if sub_idx == 1:
            self._fill_numeric_table(self.tbl_raw, np.column_stack([np.arange(1, rec.n + 1), rec.x, rec.y]))
        elif sub_idx == 2 and prep is not None:
            self._fill_numeric_table(self.tbl_crop, np.column_stack([np.arange(1, len(prep.x_crop) + 1), prep.x_crop, prep.y_crop_raw, prep.baseline, prep.y_sub]))
        elif sub_idx == 3 and prep is not None:
            af = np.full(len(prep.x_crop), prep.area_before_norm)
            self._fill_numeric_table(self.tbl_norm, np.column_stack([np.arange(1, len(prep.x_crop) + 1), prep.x_crop, prep.y_sub, af, prep.y_norm]))
        elif sub_idx == 4 and res is not None:
            cols = ["2θ (°)", "实测(归一化)", "总拟合(归一化)", "残差(归一化)"] + [f"P{pk.index} {pk.name}" for pk in res.peaks]
            self.tbl_fitpts.setColumnCount(len(cols))
            self.tbl_fitpts.setHorizontalHeaderLabels(cols)
            mat = np.column_stack([prep.x_crop, res.y_norm if hasattr(res, "y_norm") else prep.y_norm, res.y_fit_norm, res.resid_norm] + [pk.curve_norm for pk in res.peaks])
            self._fill_numeric_table(self.tbl_fitpts, mat)
        elif sub_idx == 4:
            self.tbl_fitpts.setRowCount(0)

    def _fill_numeric_table(self, tbl: QTableWidget, arr: np.ndarray):
        tbl.setUpdatesEnabled(False)
        tbl.setRowCount(len(arr))
        for r_i in range(len(arr)):
            for c_i in range(arr.shape[1]):
                val = arr[r_i, c_i]
                tbl.setItem(r_i, c_i, ro_item(f"{int(val)}" if (c_i == 0 and tbl is not self.tbl_fitpts) else f"{val:.6g}"))
        tbl.setUpdatesEnabled(True)

    def _on_sample_table_dbl(self, row: int, col: int):
        if col == 0 and 0 <= row < len(self.recs):
            self.cmb_sample.setCurrentIndex(self.cmb_sample.findData(row))
            self.tabs.setCurrentIndex(0)

    def _on_sample_table_edit(self, it: QTableWidgetItem):
        if self._busy or it.column() != 1:
            return
        row = it.row()
        if 0 <= row < len(self.recs):
            self.recs[row].name = it.text().strip() or self.recs[row].name
            self.save_records()
            self.rebuild_sample_combo(row)

    # ---------------------------------------------------------- 导入 / 删除 / 拖放
    def import_dialog(self):
        paths, _ = QFileDialog.getOpenFileNames(
            self, "选择 WAXS / XRD 数据文件", str(APP_DIR.parent),
            "光谱/衍射数据 (*.txt *.xy *.csv *.dat);;所有文件 (*)"
        )
        if paths:
            self.import_files(paths)

    def import_files(self, paths: list[str]):
        have = {r.key() for r in self.recs}
        added = skipped = 0
        first_new = None
        for p in paths:
            try:
                rec = W.parse_spectrum_file(p, self.default_opt)
            except Exception as ex:
                QMessageBox.warning(self, "导入失败", f"{Path(p).name}\n{ex}")
                continue
            if rec.key() in have:
                skipped += 1
                continue
            have.add(rec.key())
            self.recs.append(rec)
            idx = len(self.recs) - 1
            if first_new is None:
                first_new = idx
            added += 1
        if added:
            self.save_records()
            self.rebuild_sample_combo(first_new)
            self._sync_controls_from_sample()
            self.refresh_all()
        self.statusBar().showMessage(f"导入 {added} 个样品，跳过重复 {skipped} 个。")

    def manual_paste_dialog(self):
        dlg = ManualPasteDialog(self, len(self.recs) + 1)
        while dlg.exec():
            try:
                rec = dlg.build_record(self.default_opt)
            except Exception as ex:
                QMessageBox.warning(self, "数据格式有误", str(ex))
                continue
            self.recs.append(rec)
            self.save_records()
            self.rebuild_sample_combo(len(self.recs) - 1)
            self._sync_controls_from_sample()
            self.refresh_all()
            break

    def delete_selected_samples(self):
        rows = sorted({ix.row() for ix in self.tbl_samples.selectionModel().selectedRows()}, reverse=True)
        if not rows:
            return
        if QMessageBox.question(self, "删除样品", f"删除选中的 {len(rows)} 个样品？") != QMessageBox.StandardButton.Yes:
            return
        for r in rows:
            del self.recs[r]
        self.results.clear()
        self.save_records()
        self.rebuild_sample_combo()
        self._sync_controls_from_sample()
        self.refresh_all()

    def clear_all_samples(self):
        if self.recs and QMessageBox.question(self, "清空", "清空全部样品记录？") == QMessageBox.StandardButton.Yes:
            self.recs.clear()
            self.results.clear()
            self.save_records()
            self.rebuild_sample_combo()
            self.refresh_all()

    def dragEnterEvent(self, e):
        if e.mimeData().hasUrls():
            e.acceptProposedAction()

    def dropEvent(self, e):
        paths = [u.toLocalFile() for u in e.mimeData().urls() if u.isLocalFile()]
        if not paths:
            return
        paths_2d = [p for p in paths if Path(p).suffix.lower() in (".ctxti", ".edf")]
        paths_ftir = [
            p for p in paths
            if p not in paths_2d and (Path(p).suffix.lower() == ".dpt" or F.is_opus_file(p))
        ]
        paths_other = [p for p in paths if p not in paths_2d and p not in paths_ftir]
        if paths_2d:
            self.waxs2d_tab.import_2d_files(paths_2d)
            self.tabs.setCurrentIndex(2)
            self.waxs2d_tab.subtabs.setCurrentIndex(0)
        if paths_ftir:
            self.ftir_tab.import_files(paths_ftir)
            self.tabs.setCurrentIndex(3)
        if paths_other:
            cur_tab = self.tabs.currentIndex()
            if cur_tab == 3:
                self.ftir_tab.import_files(paths_other)
            elif cur_tab == 2 and self.waxs2d_tab.subtabs.currentIndex() == 1:
                self.waxs2d_tab.import_orientation_files(paths_other)
            else:
                self.import_files(paths_other)
                self.tabs.setCurrentIndex(0)

    # ---------------------------------------------------------- 导出
    def _export_simple(self, header, rows, default_name):
        EXPORT_DIR.mkdir(exist_ok=True)
        path, sel = QFileDialog.getSaveFileName(self, "导出表格", str(EXPORT_DIR / default_name), "Excel (*.xlsx);;CSV (*.csv)")
        if not path:
            return
        p = Path(path)
        if p.suffix.lower() not in (".xlsx", ".csv"):
            p = p.with_suffix(".xlsx" if "xlsx" in sel else ".csv")
        try:
            if p.suffix.lower() == ".csv":
                W.write_csv(p, header, rows)
            else:
                from openpyxl import Workbook
                wb = Workbook()
                ws = wb.active
                ws.title = "data"
                ws.append(list(header))
                for r in rows:
                    ws.append([None if (isinstance(x, (float, np.floating)) and not np.isfinite(x)) else x for x in r])
                wb.save(p)
            self.statusBar().showMessage(f"已导出：{p}")
        except Exception as ex:
            QMessageBox.warning(self, "导出失败", str(ex))

    def export_current_report(self):
        cur = self.current()
        if cur is None:
            return
        idx, rec = cur
        res = self.results.get(idx)
        if res is None:
            if QMessageBox.question(self, "提示", "当前样品尚未拟合，是否立即执行分步拟合后导出？") != QMessageBox.StandardButton.Yes:
                return
            self.run_fit(force_two_step=True)
            res = self.results.get(idx)
            if res is None:
                return
        EXPORT_DIR.mkdir(exist_ok=True)
        default_fn = f"{rec.name}_WAXS_5sheet_report.xlsx"
        path, _ = QFileDialog.getSaveFileName(self, "导出当前样品完整报告 (5表 Excel)", str(EXPORT_DIR / default_fn), "Excel (*.xlsx)")
        if not path:
            return
        p = Path(path)
        if p.suffix.lower() != ".xlsx":
            p = p.with_suffix(".xlsx")
        try:
            W.write_waxs_report_xlsx(p, rec, res)
            self.statusBar().showMessage(f"已导出 5 表 Excel 报告：{p}")
        except Exception as ex:
            QMessageBox.warning(self, "导出失败", str(ex))

    def export_batch_summary(self):
        if not self.recs:
            return
        EXPORT_DIR.mkdir(exist_ok=True)
        path, _ = QFileDialog.getSaveFileName(
            self, "导出多样品对比汇总", str(EXPORT_DIR / "WAXS_multi_sample_summary.xlsx"), "Excel (*.xlsx)"
        )
        if not path:
            return
        p = Path(path)
        if p.suffix.lower() != ".xlsx":
            p = p.with_suffix(".xlsx")
        try:
            pairs = [(rec, self.results.get(i)) for i, rec in enumerate(self.recs)]
            W.write_batch_summary_xlsx(p, pairs)
            self.statusBar().showMessage(f"已导出多样品汇总：{p}")
        except Exception as ex:
            QMessageBox.warning(self, "导出失败", str(ex))


def main():
    if sys.stdout is None:
        sys.stdout = open(os.devnull, "w", encoding="utf-8")
    if sys.stderr is None:
        sys.stderr = open(os.devnull, "w", encoding="utf-8")
    DATA_DIR.mkdir(exist_ok=True)

    def hook(et, ev, tb):
        msg = "".join(traceback.format_exception(et, ev, tb))
        (DATA_DIR / "error.log").write_text(msg, encoding="utf-8")
        QMessageBox.critical(None, "程序错误", msg[-1500:])

    sys.excepthook = hook
    app = QApplication(sys.argv)
    app.setFont(QFont("Microsoft YaHei", 9))
    app.setStyleSheet(APP_QSS)
    w = MainWindow()
    w.show()
    if len(sys.argv) > 1:
        files = [a for a in sys.argv[1:] if Path(a).is_file()]
        if files:
            ftir_fs = [a for a in files if Path(a).suffix.lower() == ".dpt" or F.is_opus_file(a)]
            waxs_2d = [a for a in files if Path(a).suffix.lower() in (".ctxti", ".edf")]
            other = [a for a in files if a not in ftir_fs and a not in waxs_2d]
            if waxs_2d:
                w.waxs2d_tab.import_2d_files(waxs_2d)
                w.tabs.setCurrentIndex(2)
            if ftir_fs:
                w.ftir_tab.import_files(ftir_fs)
                w.tabs.setCurrentIndex(3)
            if other:
                w.import_files(other)
    sys.exit(app.exec())


if __name__ == "__main__":
    main()
