"""PVDF 透射红外（Transmission FTIR）晶相分析标签页组件（含模式 1–4、预警横幅、悬浮提示与纯谱库管理）。"""
from __future__ import annotations

import datetime
import json
import math
import shutil
from pathlib import Path
from typing import Any

import numpy as np
from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg as Canvas
from matplotlib.backends.backend_qtagg import NavigationToolbar2QT as Toolbar
from matplotlib.figure import Figure
from matplotlib.gridspec import GridSpec
from PySide6.QtCore import Qt
from PySide6.QtGui import QBrush, QColor
from PySide6.QtWidgets import (
    QAbstractItemView,
    QCheckBox,
    QComboBox,
    QDialog,
    QDoubleSpinBox,
    QFileDialog,
    QFormLayout,
    QFrame,
    QGridLayout,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QLineEdit,
    QMessageBox,
    QPlainTextEdit,
    QPushButton,
    QScrollArea,
    QSpinBox,
    QSplitter,
    QTableWidget,
    QTableWidgetItem,
    QTabWidget,
    QVBoxLayout,
    QWidget,
)

import ftir_core as F

PHASE_COLORS = {
    "Amorphous": "#2a9d5b",
    "amorphous": "#2a9d5b",
    "α": "#7c3aed",
    "alpha": "#7c3aed",
    "β": "#2563eb",
    "beta": "#2563eb",
    "γ": "#d6531e",
    "gamma": "#d6531e",
    "beta_gamma_dual": "#0f766e",
    "defect_HH_TT": "#b45309",
    "backbone": "#64748b",
}

SUBPEAK_COLORS = {
    "backbone_1176": "#64748b",
    "backbone_877": "#94a3b8",
    "backbone_884": "#475569",
    "backbone_881": "#475569",
    "amorphous_bg": "#2a9d5b",
    "amorphous_902": "#2a9d5b",
    "amorphous_ref": "#2a9d5b",
    "alpha_1209": "#7c3aed",
    "gamma_1234": "#d6531e",
    "gamma_1250": "#ea580c",
    "beta_1275": "#2563eb",
    "beta_1275_narrow": "#2563eb",
    "beta_1275_broad": "#60a5fa",
}


def _make_card(margins=(10, 7, 10, 7), spacing=6) -> tuple[QFrame, QVBoxLayout]:
    f = QFrame()
    f.setProperty("card", "true")
    lay = QVBoxLayout(f)
    lay.setContentsMargins(*margins)
    lay.setSpacing(spacing)
    return f, lay


def _section_title(text: str) -> QLabel:
    lbl = QLabel(f"<b style='color:#1d4658;'>{text}</b>")
    lbl.setTextFormat(Qt.TextFormat.RichText)
    return lbl


def _fmt(v: Any, nd: int = 2) -> str:
    try:
        fv = float(v)
    except (TypeError, ValueError):
        return "—"
    if not math.isfinite(fv):
        return "—"
    return f"{fv:.{nd}f}"


def _dspin(lo: float, hi: float, val: float, dec: int = 2, step: float = 0.1, suffix: str = "") -> QDoubleSpinBox:
    s = QDoubleSpinBox()
    s.setRange(lo, hi)
    s.setDecimals(dec)
    s.setSingleStep(step)
    s.setValue(val)
    if suffix:
        s.setSuffix(suffix)
    return s


def _make_banner(bg: str, border: str, fg: str) -> tuple[QFrame, QHBoxLayout, QLabel]:
    fr = QFrame()
    fr.setStyleSheet(
        f"QFrame {{ background-color: {bg}; border: 1px solid {border}; border-radius: 5px; }}"
    )
    lay = QHBoxLayout(fr)
    lay.setContentsMargins(10, 5, 10, 5)
    lay.setSpacing(8)
    lbl = QLabel("")
    lbl.setWordWrap(True)
    lbl.setStyleSheet(f"color: {fg}; border: none; font-size: 9pt;")
    lay.addWidget(lbl, 1)
    fr.setVisible(False)
    return fr, lay, lbl


class _PasteFtirDialog(QDialog):
    def __init__(self, parent=None):
        super().__init__(parent)
        self.setWindowTitle("手动粘贴两列透射红外光谱 (波数 cm⁻¹, 强度)")
        self.resize(500, 420)
        lay = QVBoxLayout(self)
        form = QFormLayout()
        self.ed_name = QLineEdit("pasted_ftir")
        form.addRow("样品名称", self.ed_name)
        lay.addLayout(form)
        lay.addWidget(QLabel("请粘贴两列数据（支持逗号 / Tab / 空格分隔，自动忽略表头与注释行，自动识别 T% → A）："))
        self.txt = QPlainTextEdit()
        self.txt.setPlaceholderText("3998.98, 0.16727\n3998.02, 0.16735\n...")
        lay.addWidget(self.txt, 1)
        btns = QHBoxLayout()
        btns.addStretch(1)
        b_ok = QPushButton("导入")
        b_ok.setProperty("accent", "primary")
        b_ok.clicked.connect(self.accept)
        b_cancel = QPushButton("取消")
        b_cancel.clicked.connect(self.reject)
        btns.addWidget(b_ok)
        btns.addWidget(b_cancel)
        lay.addLayout(btns)


class PureLibraryDialog(QDialog):
    """模式 4：四相纯标准谱库管理对话框（支持单相导入与多列合并表一键导入）。"""

    def __init__(self, pure_lib: F.PureSpectraLibrary, parent=None):
        super().__init__(parent)
        self.setWindowTitle("管理四相纯标准谱库（模式 4 NNLS 全谱拟合）")
        self.resize(700, 420)
        # 深拷贝以便取消时不污染主对象
        self.lib = F.PureSpectraLibrary.from_json(pure_lib.to_json())

        lay = QVBoxLayout(self)
        lay.setSpacing(8)

        tip = QLabel(
            "<b>参考文献：</b>Mireja &amp; Khakhar, <i>Polym. Eng. Sci.</i> 2023 "
            "(DOI: 10.1002/pen.26410) — 开源 1 µm 四相纯谱：<code>https://data.mendeley.com/datasets/sfbpt6sjb3</code><br>"
            "支持导入 Bruker OPUS (.0)、.dpt、.csv、.txt、.xlsx；若为透射率 T% 将自动转为吸光度 A。"
        )
        tip.setWordWrap(True)
        tip.setStyleSheet("background:#eef4f8; border:1px solid #cbd5e1; border-radius:5px; padding:7px;")
        lay.addWidget(tip)

        top = QHBoxLayout()
        top.addWidget(QLabel("纯谱参考厚度 t_ref"))
        self.spn_tref = _dspin(0.01, 500.0, self.lib.ref_thickness_um, 3, 0.1, " µm")
        self.spn_tref.setFixedWidth(120)
        top.addWidget(self.spn_tref)
        top.addStretch(1)
        b_multi = QPushButton("一键导入多列四相合并表 (.csv/.txt/.xlsx)…")
        b_multi.setProperty("accent", "primary")
        b_multi.clicked.connect(self._import_multi)
        top.addWidget(b_multi)
        lay.addLayout(top)

        self.tbl = QTableWidget(4, 5)
        self.tbl.setHorizontalHeaderLabels(["晶相", "状态", "来源/名称", "点数", "操作"])
        self.tbl.verticalHeader().setVisible(False)
        self.tbl.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        self.tbl.setSelectionMode(QAbstractItemView.SelectionMode.NoSelection)
        hh = self.tbl.horizontalHeader()
        hh.setSectionResizeMode(0, QHeaderView.ResizeMode.ResizeToContents)
        hh.setSectionResizeMode(1, QHeaderView.ResizeMode.ResizeToContents)
        hh.setSectionResizeMode(2, QHeaderView.ResizeMode.Stretch)
        hh.setSectionResizeMode(3, QHeaderView.ResizeMode.ResizeToContents)
        hh.setSectionResizeMode(4, QHeaderView.ResizeMode.ResizeToContents)
        self.tbl.setMinimumHeight(185)
        lay.addWidget(self.tbl, 1)

        btns = QHBoxLayout()
        b_clr = QPushButton("清空纯谱库")
        b_clr.setProperty("accent", "danger")
        b_clr.clicked.connect(self._clear_all)
        btns.addWidget(b_clr)
        btns.addStretch(1)
        b_save = QPushButton("保存并关闭")
        b_save.setProperty("accent", "primary")
        b_save.clicked.connect(self._save_accept)
        b_cancel = QPushButton("取消")
        b_cancel.clicked.connect(self.reject)
        btns.addWidget(b_save)
        btns.addWidget(b_cancel)
        lay.addLayout(btns)

        self._refresh_table()

    def _refresh_table(self):
        for row, key in enumerate(F.PURE_PHASE_KEYS):
            lbl_item = QTableWidgetItem(F.PURE_PHASE_LABELS[key])
            item_data = self.lib.phases.get(key)
            if item_data:
                st_item = QTableWidgetItem("已加载")
                st_item.setForeground(QBrush(QColor("#15803d")))
                src_item = QTableWidgetItem(str(item_data.get("name", "")))
                n_item = QTableWidgetItem(str(len(item_data.get("wavenumber", []))))
            else:
                st_item = QTableWidgetItem("未加载")
                st_item.setForeground(QBrush(QColor("#b91c1c")))
                src_item = QTableWidgetItem("—")
                n_item = QTableWidgetItem("0")
            self.tbl.setItem(row, 0, lbl_item)
            self.tbl.setItem(row, 1, st_item)
            self.tbl.setItem(row, 2, src_item)
            self.tbl.setItem(row, 3, n_item)

            w = QWidget()
            hl = QHBoxLayout(w)
            hl.setContentsMargins(4, 2, 4, 2)
            hl.setSpacing(4)
            b_imp = QPushButton("导入…")
            b_imp.clicked.connect(lambda _=False, pk=key: self._import_single(pk))
            b_del = QPushButton("清除")
            b_del.clicked.connect(lambda _=False, pk=key: self._clear_one(pk))
            hl.addWidget(b_imp)
            hl.addWidget(b_del)
            self.tbl.setCellWidget(row, 4, w)
            self.tbl.setRowHeight(row, 36)

    def _import_single(self, key: str):
        path, _ = QFileDialog.getOpenFileName(
            self, f"导入 {F.PURE_PHASE_LABELS[key]} 纯标准谱", "",
            "FTIR 光谱 (*.dpt *.csv *.txt *.xy *.dat *.xlsx *.0 *.1 *.2);;所有文件 (*.*)",
        )
        if not path:
            return
        try:
            rec = F.read_ftir_file(path)
            opt = F.FtirOptions(smooth_enabled=False, baseline_mode="local")
            pp = F.preprocess_spectrum(rec.wavenumber, rec.intensity, opt, meta=rec.meta)
            self.lib.set_phase(key, rec.name, rec.source_path, pp["wavenumber"], pp["abs_raw"])
            self._refresh_table()
        except Exception as ex:
            QMessageBox.warning(self, "导入纯谱失败", str(ex))

    def _import_multi(self):
        path, _ = QFileDialog.getOpenFileName(
            self, "一键导入四相合并纯谱表", "",
            "表格文件 (*.csv *.txt *.xlsx *.xlsm);;所有文件 (*.*)",
        )
        if not path:
            return
        try:
            parsed = F.load_pure_spectra_multi_file(path)
            for k, d in parsed.items():
                self.lib.set_phase(k, d["name"], d["source"], d["wavenumber"], d["absorbance"])
            self._refresh_table()
            QMessageBox.information(
                self, "导入完成",
                f"已从合并表识别并加载 {len(parsed)} 个相：" + "、".join(F.PURE_PHASE_LABELS[k] for k in parsed.keys()),
            )
        except Exception as ex:
            QMessageBox.warning(self, "导入合并表失败", str(ex))

    def _clear_one(self, key: str):
        self.lib.clear_phase(key)
        self._refresh_table()

    def _clear_all(self):
        if QMessageBox.question(self, "清空纯谱库", "确定清空已加载的四相纯标准谱？") == QMessageBox.StandardButton.Yes:
            self.lib.clear()
            self._refresh_table()

    def _save_accept(self):
        self.lib.ref_thickness_um = float(self.spn_tref.value())
        self.accept()


class FtirTab(QWidget):
    """透射红外（Transmission FTIR）PVDF 晶相分析独立标签页。"""

    def __init__(self, parent=None, data_dir: Path | None = None, export_dir: Path | None = None):
        super().__init__(parent)
        self.data_dir = Path(data_dir) if data_dir else Path.cwd() / "data"
        self.export_dir = Path(export_dir) if export_dir else Path.cwd() / "exports"
        self.db = F.load_peak_db()
        self.recs: list[F.FtirRecord] = []
        self.results: dict[int, F.FtirAnalysisResult] = {}
        self.pure_lib = F.PureSpectraLibrary.load(self.data_dir / "ftir_pure_library.json")
        self._current_idx = -1
        self._syncing = False
        self._records_load_failed = False
        self._hover_points: list[dict[str, Any]] = []
        self._hover_annot = None
        self._hover_active_idx = -1

        self._build_ui()
        self.load_records()
        self._refresh_pure_status()
        self._rebuild_sample_table()
        if self.recs:
            self._select_row(0)
        else:
            self._refresh_all_views()

    # ------------------------------------------------------------------ 持久化
    def _records_path(self) -> Path:
        return self.data_dir / "ftir_records.json"

    def load_records(self):
        p = self._records_path()
        if not p.exists():
            self.recs = []
            self._records_load_failed = False
            return
        try:
            raw = json.loads(p.read_text(encoding="utf-8"))
            if not isinstance(raw, list):
                raise ValueError("ftir_records.json 根对象不是列表")
            self.recs = [F.FtirRecord.from_json(item) for item in raw]
            self._records_load_failed = False
        except Exception:
            self.recs = []
            self._records_load_failed = True
            # 备份异常文件但不覆盖原文件
            bak = p.with_name(f"ftir_records.json.bad.{datetime.datetime.now().strftime('%Y%m%d_%H%M%S')}")
            try:
                if not bak.exists():
                    shutil.copy2(p, bak)
            except OSError:
                pass

    def save_records(self):
        if self._records_load_failed:
            return
        self.data_dir.mkdir(parents=True, exist_ok=True)
        F.atomic_write_text(
            self._records_path(),
            json.dumps([r.to_json() for r in self.recs], ensure_ascii=False),
            keep_backup=True,
        )

    def save_pure_library(self):
        self.data_dir.mkdir(parents=True, exist_ok=True)
        self.pure_lib.save(self.data_dir / "ftir_pure_library.json")

    # ------------------------------------------------------------------ UI 构建
    def _build_ui(self):
        outer = QHBoxLayout(self)
        outer.setContentsMargins(6, 6, 6, 6)
        outer.setSpacing(8)

        # ---- 左侧滚动控制栏（留足内容区宽并禁用横向滚动条）
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        scroll.setFrameShape(QFrame.Shape.NoFrame)
        scroll.setFixedWidth(415)
        ctrl_host = QWidget()
        ctrl = QVBoxLayout(ctrl_host)
        ctrl.setContentsMargins(0, 0, 12, 0)
        ctrl.setSpacing(7)

        self._build_sample_card(ctrl)
        self._build_preprocess_card(ctrl)
        self._build_quant_card(ctrl)
        self._build_diag_card(ctrl)
        ctrl.addStretch(1)
        scroll.setWidget(ctrl_host)
        outer.addWidget(scroll)

        # ---- 右侧主工作区
        right = QVBoxLayout()
        right.setContentsMargins(0, 0, 0, 0)
        right.setSpacing(6)

        # 动态三色预警横幅
        self.bnr_sat, l_sat, self.lbl_sat = _make_banner("#fef2f2", "#fca5a5", "#991b1b")
        right.addWidget(self.bnr_sat)

        self.bnr_sh, l_sh, self.lbl_sh = _make_banner("#fffbeb", "#fcd34d", "#92400e")
        self.btn_switch_m2 = QPushButton("一键切换模式 2")
        self.btn_switch_m2.setStyleSheet(
            "QPushButton { background:#f59e0b; color:#ffffff; border:1px solid #d97706; font-weight:600; padding:2px 9px; }"
            "QPushButton:hover { background:#d97706; }"
        )
        self.btn_switch_m2.clicked.connect(self._quick_switch_deconv)
        l_sh.addWidget(self.btn_switch_m2)
        right.addWidget(self.bnr_sh)

        self.bnr_info, _l_info, self.lbl_info = _make_banner("#eff6ff", "#93c5fd", "#1e40af")
        right.addWidget(self.bnr_info)

        # KPI 汇总卡片
        self._build_kpi_card(right)

        # 右侧子标签页
        self.subtabs = QTabWidget()
        right.addWidget(self.subtabs, 1)

        self._build_plot_subtab()
        self._build_compare_subtab()
        self._build_batch_subtab()

        outer.addLayout(right, 1)

    def _build_sample_card(self, parent_lay: QVBoxLayout):
        card, lay = _make_card((9, 7, 9, 7), 5)
        lay.addWidget(_section_title("1. 红外光谱样品列表 (.0 / .dpt / .csv / .txt / .xlsx)"))

        self.tbl_list = QTableWidget(0, 3)
        self.tbl_list.setHorizontalHeaderLabels(["✓", "样品名", "格式 / 状态"])
        self.tbl_list.verticalHeader().setVisible(False)
        self.tbl_list.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
        self.tbl_list.setSelectionMode(QAbstractItemView.SelectionMode.ExtendedSelection)
        self.tbl_list.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        hh = self.tbl_list.horizontalHeader()
        hh.setSectionResizeMode(0, QHeaderView.ResizeMode.Fixed)
        self.tbl_list.setColumnWidth(0, 28)
        hh.setSectionResizeMode(1, QHeaderView.ResizeMode.Stretch)
        hh.setSectionResizeMode(2, QHeaderView.ResizeMode.ResizeToContents)
        self.tbl_list.setFixedHeight(120)
        self.tbl_list.cellClicked.connect(self._on_list_cell_clicked)
        self.tbl_list.itemChanged.connect(self._on_list_item_changed)
        lay.addWidget(self.tbl_list)

        r1 = QHBoxLayout()
        r1.setSpacing(4)
        b_imp = QPushButton("导入光谱…")
        b_imp.setProperty("accent", "primary")
        b_imp.clicked.connect(self.import_dialog)
        b_paste = QPushButton("手动粘贴…")
        b_paste.clicked.connect(self.manual_paste_dialog)
        b_batch = QPushButton("批量分析")
        b_batch.clicked.connect(self.batch_analyze_all)
        r1.addWidget(b_imp)
        r1.addWidget(b_paste)
        r1.addWidget(b_batch)
        lay.addLayout(r1)

        r2 = QHBoxLayout()
        r2.setSpacing(4)
        b_del = QPushButton("删除选中")
        b_del.clicked.connect(self.delete_selected)
        b_clr = QPushButton("清空")
        b_clr.setProperty("accent", "danger")
        b_clr.clicked.connect(self.clear_all)
        r2.addWidget(b_del)
        r2.addWidget(b_clr)
        r2.addStretch(1)
        lay.addLayout(r2)
        parent_lay.addWidget(card)

    def _build_preprocess_card(self, parent_lay: QVBoxLayout):
        card, lay = _make_card((9, 7, 9, 7), 5)
        lay.addWidget(_section_title("2. 预处理与透射质检"))
        form = QFormLayout()
        form.setHorizontalSpacing(6)
        form.setVerticalSpacing(5)
        form.setFieldGrowthPolicy(QFormLayout.FieldGrowthPolicy.AllNonFixedFieldsGrow)

        self.cmb_ymode = QComboBox()
        for k, lab in F.Y_MODES.items():
            self.cmb_ymode.addItem(lab, k)
        self.cmb_ymode.currentIndexChanged.connect(self._on_opt_changed)
        form.addRow("纵坐标模式", self.cmb_ymode)

        sg_row = QHBoxLayout()
        sg_row.setSpacing(4)
        self.chk_smooth = QCheckBox("SG 平滑")
        self.chk_smooth.setChecked(True)
        self.chk_smooth.toggled.connect(self._on_opt_changed)
        self.spn_sg_win = QSpinBox()
        self.spn_sg_win.setRange(3, 51)
        self.spn_sg_win.setSingleStep(2)
        self.spn_sg_win.setValue(9)
        self.spn_sg_win.setPrefix("窗")
        self.spn_sg_win.valueChanged.connect(self._on_opt_changed)
        self.spn_sg_poly = QSpinBox()
        self.spn_sg_poly.setRange(1, 5)
        self.spn_sg_poly.setValue(3)
        self.spn_sg_poly.setPrefix("阶")
        self.spn_sg_poly.valueChanged.connect(self._on_opt_changed)
        sg_row.addWidget(self.chk_smooth)
        sg_row.addWidget(self.spn_sg_win, 1)
        sg_row.addWidget(self.spn_sg_poly, 1)
        form.addRow("滤波", sg_row)

        self.cmb_bl = QComboBox()
        for k, lab in F.BASELINE_MODES.items():
            self.cmb_bl.addItem(lab, k)
        self.cmb_bl.currentIndexChanged.connect(self._on_opt_changed)
        form.addRow("基线模式", self.cmb_bl)

        als_row = QHBoxLayout()
        als_row.setSpacing(4)
        self.spn_als_loglam = _dspin(2.0, 9.0, 5.0, 1, 0.5, "")
        self.spn_als_loglam.setPrefix("lgλ ")
        self.spn_als_loglam.valueChanged.connect(self._on_opt_changed)
        self.spn_als_p = _dspin(0.001, 0.2, 0.01, 3, 0.005, "")
        self.spn_als_p.setPrefix("p ")
        self.spn_als_p.valueChanged.connect(self._on_opt_changed)
        als_row.addWidget(self.spn_als_loglam, 1)
        als_row.addWidget(self.spn_als_p, 1)
        form.addRow("ALS 参数", als_row)

        self.spn_sat = _dspin(0.5, 10.0, 2.0, 2, 0.1, " A")
        self.spn_sat.setMinimumWidth(110)
        self.spn_sat.valueChanged.connect(self._on_opt_changed)
        form.addRow("饱和阈值", self.spn_sat)

        lay.addLayout(form)
        parent_lay.addWidget(card)

    def _build_quant_card(self, parent_lay: QVBoxLayout):
        card, lay = _make_card((9, 7, 9, 7), 5)
        lay.addWidget(_section_title("3. 定量模式 (模式 1–4)"))
        form = QFormLayout()
        form.setHorizontalSpacing(6)
        form.setVerticalSpacing(5)
        form.setFieldGrowthPolicy(QFormLayout.FieldGrowthPolicy.AllNonFixedFieldsGrow)

        self.cmb_qmode = QComboBox()
        for k, lab in F.QUANT_MODES.items():
            self.cmb_qmode.addItem(lab, k)
        self.cmb_qmode.currentIndexChanged.connect(self._on_opt_changed)
        form.addRow("主模式", self.cmb_qmode)

        self.cmb_alpha_pk = QComboBox()
        for k, lab in F.ALPHA_PEAK_MODES.items():
            self.cmb_alpha_pk.addItem(lab, k)
        self.cmb_alpha_pk.currentIndexChanged.connect(self._on_opt_changed)
        form.addRow("1209 α峰", self.cmb_alpha_pk)

        m2_opt_box = QVBoxLayout()
        m2_opt_box.setContentsMargins(0, 0, 0, 0)
        m2_opt_box.setSpacing(2)
        self.chk_m2_beta_dbl = QCheckBox("β 1275 双高斯 (同中心窄+宽)")
        self.chk_m2_beta_dbl.setChecked(True)
        self.chk_m2_beta_dbl.setToolTip(
            "Mireja & Khakhar (2023) Fig. 11：用同中心、不同半峰宽的双高斯（窄+宽）拟合 β 1275 峰并合并面积，"
            "避免单高斯系统性低估 β 相含量。"
        )
        self.chk_m2_beta_dbl.toggled.connect(self._on_opt_changed)
        self.chk_m2_am_sub = QCheckBox("纯非晶差谱扣除 (902.5 归零)")
        self.chk_m2_am_sub.setToolTip(
            "Mireja & Khakhar (2023)：利用纯谱库中的熔融态非晶纯谱，按 902.5 cm⁻¹ 归零且不出现明显负值求缩放系数 F，"
            "扣除后再对纯晶相谱做模式 2 多高斯分峰（同时移除内置 ~1205 非晶宽峰）。"
        )
        self.chk_m2_am_sub.toggled.connect(self._on_opt_changed)
        m2_opt_box.addWidget(self.chk_m2_beta_dbl)
        m2_opt_box.addWidget(self.chk_m2_am_sub)
        form.addRow("模式2选项", m2_opt_box)

        self.spn_thick = _dspin(0.0, 500.0, 0.0, 2, 0.5, " µm")
        self.spn_thick.setSpecialValueText("未填 (仅算 t_am)")
        self.spn_thick.setMinimumWidth(150)
        self.spn_thick.valueChanged.connect(self._on_opt_changed)
        form.addRow("膜厚 t", self.spn_thick)

        self.cmb_am_model = QComboBox()
        for k, lab in F.AM_MODELS.items():
            self.cmb_am_model.addItem(lab, k)
        self.cmb_am_model.currentIndexChanged.connect(self._on_opt_changed)
        form.addRow("902.5模型", self.cmb_am_model)

        pure_row = QHBoxLayout()
        pure_row.setSpacing(4)
        self.lbl_pure_status = QLabel("0/4 相")
        self.lbl_pure_status.setStyleSheet("color:#64748b; font-size:8.5pt;")
        b_pure = QPushButton("管理纯谱…")
        b_pure.clicked.connect(self.open_pure_library_dialog)
        pure_row.addWidget(self.lbl_pure_status, 1)
        pure_row.addWidget(b_pure)
        form.addRow("纯谱库", pure_row)

        nwin_row = QHBoxLayout()
        nwin_row.setSpacing(4)
        self.spn_nmin = _dspin(400.0, 3900.0, 450.0, 0, 10.0, "")
        self.spn_nmax = _dspin(450.0, 4000.0, 1500.0, 0, 10.0, "")
        self.spn_nmin.valueChanged.connect(self._on_opt_changed)
        self.spn_nmax.valueChanged.connect(self._on_opt_changed)
        nwin_row.addWidget(self.spn_nmin, 1)
        nwin_row.addWidget(QLabel("～"))
        nwin_row.addWidget(self.spn_nmax, 1)
        form.addRow("NNLS区间", nwin_row)

        nchk_row = QHBoxLayout()
        self.chk_nnls_sat = QCheckBox("屏蔽饱和区")
        self.chk_nnls_sat.setChecked(True)
        self.chk_nnls_sat.toggled.connect(self._on_opt_changed)
        self.chk_nnls_bl = QCheckBox("含线性基线")
        self.chk_nnls_bl.setChecked(True)
        self.chk_nnls_bl.toggled.connect(self._on_opt_changed)
        nchk_row.addWidget(self.chk_nnls_sat)
        nchk_row.addWidget(self.chk_nnls_bl)
        form.addRow("NNLS 选项", nchk_row)

        lay.addLayout(form)

        act1 = QHBoxLayout()
        act1.setSpacing(4)
        b_run = QPushButton("运行当前分析")
        b_run.setProperty("accent", "primary")
        b_run.clicked.connect(self.run_current)
        b_exp5 = QPushButton("导出报告(5表)…")
        b_exp5.clicked.connect(self.export_current_report)
        act1.addWidget(b_run)
        act1.addWidget(b_exp5)
        lay.addLayout(act1)

        act2 = QHBoxLayout()
        act2.setSpacing(4)
        b_expb = QPushButton("导出批量汇总…")
        b_expb.clicked.connect(self.export_batch_summary)
        b_fig = QPushButton("保存高清图 (SVG/PNG)…")
        b_fig.clicked.connect(self.export_figure)
        act2.addWidget(b_expb)
        act2.addWidget(b_fig)
        lay.addLayout(act2)

        parent_lay.addWidget(card)

    def _build_diag_card(self, parent_lay: QVBoxLayout):
        card, lay = _make_card((9, 7, 9, 7), 4)
        lay.addWidget(_section_title("4. 三步定性诊断与避坑摘要"))
        self.lbl_diag = QLabel("请导入透射红外光谱（如 .0 / .dpt / .csv / .txt）。")
        self.lbl_diag.setTextFormat(Qt.TextFormat.RichText)
        self.lbl_diag.setWordWrap(True)
        self.lbl_diag.setStyleSheet("font-size: 8.8pt; line-height: 1.4;")
        lay.addWidget(self.lbl_diag)
        parent_lay.addWidget(card)

    def _build_kpi_card(self, parent_lay: QVBoxLayout):
        card, lay = _make_card((12, 7, 12, 7), 3)
        grid = QGridLayout()
        grid.setHorizontalSpacing(14)
        grid.setVerticalSpacing(2)

        def _kpi(title: str, color: str = "#1f2d3d"):
            t = QLabel(title)
            t.setStyleSheet("color:#64748b; font-size:8pt;")
            v = QLabel("—")
            v.setStyleSheet(f"color:{color}; font-size:12pt; font-weight:700;")
            return t, v

        pairs = [
            _kpi("当前定量模式", "#1d4658"),
            _kpi("F(α) 晶相内", PHASE_COLORS["α"]),
            _kpi("F(β) 晶相内", PHASE_COLORS["β"]),
            _kpi("F(γ) 晶相内", PHASE_COLORS["γ"]),
            _kpi("F_EA 电活性", "#0f766e"),
            _kpi("拟合 R²", "#334155"),
            _kpi("t_am / t_eq (µm)", PHASE_COLORS["Amorphous"]),
            _kpi("χ_am / χ_c (%)", "#1d4658"),
        ]
        self._kpi_labels = [v for _, v in pairs]
        self._kpi_labels[0].setStyleSheet("color:#1d4658; font-size:9.5pt; font-weight:700;")
        for col, (t, v) in enumerate(pairs):
            grid.addWidget(t, 0, col)
            grid.addWidget(v, 1, col)
        grid.setColumnStretch(0, 2)
        lay.addLayout(grid)
        parent_lay.addWidget(card)

    def _build_plot_subtab(self):
        pg = QWidget()
        lay = QVBoxLayout(pg)
        lay.setContentsMargins(6, 6, 6, 6)
        lay.setSpacing(5)

        opt_bar = QHBoxLayout()
        opt_bar.addWidget(QLabel("全谱显示范围"))
        self.cmb_range = QComboBox()
        self.cmb_range.addItem("指纹区 400–1500 cm⁻¹", "fp")
        self.cmb_range.addItem("全范围 400–4000 cm⁻¹", "full")
        self.cmb_range.currentIndexChanged.connect(self._render_plots)
        opt_bar.addWidget(self.cmb_range)

        self.chk_invert_x = QCheckBox("波数降序 (FTIR 习惯)")
        self.chk_invert_x.setChecked(True)
        self.chk_invert_x.toggled.connect(self._render_plots)
        opt_bar.addWidget(self.chk_invert_x)

        self.chk_annot = QCheckBox("显示特征峰标注")
        self.chk_annot.setChecked(True)
        self.chk_annot.toggled.connect(self._render_plots)
        opt_bar.addWidget(self.chk_annot)
        opt_bar.addStretch(1)
        hint = QLabel("提示：鼠标悬停全谱彩点可查看 PED 振动归属、风险提示与参考文献")
        hint.setStyleSheet("color:#64748b; font-size:8.3pt;")
        opt_bar.addWidget(hint)
        lay.addLayout(opt_bar)

        split = QSplitter(Qt.Orientation.Vertical)

        top_card, top_lay = _make_card((4, 2, 4, 2), 2)
        self.fig_full = Figure(figsize=(8.0, 3.0), dpi=100)
        self.canvas_full = Canvas(self.fig_full)
        self.canvas_full.mpl_connect("motion_notify_event", self._on_full_hover)
        self.tb_full = Toolbar(self.canvas_full, top_card)
        self.tb_full.setMaximumHeight(26)
        top_lay.addWidget(self.tb_full)
        top_lay.addWidget(self.canvas_full, 1)
        split.addWidget(top_card)

        bot_card, bot_lay = _make_card((4, 2, 4, 2), 2)
        self.fig_sub = Figure(figsize=(8.0, 3.5), dpi=100)
        self.canvas_sub = Canvas(self.fig_sub)
        self.tb_sub = Toolbar(self.canvas_sub, bot_card)
        self.tb_sub.setMaximumHeight(26)
        bot_lay.addWidget(self.tb_sub)
        bot_lay.addWidget(self.canvas_sub, 1)
        split.addWidget(bot_card)

        split.setStretchFactor(0, 44)
        split.setStretchFactor(1, 56)
        lay.addWidget(split, 1)
        self.subtabs.addTab(pg, "光谱与分峰可视化")

    def _build_compare_subtab(self):
        pg = QWidget()
        lay = QVBoxLayout(pg)
        lay.setContentsMargins(6, 6, 6, 6)
        lay.setSpacing(6)

        lay.addWidget(_section_title("四模式定量结果对比（F(α)/F(β)/F(γ) 为晶相内归一化占比，不含非晶相）"))
        self.tbl_cmp = QTableWidget(4, 7)
        self.tbl_cmp.setHorizontalHeaderLabels(["定量模式", "F_EA (%)", "F(α) (%)", "F(β) (%)", "F(γ) (%)", "R²", "额外指标 / 状态"])
        self.tbl_cmp.verticalHeader().setVisible(False)
        self.tbl_cmp.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        self.tbl_cmp.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.ResizeToContents)
        self.tbl_cmp.horizontalHeader().setSectionResizeMode(6, QHeaderView.ResizeMode.Stretch)
        self.tbl_cmp.setFixedHeight(148)
        lay.addWidget(self.tbl_cmp)

        lay.addWidget(_section_title("当前模式分峰子峰参数"))
        self.tbl_peaks = QTableWidget(0, 8)
        self.tbl_peaks.setHorizontalHeaderLabels(["子峰名称", "相归属", "峰型", "中心 (cm⁻¹)", "σ/w", "FWHM", "幅值 / 面积", "边界状态"])
        self.tbl_peaks.verticalHeader().setVisible(False)
        self.tbl_peaks.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        self.tbl_peaks.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.ResizeToContents)
        self.tbl_peaks.horizontalHeader().setSectionResizeMode(7, QHeaderView.ResizeMode.Stretch)
        self.tbl_peaks.setFixedHeight(180)
        lay.addWidget(self.tbl_peaks)

        lay.addWidget(_section_title("全特征峰定性扫描清单（ftir_peak_db.json）"))
        self.tbl_db = QTableWidget(0, 8)
        self.tbl_db.setHorizontalHeaderLabels(["类型", "标准波数", "相归属", "状态", "实测波数", "局部峰高", "PED 振动归属", "警示 / 文献"])
        self.tbl_db.verticalHeader().setVisible(False)
        self.tbl_db.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        self.tbl_db.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.ResizeToContents)
        self.tbl_db.horizontalHeader().setSectionResizeMode(6, QHeaderView.ResizeMode.Stretch)
        self.tbl_db.horizontalHeader().setSectionResizeMode(7, QHeaderView.ResizeMode.Stretch)
        lay.addWidget(self.tbl_db, 1)

        self.subtabs.addTab(pg, "四模式对比与峰表")

    def _build_batch_subtab(self):
        pg = QWidget()
        lay = QVBoxLayout(pg)
        lay.setContentsMargins(6, 6, 6, 6)
        lay.setSpacing(6)
        lay.addWidget(_section_title("多样品批量对比汇总（点击任意行跳转至该样品）"))
        self.tbl_batch = QTableWidget(0, 14)
        self.tbl_batch.setHorizontalHeaderLabels([
            "样品名", "格式", "指纹区最大A", "饱和", "1275肩峰",
            "840*归属", "F_EA%", "模式2 F(α)%", "模式2 F(β)%", "模式2 F(γ)%", "模式2 R²",
            "模式3 t_am(µm)", "模式3 χ_am%", "模式4 t_eq / R²",
        ])
        self.tbl_batch.verticalHeader().setVisible(False)
        self.tbl_batch.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
        self.tbl_batch.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        self.tbl_batch.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.ResizeToContents)
        self.tbl_batch.horizontalHeader().setSectionResizeMode(0, QHeaderView.ResizeMode.Stretch)
        self.tbl_batch.cellClicked.connect(lambda r, _c: self._select_row(r))
        lay.addWidget(self.tbl_batch, 1)
        self.subtabs.addTab(pg, "多样品批量汇总")

    # ------------------------------------------------------------------ 样品管理与导入
    def _current_rec(self) -> F.FtirRecord | None:
        if 0 <= self._current_idx < len(self.recs):
            return self.recs[self._current_idx]
        return None

    def _refresh_pure_status(self):
        n = len(self.pure_lib.loaded_phases())
        if n == 4:
            self.lbl_pure_status.setText(f"4/4 相 ({self.pure_lib.ref_thickness_um:g}µm)")
            self.lbl_pure_status.setStyleSheet("color:#15803d; font-weight:600; font-size:8.5pt;")
        else:
            self.lbl_pure_status.setText(f"{n}/4 相")
            self.lbl_pure_status.setStyleSheet("color:#b45309; font-size:8.5pt;")

    def _rebuild_sample_table(self):
        self.tbl_list.blockSignals(True)
        self.tbl_list.setRowCount(len(self.recs))
        for i, rec in enumerate(self.recs):
            chk = QTableWidgetItem("")
            chk.setFlags(Qt.ItemFlag.ItemIsUserCheckable | Qt.ItemFlag.ItemIsEnabled | Qt.ItemFlag.ItemIsSelectable)
            chk.setCheckState(Qt.CheckState.Checked if rec.checked else Qt.CheckState.Unchecked)
            self.tbl_list.setItem(i, 0, chk)

            nm = QTableWidgetItem(rec.name)
            self.tbl_list.setItem(i, 1, nm)

            res = self.results.get(i)
            badge = rec.file_format
            color = "#475569"
            if res is not None:
                if res.prep.get("saturation_warning"):
                    badge += " · 饱和"
                    color = "#b91c1c"
                elif res.shoulder.get("is_shoulder_trap"):
                    badge += " · 肩峰"
                    color = "#b45309"
                else:
                    badge += " · 已分析"
                    color = "#15803d"
            st = QTableWidgetItem(badge)
            st.setForeground(QBrush(QColor(color)))
            self.tbl_list.setItem(i, 2, st)
        self.tbl_list.blockSignals(False)
        if 0 <= self._current_idx < len(self.recs):
            self.tbl_list.selectRow(self._current_idx)

    def _on_list_item_changed(self, item: QTableWidgetItem):
        if item.column() == 0:
            row = item.row()
            if 0 <= row < len(self.recs):
                self.recs[row].checked = item.checkState() == Qt.CheckState.Checked
                self.save_records()

    def _on_list_cell_clicked(self, row: int, _col: int):
        self._select_row(row)

    def _select_row(self, row: int):
        if not (0 <= row < len(self.recs)):
            self._current_idx = -1
            self._refresh_all_views()
            return
        self._current_idx = row
        self.tbl_list.selectRow(row)
        self._sync_controls_from_record(self.recs[row])
        if row not in self.results:
            self._analyze_index(row)
        self._rebuild_sample_table()
        self._refresh_all_views()

    def _sync_controls_from_record(self, rec: F.FtirRecord):
        opt = rec.opt
        self._syncing = True
        try:
            self.cmb_ymode.setCurrentIndex(max(0, self.cmb_ymode.findData(opt.y_mode)))
            self.chk_smooth.setChecked(bool(opt.smooth_enabled))
            self.spn_sg_win.setValue(int(opt.smooth_window))
            self.spn_sg_poly.setValue(int(opt.smooth_polyorder))
            self.cmb_bl.setCurrentIndex(max(0, self.cmb_bl.findData(opt.baseline_mode)))
            lam_log = math.log10(max(float(opt.als_lam), 100.0))
            self.spn_als_loglam.setValue(lam_log)
            self.spn_als_p.setValue(float(opt.als_p))
            self.spn_sat.setValue(float(opt.sat_threshold))
            self.cmb_qmode.setCurrentIndex(max(0, self.cmb_qmode.findData(opt.quant_mode)))
            self.cmb_alpha_pk.setCurrentIndex(max(0, self.cmb_alpha_pk.findData(opt.alpha_peak_mode)))
            self.chk_m2_beta_dbl.setChecked(bool(opt.deconv_beta_double))
            self.chk_m2_am_sub.setChecked(bool(opt.deconv_sub_amorphous))
            self.spn_thick.setValue(float(opt.thickness_um))
            self.cmb_am_model.setCurrentIndex(max(0, self.cmb_am_model.findData(opt.am_model)))
            self.spn_nmin.setValue(float(opt.nnls_win_min))
            self.spn_nmax.setValue(float(opt.nnls_win_max))
            self.chk_nnls_sat.setChecked(bool(opt.nnls_mask_saturated))
            self.chk_nnls_bl.setChecked(bool(opt.nnls_include_baseline))
            self._update_als_enabled()
        finally:
            self._syncing = False

    def _update_als_enabled(self):
        is_als = self.cmb_bl.currentData() == "als"
        self.spn_als_loglam.setEnabled(is_als)
        self.spn_als_p.setEnabled(is_als)
        sm = self.chk_smooth.isChecked()
        self.spn_sg_win.setEnabled(sm)
        self.spn_sg_poly.setEnabled(sm)

        # 开启全局 ALS 基线时禁用模式 4（NNLS），防止扣除宽非晶包络及双重扣基线
        nnls_idx = self.cmb_qmode.findData("nnls_pure")
        if nnls_idx >= 0:
            model = self.cmb_qmode.model()
            item = model.item(nnls_idx) if hasattr(model, "item") else None
            if item is not None:
                item.setEnabled(not is_als)
            self.cmb_qmode.setItemText(
                nnls_idx,
                "模式 4：四相纯谱 NNLS（ALS下禁用）" if is_als else F.QUANT_MODES["nnls_pure"],
            )
        for w in (self.spn_nmin, self.spn_nmax, self.chk_nnls_sat, self.chk_nnls_bl):
            w.setEnabled(not is_als)

    def _pull_controls_to_record(self, rec: F.FtirRecord):
        opt = rec.opt
        opt.y_mode = str(self.cmb_ymode.currentData())
        opt.smooth_enabled = bool(self.chk_smooth.isChecked())
        w = int(self.spn_sg_win.value())
        opt.smooth_window = w if w % 2 == 1 else w + 1
        opt.smooth_polyorder = int(self.spn_sg_poly.value())
        opt.baseline_mode = str(self.cmb_bl.currentData())
        opt.als_lam = float(10.0 ** float(self.spn_als_loglam.value()))
        opt.als_p = float(self.spn_als_p.value())
        opt.sat_threshold = float(self.spn_sat.value())
        opt.quant_mode = str(self.cmb_qmode.currentData())
        opt.alpha_peak_mode = str(self.cmb_alpha_pk.currentData())
        opt.deconv_beta_double = bool(self.chk_m2_beta_dbl.isChecked())
        opt.deconv_sub_amorphous = bool(self.chk_m2_am_sub.isChecked())
        opt.thickness_um = float(self.spn_thick.value())
        opt.am_model = str(self.cmb_am_model.currentData())
        opt.nnls_win_min = float(self.spn_nmin.value())
        opt.nnls_win_max = float(self.spn_nmax.value())
        opt.nnls_mask_saturated = bool(self.chk_nnls_sat.isChecked())
        opt.nnls_include_baseline = bool(self.chk_nnls_bl.isChecked())
        opt.nnls_ref_thickness_um = float(self.pure_lib.ref_thickness_um)

    def _on_opt_changed(self, *_args):
        if self._syncing:
            return
        if self.cmb_bl.currentData() == "als" and self.cmb_qmode.currentData() == "nnls_pure":
            self._syncing = True
            try:
                auto_idx = self.cmb_qmode.findData("auto")
                if auto_idx >= 0:
                    self.cmb_qmode.setCurrentIndex(auto_idx)
            finally:
                self._syncing = False
        self._update_als_enabled()
        rec = self._current_rec()
        if rec is None:
            return
        self._pull_controls_to_record(rec)
        self.save_records()
        self._analyze_index(self._current_idx)
        self._rebuild_sample_table()
        self._refresh_all_views()

    def _quick_switch_deconv(self):
        idx = self.cmb_qmode.findData("deconv2023")
        if idx >= 0:
            self.cmb_qmode.setCurrentIndex(idx)

    def import_dialog(self):
        paths, _ = QFileDialog.getOpenFileNames(
            self, "导入透射红外光谱", "",
            "FTIR 光谱 (*.0 *.1 *.2 *.3 *.dpt *.csv *.txt *.xy *.dat *.asc *.xlsx);;所有文件 (*.*)",
        )
        if paths:
            self.import_files(paths)

    def import_files(self, paths: list[str]):
        added = 0
        errs = []
        for p in paths:
            try:
                rec = F.read_ftir_file(p)
                self.recs.append(rec)
                self._analyze_index(len(self.recs) - 1)
                added += 1
            except Exception as ex:
                errs.append(f"{Path(p).name}: {ex}")
        if added:
            self.save_records()
            self._current_idx = len(self.recs) - 1
            self._rebuild_sample_table()
            self._sync_controls_from_record(self.recs[self._current_idx])
            self._refresh_all_views()
            mw = self.window()
            if hasattr(mw, "statusBar"):
                mw.statusBar().showMessage(f"FTIR 已导入 {added} 条光谱。")
        if errs:
            QMessageBox.warning(self, "部分红外文件导入失败", "\n".join(errs[:10]))

    def manual_paste_dialog(self):
        dlg = _PasteFtirDialog(self)
        while dlg.exec() == QDialog.DialogCode.Accepted:
            try:
                rec = F.parse_pasted_ftir_text(dlg.ed_name.text(), dlg.txt.toPlainText())
            except Exception as ex:
                QMessageBox.warning(self, "数据格式有误", str(ex))
                continue
            self.recs.append(rec)
            self._analyze_index(len(self.recs) - 1)
            self.save_records()
            self._current_idx = len(self.recs) - 1
            self._rebuild_sample_table()
            self._sync_controls_from_record(rec)
            self._refresh_all_views()
            break

    def open_pure_library_dialog(self):
        dlg = PureLibraryDialog(self.pure_lib, self)
        if dlg.exec() == QDialog.DialogCode.Accepted:
            self.pure_lib = dlg.lib
            self.save_pure_library()
            self._refresh_pure_status()
            if self.recs:
                for i in range(len(self.recs)):
                    self.recs[i].opt.nnls_ref_thickness_um = float(self.pure_lib.ref_thickness_um)
                    self._analyze_index(i)
                self.save_records()
                self._rebuild_sample_table()
                self._refresh_all_views()

    def delete_selected(self):
        rows = sorted({ix.row() for ix in self.tbl_list.selectionModel().selectedRows()}, reverse=True)
        if not rows:
            return
        if QMessageBox.question(self, "删除光谱", f"删除选中的 {len(rows)} 条红外光谱？") != QMessageBox.StandardButton.Yes:
            return
        for r in rows:
            del self.recs[r]
        self.results.clear()
        self._current_idx = min(self._current_idx, len(self.recs) - 1)
        if self._current_idx >= 0:
            self._analyze_index(self._current_idx)
            self._sync_controls_from_record(self.recs[self._current_idx])
        self.save_records()
        self._rebuild_sample_table()
        self._refresh_all_views()

    def clear_all(self):
        if self.recs and QMessageBox.question(self, "清空", "清空全部红外光谱记录？") == QMessageBox.StandardButton.Yes:
            self.recs.clear()
            self.results.clear()
            self._current_idx = -1
            self.save_records()
            self._rebuild_sample_table()
            self._refresh_all_views()

    # ------------------------------------------------------------------ 计算
    def _analyze_index(self, idx: int) -> F.FtirAnalysisResult | None:
        if not (0 <= idx < len(self.recs)):
            return None
        try:
            res = F.analyze_ftir(self.recs[idx], pure_lib=self.pure_lib, db=self.db)
            self.results[idx] = res
            return res
        except Exception as ex:
            QMessageBox.warning(self, "FTIR 分析失败", f"{self.recs[idx].name}: {ex}")
            return None

    def run_current(self):
        rec = self._current_rec()
        if rec is None:
            return
        self._pull_controls_to_record(rec)
        self.save_records()
        self._analyze_index(self._current_idx)
        self._rebuild_sample_table()
        self._refresh_all_views()

    def batch_analyze_all(self):
        if not self.recs:
            return
        for i in range(len(self.recs)):
            self._analyze_index(i)
        self._rebuild_sample_table()
        self._refresh_all_views()
        mw = self.window()
        if hasattr(mw, "statusBar"):
            mw.statusBar().showMessage(f"FTIR 批量分析完成，共 {len(self.recs)} 条光谱。")

    # ------------------------------------------------------------------ 视图刷新
    def _refresh_all_views(self):
        self._refresh_banners_and_kpi()
        self._refresh_diag()
        self._render_plots()
        self._refresh_compare_tables()
        self._refresh_batch_table()

    def _refresh_banners_and_kpi(self):
        rec = self._current_rec()
        res = self.results.get(self._current_idx) if rec else None
        if rec is None or res is None:
            self.bnr_sat.setVisible(False)
            self.bnr_sh.setVisible(False)
            self.bnr_info.setVisible(False)
            for lbl in self._kpi_labels:
                lbl.setText("—")
            return

        prep = res.prep
        if prep["saturation_warning"]:
            txt = (
                f"<b>⚠ 吸光度饱和预警：</b>指纹区最大 A = {prep['max_fingerprint_absorbance']:.2f} "
                f"@ {prep['max_fingerprint_wn']:.1f} cm⁻¹"
            )
            if prep["core_saturation_warning"]:
                txt += f"；1150–1250 核心分峰区 A = {prep['max_1150_1250_absorbance']:.2f}"
            txt += f"（阈值 {prep['sat_threshold']:g}）。薄膜可能偏厚，强峰区定量分峰结果可能失真。"
            self.lbl_sat.setText(txt)
            self.bnr_sat.setVisible(True)
        else:
            self.bnr_sat.setVisible(False)

        if res.shoulder["is_shoulder_trap"]:
            self.lbl_sh.setText(f"<b>⚠ 肩峰陷阱预警：</b>{res.shoulder['warning']}")
            self.btn_switch_m2.setVisible(res.active_mode != "deconv2023")
            self.bnr_sh.setVisible(True)
        else:
            self.bnr_sh.setVisible(False)

        info_parts: list[str] = []
        if prep.get("y_resolved_label"):
            info_parts.append(f"纵坐标：{prep['y_resolved_label']}")
        if prep.get("ambiguous_y_unit"):
            info_parts.append("⚠ 无表头且数值在 0–1.5，若为小数透射率请手动切换「透射率 T (0–1)」")
        if res.mode4_nnls.get("disabled_by_als"):
            info_parts.append("已开启全局 ALS 基线，模式 4（NNLS）已禁用（切回局部线性基线后可用）")
        if res.mode2_deconv.get("am_sub_used"):
            info_parts.append(
                f"模式 2 已启用纯非晶差谱扣除（902.5 归零，F={res.mode2_deconv['am_sub_factor']:.2f}"
                + ("，已限幅防负值" if res.mode2_deconv.get("am_sub_clamped") else "")
                + "）"
            )
        elif res.mode2_deconv.get("am_sub_warning"):
            info_parts.append(res.mode2_deconv["am_sub_warning"])
        if res.diagnosis["ordered_gamma_614_warning"]:
            info_parts.append(res.diagnosis["ordered_gamma_614_warning"])
        q = res.quality or {}
        if q.get("n_bad", 0) > 0:
            bad_labs = "、".join(it["label"] for it in q.get("items", []) if it["level"] == "bad")
            info_parts.append(f"🔴 {q.get('summary', '')}（{bad_labs}）")
        if rec.meta:
            m_items = []
            for k, lab in (("opus_data_type", "块"), ("INS", "仪器"), ("RES", "分辨率"), ("DAT", "日期")):
                if k in rec.meta:
                    m_items.append(f"{lab}={rec.meta[k]}")
            if m_items:
                info_parts.append("OPUS：" + " · ".join(m_items))
        if info_parts:
            self.lbl_info.setText(" ｜ ".join(info_parts))
            self.bnr_info.setVisible(True)
        else:
            self.bnr_info.setVisible(False)

        self._kpi_labels[0].setText(res.active_mode_label)
        self._kpi_labels[1].setText(f"{_fmt(res.F_alpha, 2)}%")
        self._kpi_labels[2].setText(f"{_fmt(res.F_beta, 2)}%")
        self._kpi_labels[3].setText(f"{_fmt(res.F_gamma, 2)}%")
        self._kpi_labels[4].setText(f"{_fmt(res.F_EA, 2)}%")
        self._kpi_labels[5].setText(_fmt(res.active_R2, 4))

        m3, m4 = res.mode3_amorphous, res.mode4_nnls
        if res.active_mode == "nnls_pure" and m4.get("ok"):
            self._kpi_labels[6].setText(f"t_eq {_fmt(m4['t_eq_um'], 2)}")
            self._kpi_labels[7].setText(f"{_fmt(m4['chi_am_pct'], 1)} / {_fmt(m4['chi_c_pct'], 1)}")
        elif m3.get("ok"):
            self._kpi_labels[6].setText(f"t_am {_fmt(m3['t_am_um'], 2)}")
            if m3["thickness_um"] > 0:
                self._kpi_labels[7].setText(f"{_fmt(m3['chi_am_pct'], 1)} / {_fmt(m3['chi_c_pct'], 1)}")
            else:
                self._kpi_labels[7].setText("未填膜厚")
        else:
            self._kpi_labels[6].setText("—")
            self._kpi_labels[7].setText("—")

    def _refresh_diag(self):
        res = self.results.get(self._current_idx)
        if res is None:
            self.lbl_diag.setText("请导入透射红外光谱（如 .0 / .dpt / .csv / .txt）。")
            return
        lines = list(res.diagnosis["summary_lines"])
        if res.auto_reason:
            lines.append(f"<span style='color:#1d4658;'><b>模式调度：</b>{res.auto_reason}</span>")
        if res.diagnosis["amorphous_600_warning"]:
            lines.append(f"<span style='color:#b45309;'><b>提示：</b>{res.diagnosis['amorphous_600_warning']}</span>")
        q = res.quality or {}
        if q:
            grade_col = {"high": "#15803d", "medium": "#b45309", "low": "#b91c1c"}.get(q.get("grade", ""), "#1f2d3d")
            lines.append(f"<br><span style='color:{grade_col};'><b>{q.get('summary', '')}</b></span>")
            for it in q.get("items", []):
                icon = "🔴" if it["level"] == "bad" else "🟡"
                col = "#b91c1c" if it["level"] == "bad" else "#b45309"
                lines.append(f"<span style='color:{col};'>{icon} <b>{it['label']}：</b>{it['detail']}</span>")
        self.lbl_diag.setText("<br>".join(lines))

    # ------------------------------------------------------------------ 绘图
    def _render_plots(self):
        self._render_full_plot()
        self._render_sub_plot()

    def _render_full_plot(self):
        fig = self.fig_full
        fig.clear()
        self._hover_points = []
        self._hover_annot = None
        self._hover_active_idx = -1

        rec = self._current_rec()
        res = self.results.get(self._current_idx) if rec else None
        if rec is None or res is None:
            ax = fig.add_subplot(111)
            ax.text(0.5, 0.5, "请导入或选择一条透射红外光谱", ha="center", va="center", color="#64748b", transform=ax.transAxes)
            ax.set_axis_off()
            self.canvas_full.draw_idle()
            return

        ax = fig.add_subplot(111)
        prep = res.prep
        wn = prep["wavenumber"]
        y_sm = prep["abs_smooth"]
        y_raw = prep["abs_raw"]
        bl = prep["als_baseline"]
        mode_rng = self.cmb_range.currentData()
        x_lo, x_hi = (400.0, 1500.0) if mode_rng == "fp" else (float(np.min(wn)), float(np.max(wn)))
        mask = (wn >= x_lo) & (wn <= x_hi)
        if not np.any(mask):
            mask = np.ones_like(wn, dtype=bool)
        xw, ys, yr, bw = wn[mask], y_sm[mask], y_raw[mask], bl[mask]

        ax.plot(xw, yr, color="#94a3b8", lw=0.75, alpha=0.55, label="原始 A")
        ax.plot(xw, ys, color="#1d4658", lw=1.25, label="SG 平滑 A")
        if rec.opt.baseline_mode == "als":
            ax.plot(xw, bw, color="#d97706", lw=1.0, ls="--", label="ALS 全局基线")

        # 饱和阈值线与高亮区
        sat_thr = float(prep["sat_threshold"])
        if float(np.max(yr)) > sat_thr * 0.85:
            ax.axhline(sat_thr, color="#dc2626", lw=0.9, ls=":", alpha=0.85, label=f"饱和线 A={sat_thr:g}")
            sat_m = yr > sat_thr
            if np.any(sat_m):
                ax.fill_between(xw, sat_thr, np.maximum(yr, sat_thr), where=sat_m, color="#ef4444", alpha=0.18)

        # 特征峰标注与悬浮元数据
        if self.chk_annot.isChecked():
            ymax = float(np.max(ys)) if len(ys) else 1.0
            ymin = float(np.min(ys)) if len(ys) else 0.0
            span = max(ymax - ymin, 0.1)
            drawn_annots: list[tuple[float, float]] = []
            for pk in res.diagnosis["peak_items"]:
                w0 = pk["wavenumber"]
                if not (x_lo <= w0 <= x_hi):
                    continue
                if not pk["detected"] and pk["level"] not in ("primary_exclusive", "dual_electroactive", "primary_amorphous"):
                    continue
                pt_x = pk["obs_wn"] if (pk["detected"] and math.isfinite(pk["obs_wn"])) else w0
                pt_y = float(np.interp(pt_x, wn, y_sm))
                col = PHASE_COLORS.get(pk["phase"], "#475569")
                marker = "o" if pk["detected"] else "x"
                ms = 5.5 if pk["detected"] else 4.5
                ax.plot(pt_x, pt_y, marker=marker, color=col, markersize=ms, zorder=5,
                        markeredgecolor="#ffffff" if pk["detected"] else col, markeredgewidth=0.6)
                # 仅标注关键峰文字避免拥挤，并按波数间距自动错层
                show_txt = pk["detected"] and pk["level"] in (
                    "primary_exclusive", "dual_electroactive", "primary_amorphous", "quant_companion", "caution"
                )
                if show_txt:
                    near_cnt = sum(1 for px, py in drawn_annots if abs(px - pt_x) < 42.0 and abs(py - pt_y) < 0.25 * span)
                    dy_off = 9 + (near_cnt % 3) * 12
                    tag = f"{int(round(w0))}" if abs(w0 - round(w0)) < 0.05 else f"{w0:g}"
                    if pk["status"] == "检出(肩峰)":
                        tag += "(sh)"
                    dx_off = -10 if abs(w0 - 1275.0) < 1.0 else (8 if abs(w0 - 1250.0) < 1.0 else 0)
                    ax.annotate(
                        tag, xy=(pt_x, pt_y), xytext=(dx_off, dy_off),
                        textcoords="offset points", ha="center", va="bottom",
                        fontsize=7.2, color=col, fontweight="bold",
                    )
                    drawn_annots.append((pt_x, pt_y))
                self._hover_points.append({
                    "x": pt_x, "y": pt_y, "pk": pk,
                })
            ax.set_ylim(ymin - 0.06 * span, ymax + 0.28 * span)

        self._hover_annot = ax.annotate(
            "", xy=(0, 0), xytext=(12, 12), textcoords="offset points",
            fontsize=7.8,
            bbox=dict(boxstyle="round,pad=0.35", fc="#fffff0", ec="#2b5f75", lw=0.9, alpha=0.96),
            arrowprops=dict(arrowstyle="->", color="#2b5f75", lw=0.8),
            zorder=20,
        )
        self._hover_annot.set_visible(False)

        ax.set_xlim(x_hi, x_lo) if self.chk_invert_x.isChecked() else ax.set_xlim(x_lo, x_hi)
        ax.set_xlabel(r"波数 ($\mathrm{cm^{-1}}$)", fontsize=8.8)
        ax.set_ylabel("吸光度 A", fontsize=8.8)
        ax.set_title(f"{rec.name} — 全谱透射红外特征峰诊断 ({rec.file_format})", fontsize=9.6, fontweight="bold", pad=6)
        ax.grid(True, alpha=0.4)
        ax.legend(loc="upper right", fontsize=7.5, ncol=3, frameon=True)
        fig.tight_layout(pad=1.0)
        self.canvas_full.draw_idle()

    def _on_full_hover(self, event):
        if event.inaxes is None or not self._hover_points or self._hover_annot is None:
            if self._hover_annot is not None and self._hover_annot.get_visible():
                self._hover_annot.set_visible(False)
                self._hover_active_idx = -1
                self.canvas_full.draw_idle()
            return
        ax = event.inaxes
        trans = ax.transData
        mx, my = event.x, event.y
        best_i = -1
        best_d2 = 16.0 ** 2
        for i, hp in enumerate(self._hover_points):
            px, py = trans.transform((hp["x"], hp["y"]))
            d2 = (mx - px) ** 2 + (my - py) ** 2
            if d2 < best_d2:
                best_d2 = d2
                best_i = i
        if best_i == self._hover_active_idx:
            return
        self._hover_active_idx = best_i
        if best_i < 0:
            self._hover_annot.set_visible(False)
            self.canvas_full.draw_idle()
            return
        hp = self._hover_points[best_i]
        pk = hp["pk"]
        refs = ", ".join(pk.get("refs", [])[:4])
        lines = [
            f"{pk['wavenumber']:g} cm⁻¹ [{pk['phase']}] · {pk['status']}",
            f"PED：{pk['ped']}",
        ]
        if pk.get("warning"):
            wtxt = str(pk["warning"])
            lines.append(f"警示：{wtxt[:48]}{'…' if len(wtxt) > 48 else ''}")
        if refs:
            lines.append(f"文献：{refs}")
        self._hover_annot.xy = (hp["x"], hp["y"])
        self._hover_annot.set_text("\n".join(lines))
        # 右侧接近边缘时向左弹出避免裁切
        xlim = ax.get_xlim()
        frac = (hp["x"] - xlim[0]) / (xlim[1] - xlim[0]) if xlim[1] != xlim[0] else 0.5
        self._hover_annot.set_position((-160, 12) if frac > 0.65 else (12, 12))
        self._hover_annot.set_visible(True)
        self.canvas_full.draw_idle()

    def _render_sub_plot(self):
        fig = self.fig_sub
        fig.clear()
        rec = self._current_rec()
        res = self.results.get(self._current_idx) if rec else None
        if rec is None or res is None:
            ax = fig.add_subplot(111)
            ax.text(0.5, 0.5, "无分析结果", ha="center", va="center", color="#64748b", transform=ax.transAxes)
            ax.set_axis_off()
            self.canvas_sub.draw_idle()
            return

        mode = res.active_mode
        inv = self.chk_invert_x.isChecked()
        if mode == "cai2017":
            self._draw_mode1_cai(fig, res, inv)
        elif mode == "amorphous_902":
            self._draw_mode3_amorphous(fig, res, inv)
        elif mode == "nnls_pure":
            self._draw_mode4_nnls(fig, res, inv)
        else:
            self._draw_mode2_deconv(fig, res, inv)

        self.canvas_sub.draw_idle()

    def _draw_mode1_cai(self, fig: Figure, res: F.FtirAnalysisResult, inv: bool):
        gs = GridSpec(1, 2, figure=fig, wspace=0.28)
        wn = res.prep["wavenumber"]
        yw = res.prep["abs_work"]
        fea = res.fea
        m1 = res.mode1_cai

        ax1 = fig.add_subplot(gs[0, 0])
        mk = (wn >= 740.0) & (wn <= 870.0)
        ax1.plot(wn[mk], yw[mk], color="#1d4658", lw=1.3, label="光谱")
        bx7, by7 = fea["bl_763"]
        if bx7:
            ax1.plot(bx7, by7, color="#7c3aed", ls="--", lw=1.0, label=f"763 基线 (I={fea['I_763']:.3f})")
        bx8, by8 = fea["bl_840"]
        if bx8:
            ax1.plot(bx8, by8, color="#0f766e", ls="--", lw=1.0, label=f"840* 基线 (I={fea['I_840']:.3f})")
        ax1.set_xlim(870, 740) if inv else ax1.set_xlim(740, 870)
        ax1.set_xlabel(r"波数 ($\mathrm{cm^{-1}}$)", fontsize=8.5)
        ax1.set_ylabel("吸光度 A", fontsize=8.5)
        ax1.set_title(f"模式 1a：763/840* 基线 (F_EA={fea['F_EA_percent']:.2f}%)", fontsize=9.0, fontweight="bold")
        ax1.legend(fontsize=7.3, frameon=True)
        ax1.grid(True, alpha=0.4)

        ax2 = fig.add_subplot(gs[0, 1])
        mk2 = (wn >= 1210.0) & (wn <= 1295.0)
        l_spec, = ax2.plot(wn[mk2], yw[mk2], color="#1d4658", lw=1.3, label="光谱 A")
        if math.isfinite(m1["A_1275"]):
            ax2.axhline(m1["A_1275"], color="#2563eb", ls=":", lw=0.85, alpha=0.7)
        if math.isfinite(m1["A_1260"]):
            ax2.axhline(m1["A_1260"], color="#2563eb", ls="--", lw=0.85, alpha=0.6)
        handles = [l_spec]
        sh = res.shoulder
        if sh["x_win"]:
            ax2b = ax2.twinx()
            l_d2, = ax2b.plot(sh["x_win"], sh["d2_win"], color="#d97706", lw=0.95, alpha=0.85, label="二阶导 A''(ν)")
            ax2b.axhline(0, color="#94a3b8", ls=":", lw=0.6)
            ax2b.set_ylabel("A''(ν)", color="#b45309", fontsize=8.0)
            ax2b.tick_params(axis="y", colors="#b45309", labelsize=7.5)
            handles.append(l_d2)
        ax2.set_xlim(1295, 1210) if inv else ax2.set_xlim(1210, 1295)
        ax2.set_xlabel(r"波数 ($\mathrm{cm^{-1}}$)", fontsize=8.5)
        ax2.set_ylabel("吸光度 A", fontsize=8.5)
        ax2.set_title(
            f"模式 1b：P2VHR 诊断 (ΔH_β'={m1['dH_beta']:.3f}, ΔH_γ'={m1['dH_gamma']:.3f})",
            fontsize=9.0, fontweight="bold",
        )
        ax2.legend(handles=handles, loc="upper left", fontsize=7.3, frameon=True)
        ax2.grid(True, alpha=0.4)
        fig.subplots_adjust(left=0.07, right=0.92, top=0.88, bottom=0.15)

    def _draw_mode2_deconv(self, fig: Figure, res: F.FtirAnalysisResult, inv: bool):
        m2 = res.mode2_deconv
        if not m2.get("ok"):
            ax = fig.add_subplot(111)
            ax.text(0.5, 0.5, m2.get("error", "模式 2 分峰未收敛"), ha="center", va="center", color="#b91c1c", transform=ax.transAxes)
            ax.set_axis_off()
            return
        gs = GridSpec(2, 1, figure=fig, height_ratios=[3.6, 1.1], hspace=0.08)
        ax = fig.add_subplot(gs[0])
        axr = fig.add_subplot(gs[1], sharex=ax)
        x = np.asarray(m2["x_window"])
        yc = np.asarray(m2["y_corr"])
        yf = np.asarray(m2["y_fit"])
        rs = np.asarray(m2["residual"])

        ax.plot(x, yc, color="#1f2937", lw=1.35, label="纯晶相差谱" if m2.get("am_sub_used") else "扣基线原谱")
        if m2.get("am_sub_used"):
            y_am_sub = np.asarray(m2.get("am_sub_curve", np.zeros_like(yc)))
            ax.plot(x, y_am_sub, color="#2a9d5b", lw=1.0, ls=":", label=f"扣除纯非晶谱 (F={m2['am_sub_factor']:.2f})")
        ax.plot(x, yf, color="#dc2626", lw=1.2, ls="--", label=f"总拟合 (R²={m2['R2']:.4f})")
        for pk in m2["peak_params"]:
            col = SUBPEAK_COLORS.get(pk["key"], "#475569")
            sub = np.asarray(m2["sub_curves"][pk["key"]])
            ax.fill_between(x, 0, sub, color=col, alpha=0.22)
            ax.plot(x, sub, color=col, lw=1.0, label=f"{pk['name']} ({pk['area']:.2f})")
        ax.set_ylabel("扣基线吸光度", fontsize=8.5)
        am_tag = f" [扣非晶F={m2['am_sub_factor']:.2f}]" if m2.get("am_sub_used") else ""
        ax.set_title(
            rf"模式 2：1140–1320 $\mathrm{{cm^{{-1}}}}$ 多高斯分峰{am_tag} (F(β)={m2['F_beta_percent']:.2f}%, F(γ)={m2['F_gamma_percent']:.2f}%, R²={m2['R2']:.4f})",
            fontsize=9.0, fontweight="bold", pad=5,
        )
        ax.legend(loc="upper right", fontsize=7.0, ncol=3, frameon=True)
        ax.grid(True, alpha=0.4)
        ax.tick_params(labelbottom=False)

        axr.axhline(0, color="#64748b", lw=0.8, ls=":")
        axr.plot(x, rs, color="#334155", lw=0.95)
        axr.set_xlabel(r"波数 ($\mathrm{cm^{-1}}$)", fontsize=8.5)
        axr.set_ylabel("残差", fontsize=8.2)
        axr.grid(True, alpha=0.35)
        ax.set_xlim(float(np.max(x)), float(np.min(x))) if inv else ax.set_xlim(float(np.min(x)), float(np.max(x)))
        fig.subplots_adjust(left=0.075, right=0.975, top=0.89, bottom=0.14)

    def _draw_mode3_amorphous(self, fig: Figure, res: F.FtirAnalysisResult, inv: bool):
        m3 = res.mode3_amorphous
        if not m3.get("ok"):
            ax = fig.add_subplot(111)
            ax.text(0.5, 0.5, m3.get("error", "模式 3 拟合失败"), ha="center", va="center", color="#b91c1c", transform=ax.transAxes)
            ax.set_axis_off()
            return
        gs = GridSpec(2, 1, figure=fig, height_ratios=[3.6, 1.1], hspace=0.08)
        ax = fig.add_subplot(gs[0])
        axr = fig.add_subplot(gs[1], sharex=ax)
        x = np.asarray(m3["x_window"])
        yc = np.asarray(m3["y_corr"])
        yf = np.asarray(m3["y_fit"])
        rs = np.asarray(m3["residual"])

        ax.plot(x, yc, color="#1f2937", lw=1.35, label="扣基线原谱")
        ax.plot(x, yf, color="#dc2626", lw=1.2, ls="--", label=f"总拟合 (R²={m3['R2']:.4f})")
        for pk in m3["peak_params"]:
            col = SUBPEAK_COLORS.get(pk["key"], "#475569")
            sub = np.asarray(m3["sub_curves"][pk["key"]])
            ax.fill_between(x, 0, sub, color=col, alpha=0.28 if pk["phase"] == "Amorphous" else 0.16)
            ax.plot(x, sub, color=col, lw=1.05, label=f"{pk['name']} ({pk['area']:.2f})")

        ttl = rf"模式 3：902.5 $\mathrm{{cm^{{-1}}}}$ 非晶肩峰分峰 (t_am={m3['t_am_um']:.2f} µm"
        if m3["thickness_um"] > 0:
            ttl += f", χ_am={m3['chi_am_pct']:.1f}%, χ_c={m3['chi_c_pct']:.1f}%"
        ttl += f", R²={m3['R2']:.4f})"
        ax.set_title(ttl, fontsize=9.1, fontweight="bold", pad=5)
        ax.set_ylabel("扣基线吸光度", fontsize=8.5)
        ax.legend(loc="upper right", fontsize=7.2, ncol=2, frameon=True)
        ax.grid(True, alpha=0.4)
        ax.tick_params(labelbottom=False)

        axr.axhline(0, color="#64748b", lw=0.8, ls=":")
        axr.plot(x, rs, color="#334155", lw=0.95)
        axr.set_xlabel(r"波数 ($\mathrm{cm^{-1}}$)", fontsize=8.5)
        axr.set_ylabel("残差", fontsize=8.2)
        axr.grid(True, alpha=0.35)
        ax.set_xlim(float(np.max(x)), float(np.min(x))) if inv else ax.set_xlim(float(np.min(x)), float(np.max(x)))
        fig.subplots_adjust(left=0.075, right=0.975, top=0.89, bottom=0.14)

    def _draw_mode4_nnls(self, fig: Figure, res: F.FtirAnalysisResult, inv: bool):
        m4 = res.mode4_nnls
        if not m4.get("ok"):
            ax = fig.add_subplot(111)
            msg = m4.get("warning", "尚未加载四相纯标准谱")
            if m4.get("disabled_by_als"):
                ax.text(
                    0.5, 0.5,
                    f"{msg}\n\n提示：将左侧【基线模式】切回「局部线性基线」即可恢复模式 4。",
                    ha="center", va="center", color="#92400e", fontsize=9.5, transform=ax.transAxes,
                    bbox=dict(boxstyle="round,pad=0.6", fc="#fffbeb", ec="#fcd34d"),
                )
            else:
                ax.text(
                    0.5, 0.5,
                    f"{msg}\n\n提示：点击左侧【管理四相纯谱库…】即可导入单相文件或多列合并表。",
                    ha="center", va="center", color="#1e40af", fontsize=9.5, transform=ax.transAxes,
                    bbox=dict(boxstyle="round,pad=0.6", fc="#eff6ff", ec="#93c5fd"),
                )
            ax.set_axis_off()
            return
        gs = GridSpec(2, 1, figure=fig, height_ratios=[3.6, 1.1], hspace=0.08)
        ax = fig.add_subplot(gs[0])
        axr = fig.add_subplot(gs[1], sharex=ax)
        x = np.asarray(m4["x_window"])
        yo = np.asarray(m4["y_obs"])
        yf = np.asarray(m4["y_fit"])
        rs = np.asarray(m4["residual"])
        sat_m = np.asarray(m4["sat_mask"], dtype=bool)

        ax.plot(x, yo, color="#1f2937", lw=1.25, label="实测 A")
        ax.plot(x, yf, color="#dc2626", lw=1.15, ls="--", label=f"NNLS 重构 (R²={m4['R2']:.4f})")
        for pk in F.PURE_PHASE_KEYS:
            c = np.asarray(m4["phase_curves"][pk])
            col = PHASE_COLORS[pk]
            ax.fill_between(x, 0, c, color=col, alpha=0.16)
            ax.plot(x, c, color=col, lw=0.95, label=f"{F.PURE_PHASE_LABELS[pk]} ({m4['t_phases_um'][pk]:.2f}µm)")
        if np.any(sat_m):
            ax.scatter(x[sat_m], yo[sat_m], s=5, color="#ef4444", alpha=0.5, label=f"已屏蔽饱和点({m4['masked_sat_count']})")

        ax.set_title(
            f"模式 4：四相纯谱 NNLS (t_eq={m4['t_eq_um']:.2f} µm, χ_am={m4['chi_am_pct']:.1f}%, χ_c={m4['chi_c_pct']:.1f}%, R²={m4['R2']:.4f})",
            fontsize=9.1, fontweight="bold", pad=5,
        )
        ax.set_ylabel("吸光度 A", fontsize=8.5)
        ax.legend(loc="upper right", fontsize=6.9, ncol=3, frameon=True)
        ax.grid(True, alpha=0.4)
        ax.tick_params(labelbottom=False)

        axr.axhline(0, color="#64748b", lw=0.8, ls=":")
        axr.plot(x, rs, color="#334155", lw=0.9)
        axr.set_xlabel(r"波数 ($\mathrm{cm^{-1}}$)", fontsize=8.5)
        axr.set_ylabel("残差", fontsize=8.2)
        axr.grid(True, alpha=0.35)
        ax.set_xlim(float(np.max(x)), float(np.min(x))) if inv else ax.set_xlim(float(np.min(x)), float(np.max(x)))
        fig.subplots_adjust(left=0.075, right=0.975, top=0.89, bottom=0.14)

    # ------------------------------------------------------------------ 表格刷新
    def _refresh_compare_tables(self):
        res = self.results.get(self._current_idx)
        if res is None:
            self.tbl_cmp.clearContents()
            self.tbl_peaks.setRowCount(0)
            self.tbl_db.setRowCount(0)
            return

        m1, m2, m3, m4 = res.mode1_cai, res.mode2_deconv, res.mode3_amorphous, res.mode4_nnls
        cmp_rows = [
            [
                "模式 1：Cai 2017 (P2VHR)", _fmt(m1["F_EA_percent"], 2),
                _fmt(m1["F_alpha_percent"], 2), _fmt(m1["F_beta_percent"], 2), _fmt(m1["F_gamma_percent"], 2),
                "—", f"ΔH_β'={m1['dH_beta']:.4f}, ΔH_γ'={m1['dH_gamma']:.4f}" + (" [肩峰归零]" if m1["dH_beta"] == 0 and res.shoulder["is_shoulder_trap"] else ""),
            ],
            [
                "模式 2：局部分峰 2023", _fmt(m2.get("F_EA_percent"), 2),
                _fmt(m2.get("F_alpha_percent"), 2), _fmt(m2.get("F_beta_percent"), 2), _fmt(m2.get("F_gamma_percent"), 2),
                _fmt(m2.get("R2"), 4),
                (
                    f"R(β/γ)={m2['R_beta_gamma']:.3f}, {'β双高斯' if m2.get('beta_double_gaussian') else 'β单高斯'}"
                    + (f", {m2['hit_bound_count']}个子峰触界(共{len(m2['peak_params'])}峰)" if m2.get("hit_bound_count", 0) > 0 else "")
                    + (f", 扣非晶F={m2['am_sub_factor']:.2f}" if m2.get("am_sub_used") else "")
                ) if m2.get("ok") else m2.get("error", "失败"),
            ],
            [
                "模式 3：902.5 非晶定量", _fmt(res.fea["F_EA_percent"], 2), "—", "—", "—",
                _fmt(m3.get("R2"), 4),
                (
                    f"t_am={m3['t_am_um']:.2f} µm (740参考={_fmt(m3['t_am_740_ref_um'], 2)})"
                    + (f" | χ_am={m3['chi_am_pct']:.1f}%, χ_c={m3['chi_c_pct']:.1f}%" if m3["thickness_um"] > 0 else " | 未填膜厚")
                ) if m3.get("ok") else m3.get("error", "失败"),
            ],
            [
                "模式 4：四相纯谱 NNLS",
                _fmt(m4.get("F_EA_percent"), 2) if m4.get("ok") else "—",
                _fmt(m4.get("F_alpha_percent"), 2) if m4.get("ok") else "—",
                _fmt(m4.get("F_beta_percent"), 2) if m4.get("ok") else "—",
                _fmt(m4.get("F_gamma_percent"), 2) if m4.get("ok") else "—",
                _fmt(m4.get("R2"), 4) if m4.get("ok") else "—",
                (
                    f"t_eq={m4['t_eq_um']:.2f} µm | χ_am={m4['chi_am_pct']:.1f}%, χ_c={m4['chi_c_pct']:.1f}% | 屏蔽{m4['masked_sat_count']}点"
                ) if m4.get("ok") else (
                    "已开启 ALS 基线（模式 4 禁用）" if m4.get("disabled_by_als") else "待加载四相纯谱库"
                ),
            ],
        ]
        for r, vals in enumerate(cmp_rows):
            for c, val in enumerate(vals):
                it = QTableWidgetItem(str(val))
                if (r == 0 and res.active_mode == "cai2017") or (r == 1 and res.active_mode == "deconv2023") or (r == 2 and res.active_mode == "amorphous_902") or (r == 3 and res.active_mode == "nnls_pure"):
                    it.setBackground(QBrush(QColor("#e8f4f8")))
                self.tbl_cmp.setItem(r, c, it)

        # 分峰子峰参数表
        if res.active_mode == "amorphous_902" and m3.get("ok"):
            pks = m3["peak_params"]
        elif m2.get("ok"):
            pks = m2["peak_params"]
        else:
            pks = []
        self.tbl_peaks.setRowCount(len(pks))
        for r, pk in enumerate(pks):
            vals = [
                pk["name"], pk["phase"], pk["func"], _fmt(pk["center"], 2),
                _fmt(pk["sigma"], 2), _fmt(pk["fwhm"], 2),
                f"{pk['amp']:.3f} / {pk['area']:.2f}",
                ("触界 " if pk["hit_bound"] else "正常 ") + pk["bounds"],
            ]
            for c, v in enumerate(vals):
                it = QTableWidgetItem(v)
                if pk["hit_bound"] and c == 7:
                    it.setForeground(QBrush(QColor("#b45309")))
                self.tbl_peaks.setItem(r, c, it)

        # 全特征峰定性清单
        all_rows = []
        for b in res.diagnosis["backbone_items"]:
            all_rows.append([
                "本体骨架", f"{b['center']:g}", "骨架", b["status"],
                _fmt(b["obs_wn"], 1), _fmt(b["local_height"], 3), b["ped"], b["note"], b["detected"],
            ])
        for pk in res.diagnosis["peak_items"]:
            tail = ((pk["warning"] or "") + " | " + ", ".join(pk["refs"])).strip(" |")
            all_rows.append([
                "特征峰", f"{pk['wavenumber']:g}", pk["phase"], pk["status"],
                _fmt(pk["obs_wn"], 1), _fmt(pk["local_height"], 3), pk["ped"], tail, pk["detected"],
            ])
        self.tbl_db.setRowCount(len(all_rows))
        for r, vals in enumerate(all_rows):
            det = vals[-1]
            for c, v in enumerate(vals[:-1]):
                it = QTableWidgetItem(str(v))
                if c == 3:
                    it.setForeground(QBrush(QColor("#15803d" if det else "#94a3b8")))
                self.tbl_db.setItem(r, c, it)

    def _refresh_batch_table(self):
        self.tbl_batch.setRowCount(len(self.recs))
        for i, rec in enumerate(self.recs):
            res = self.results.get(i)
            if res is None:
                self.tbl_batch.setItem(i, 0, QTableWidgetItem(rec.name))
                self.tbl_batch.setItem(i, 1, QTableWidgetItem(rec.file_format))
                continue
            p = res.prep
            m2, m3, m4 = res.mode2_deconv, res.mode3_amorphous, res.mode4_nnls
            vals = [
                rec.name, rec.file_format, _fmt(p["max_fingerprint_absorbance"], 2),
                "是" if p["saturation_warning"] else "否",
                "是" if res.shoulder["is_shoulder_trap"] else "否",
                res.diagnosis["ea_840_assignment"],
                _fmt(res.fea["F_EA_percent"], 1),
                _fmt(m2.get("F_alpha_percent"), 1),
                _fmt(m2.get("F_beta_percent"), 1),
                _fmt(m2.get("F_gamma_percent"), 1),
                _fmt(m2.get("R2"), 4),
                _fmt(m3.get("t_am_um"), 2),
                _fmt(m3.get("chi_am_pct"), 1) if m3.get("thickness_um", 0) > 0 else "—",
                f"{m4['t_eq_um']:.2f} / {m4['R2']:.4f}" if m4.get("ok") else "未加载",
            ]
            for c, v in enumerate(vals):
                it = QTableWidgetItem(str(v))
                if c == 3 and p["saturation_warning"]:
                    it.setForeground(QBrush(QColor("#b91c1c")))
                elif c == 4 and res.shoulder["is_shoulder_trap"]:
                    it.setForeground(QBrush(QColor("#b45309")))
                self.tbl_batch.setItem(i, c, it)

    # ------------------------------------------------------------------ 导出
    def export_current_report(self):
        rec = self._current_rec()
        if rec is None:
            return
        res = self.results.get(self._current_idx) or self._analyze_index(self._current_idx)
        if res is None:
            return
        self.export_dir.mkdir(exist_ok=True)
        safe = rec.name.replace("/", "_").replace("\\", "_")
        path, _ = QFileDialog.getSaveFileName(
            self, "导出 FTIR 当前样品完整报告 (5表 Excel)",
            str(self.export_dir / f"{safe}_FTIR_5sheet_report.xlsx"), "Excel (*.xlsx)",
        )
        if not path:
            return
        p = Path(path)
        if p.suffix.lower() != ".xlsx":
            p = p.with_suffix(".xlsx")
        try:
            F.write_ftir_report_xlsx(p, rec, res)
            mw = self.window()
            if hasattr(mw, "statusBar"):
                mw.statusBar().showMessage(f"已导出 FTIR 5 表报告：{p}")
        except Exception as ex:
            QMessageBox.warning(self, "导出失败", str(ex))

    def export_batch_summary(self):
        if not self.recs:
            return
        self.batch_analyze_all()
        self.export_dir.mkdir(exist_ok=True)
        path, _ = QFileDialog.getSaveFileName(
            self, "导出 FTIR 批量汇总表",
            str(self.export_dir / "FTIR_multi_sample_summary.xlsx"), "Excel (*.xlsx)",
        )
        if not path:
            return
        p = Path(path)
        if p.suffix.lower() != ".xlsx":
            p = p.with_suffix(".xlsx")
        try:
            pairs = [(rec, self.results.get(i)) for i, rec in enumerate(self.recs)]
            F.write_ftir_batch_summary_xlsx(p, pairs)
            mw = self.window()
            if hasattr(mw, "statusBar"):
                mw.statusBar().showMessage(f"已导出 FTIR 批量汇总：{p}")
        except Exception as ex:
            QMessageBox.warning(self, "导出失败", str(ex))

    def export_figure(self):
        rec = self._current_rec()
        if rec is None:
            return
        self.export_dir.mkdir(exist_ok=True)
        safe = rec.name.replace("/", "_").replace("\\", "_")
        path, sel = QFileDialog.getSaveFileName(
            self, "保存高清分峰图",
            str(self.export_dir / f"{safe}_FTIR_deconv.png"),
            "PNG 高清位图 (*.png);;SVG 矢量图 (*.svg)",
        )
        if not path:
            return
        p = Path(path)
        if p.suffix.lower() not in (".png", ".svg"):
            p = p.with_suffix(".svg" if "svg" in sel.lower() else ".png")
        try:
            if self._hover_annot is not None:
                self._hover_annot.set_visible(False)
            self.fig_sub.savefig(p, dpi=300, bbox_inches="tight", facecolor="#ffffff")
            p_full = p.with_name(f"{p.stem}_full{p.suffix}")
            self.fig_full.savefig(p_full, dpi=300, bbox_inches="tight", facecolor="#ffffff")
            mw = self.window()
            if hasattr(mw, "statusBar"):
                mw.statusBar().showMessage(f"已保存高清图：{p} 与 {p_full}")
        except Exception as ex:
            QMessageBox.warning(self, "保存图片失败", str(ex))
