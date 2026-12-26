"""2D-WAXS 发表级伪彩图绘制与晶面取向度（Polanyi / Herman）计算标签页组件。"""
from __future__ import annotations

import math
from pathlib import Path

import numpy as np
from matplotlib import patheffects as pe
from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg as Canvas
from matplotlib.backends.backend_qtagg import NavigationToolbar2QT as Toolbar
from matplotlib.figure import Figure
from matplotlib.patches import Circle
from PySide6.QtCore import Qt
from PySide6.QtGui import QColor
from PySide6.QtWidgets import (
    QAbstractItemView,
    QCheckBox,
    QColorDialog,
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
    QListWidget,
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

import waxs2d_core as C2

CMAP_CHOICES = [
    "turbo",
    "jet",
    "viridis",
    "inferno",
    "plasma",
    "magma",
    "hot",
    "RdYlBu_r",
    "Spectral_r",
    "gray",
]


def _make_card(margins=(10, 8, 10, 8), spacing=6) -> tuple[QFrame, QVBoxLayout]:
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


def _fmt(v: float, nd: int = 4) -> str:
    if v is None or not math.isfinite(float(v)):
        return "—"
    return f"{float(v):.{nd}f}"


class _PasteAzimuthDialog(QDialog):
    def __init__(self, parent=None):
        super().__init__(parent)
        self.setWindowTitle("手动粘贴两列方位角数据 (χ°, Intensity)")
        self.resize(480, 420)
        lay = QVBoxLayout(self)
        form = QFormLayout()
        self.ed_name = QLineEdit("pasted_azimuth")
        form.addRow("样品名称", self.ed_name)
        lay.addLayout(form)
        lay.addWidget(QLabel("请粘贴两列数据（支持 Tab / 空格 / 逗号分隔，自动忽略表头与 NaN）："))
        self.txt = QPlainTextEdit()
        self.txt.setPlaceholderText("0\t126.90\n1\t122.53\n2\t112.13\n...")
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


class Waxs2DTab(QWidget):
    """集成 2D 伪彩图绘制 + Polanyi/Herman 晶面取向度计算的独立标签页。"""

    def __init__(self, parent=None, export_dir: Path | None = None):
        super().__init__(parent)
        self.export_dir = Path(export_dir) if export_dir else Path.cwd() / "exports"
        self.recs_2d: list[C2.Image2DRecord] = []
        self.opts_2d = C2.Plot2DOptions()
        self._syncing_2d = False
        self._last_2d_ax = None
        self._drag_target: tuple[str, int] | None = None
        self._drag_offset: tuple[float, float] = (0.0, 0.0)

        self.recs_ori: list[C2.OrientationRecord] = []
        self.res_ori: dict[int, C2.OrientationResult] = {}
        self.opts_ori = C2.OrientationOptions()
        self._syncing_ori = False
        self._last_clim: tuple[float, float] = (0.0, 17.0)

        root = QVBoxLayout(self)
        root.setContentsMargins(6, 6, 6, 6)
        root.setSpacing(6)

        self.subtabs = QTabWidget()
        root.addWidget(self.subtabs, 1)

        self._build_2d_plot_subtab()
        self._build_orientation_subtab()

    # ==================================================================
    # 子页 1：2D 伪彩图绘制
    # ==================================================================
    def _build_2d_plot_subtab(self):
        page = QWidget()
        outer = QHBoxLayout(page)
        outer.setContentsMargins(4, 4, 4, 4)
        outer.setSpacing(8)

        # ---- 左侧滚动控制栏
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QFrame.Shape.NoFrame)
        scroll.setFixedWidth(415)
        ctrl_host = QWidget()
        ctrl = QVBoxLayout(ctrl_host)
        ctrl.setContentsMargins(0, 0, 4, 0)
        ctrl.setSpacing(8)

        # 卡片 1：2D 样品列表
        c1, l1 = _make_card()
        l1.addWidget(_section_title("1. 2D 样品列表 (.ctxti / .edf)"))
        self.lst_2d = QListWidget()
        self.lst_2d.setMaximumHeight(110)
        self.lst_2d.currentRowChanged.connect(self._on_2d_sample_changed)
        l1.addWidget(self.lst_2d)
        r1 = QHBoxLayout()
        b_imp = QPushButton("导入 2D 图…")
        b_imp.setProperty("accent", "primary")
        b_imp.clicked.connect(self.import_2d_dialog)
        b_del = QPushButton("删除")
        b_del.clicked.connect(self.delete_2d_sample)
        b_bexp = QPushButton("批量导出…")
        b_bexp.clicked.connect(self.batch_export_2d)
        r1.addWidget(b_imp)
        r1.addWidget(b_del)
        r1.addWidget(b_bexp)
        l1.addLayout(r1)
        ctrl.addWidget(c1)

        # 卡片 2：强度与色带
        c2, l2 = _make_card()
        l2.addWidget(_section_title("2. 强度映射与伪彩色带"))
        f2 = QFormLayout()
        f2.setHorizontalSpacing(8)
        f2.setVerticalSpacing(5)

        h_cmap = QHBoxLayout()
        self.cmb_cmap = QComboBox()
        self.cmb_cmap.addItems(CMAP_CHOICES)
        self.cmb_cmap.setMinimumWidth(90)
        self.cmb_cmap.currentTextChanged.connect(self._on_2d_opt_changed)
        self.chk_cmap_rev = QCheckBox("反转")
        self.chk_cmap_rev.toggled.connect(self._on_2d_opt_changed)
        h_cmap.addWidget(self.cmb_cmap, 1)
        h_cmap.addWidget(self.chk_cmap_rev)
        f2.addRow("色带", h_cmap)

        h_sc = QHBoxLayout()
        self.cmb_scale = QComboBox()
        self.cmb_scale.addItem("对数 log(1+I)", "log1p")
        self.cmb_scale.addItem("幂次 Gamma", "gamma")
        self.cmb_scale.addItem("线性 Linear", "linear")
        self.cmb_scale.addItem("双曲反正弦 asinh", "asinh")
        self.cmb_scale.setMinimumWidth(90)
        self.cmb_scale.currentIndexChanged.connect(self._on_2d_opt_changed)
        self.spn_gamma = QDoubleSpinBox()
        self.spn_gamma.setRange(0.05, 5.0)
        self.spn_gamma.setSingleStep(0.05)
        self.spn_gamma.setValue(0.45)
        self.spn_gamma.setPrefix("γ=")
        self.spn_gamma.setMaximumWidth(78)
        self.spn_gamma.valueChanged.connect(self._on_2d_opt_changed)
        h_sc.addWidget(self.cmb_scale, 1)
        h_sc.addWidget(self.spn_gamma)
        f2.addRow("标尺", h_sc)

        h_pct = QHBoxLayout()
        self.chk_auto_clim = QCheckBox("自动%")
        self.chk_auto_clim.setChecked(True)
        self.chk_auto_clim.toggled.connect(self._on_2d_opt_changed)
        self.spn_plo = QDoubleSpinBox()
        self.spn_plo.setRange(0.0, 99.0)
        self.spn_plo.setValue(1.0)
        self.spn_plo.setDecimals(1)
        self.spn_plo.setMaximumWidth(64)
        self.spn_plo.valueChanged.connect(self._on_2d_opt_changed)
        self.spn_phi = QDoubleSpinBox()
        self.spn_phi.setRange(0.5, 100.0)
        self.spn_phi.setValue(99.5)
        self.spn_phi.setDecimals(1)
        self.spn_phi.setMaximumWidth(64)
        self.spn_phi.valueChanged.connect(self._on_2d_opt_changed)
        h_pct.addWidget(self.chk_auto_clim)
        h_pct.addWidget(self.spn_plo)
        h_pct.addWidget(QLabel("–"))
        h_pct.addWidget(self.spn_phi)
        f2.addRow("百分位", h_pct)

        h_mm = QHBoxLayout()
        self.spn_vmin = QDoubleSpinBox()
        self.spn_vmin.setRange(-1e9, 1e9)
        self.spn_vmin.setDecimals(2)
        self.spn_vmin.setValue(0.0)
        self.spn_vmin.setMinimumWidth(65)
        self.spn_vmin.valueChanged.connect(self._on_2d_manual_clim)
        self.spn_vmax = QDoubleSpinBox()
        self.spn_vmax.setRange(-1e9, 1e9)
        self.spn_vmax.setDecimals(2)
        self.spn_vmax.setValue(17.0)
        self.spn_vmax.setMinimumWidth(65)
        self.spn_vmax.valueChanged.connect(self._on_2d_manual_clim)
        h_mm.addWidget(self.spn_vmin, 1)
        h_mm.addWidget(QLabel("–"))
        h_mm.addWidget(self.spn_vmax, 1)
        f2.addRow("显示区间", h_mm)
        l2.addLayout(f2)

        h_lock = QHBoxLayout()
        self.chk_lock_clim = QCheckBox("锁定多图统一色标")
        self.chk_lock_clim.toggled.connect(self._on_lock_clim_toggled)
        self.chk_median = QCheckBox("3×3 中值去噪")
        self.chk_median.toggled.connect(self._on_2d_opt_changed)
        h_lock.addWidget(self.chk_lock_clim)
        h_lock.addWidget(self.chk_median)
        l2.addLayout(h_lock)

        h_bs = QHBoxLayout()
        self.chk_bs = QCheckBox("Beamstop 视觉遮罩")
        self.chk_bs.toggled.connect(self._on_2d_opt_changed)
        self.spn_bs_r = QDoubleSpinBox()
        self.spn_bs_r.setRange(0.0, 400.0)
        self.spn_bs_r.setValue(35.0)
        self.spn_bs_r.setSuffix(" px")
        self.spn_bs_r.setMaximumWidth(86)
        self.spn_bs_r.valueChanged.connect(self._on_2d_opt_changed)
        h_bs.addWidget(self.chk_bs)
        h_bs.addWidget(self.spn_bs_r)
        l2.addLayout(h_bs)
        ctrl.addWidget(c2)

        # 卡片 3：构图与几何
        c3, l3 = _make_card()
        l3.addWidget(_section_title("3. 构图、裁剪与几何参数"))
        f3 = QFormLayout()
        f3.setHorizontalSpacing(8)
        f3.setVerticalSpacing(5)

        h_rot = QHBoxLayout()
        self.cmb_rot = QComboBox()
        for ang in (0, 90, 180, 270):
            self.cmb_rot.addItem(f"{ang}°", ang)
        self.cmb_rot.currentIndexChanged.connect(self._on_2d_opt_changed)
        self.chk_fliph = QCheckBox("水平翻转")
        self.chk_fliph.toggled.connect(self._on_2d_opt_changed)
        self.chk_flipv = QCheckBox("垂直翻转")
        self.chk_flipv.toggled.connect(self._on_2d_opt_changed)
        h_rot.addWidget(self.cmb_rot)
        h_rot.addWidget(self.chk_fliph)
        h_rot.addWidget(self.chk_flipv)
        f3.addRow("旋转/镜像", h_rot)

        self.cmb_crop = QComboBox()
        self.cmb_crop.addItem("完整原图", "full")
        self.cmb_crop.addItem("光束中心对称正方形", "square_center")
        self.cmb_crop.addItem("自定义像素范围", "custom")
        self.cmb_crop.currentIndexChanged.connect(self._on_crop_mode_changed)
        f3.addRow("裁剪模式", self.cmb_crop)

        self.spn_crop_half = QSpinBox()
        self.spn_crop_half.setRange(50, 4000)
        self.spn_crop_half.setValue(550)
        self.spn_crop_half.setSuffix(" px (半边长)")
        self.spn_crop_half.valueChanged.connect(self._on_2d_opt_changed)
        self.row_crop_half_lbl = QLabel("正方形尺寸")
        f3.addRow(self.row_crop_half_lbl, self.spn_crop_half)

        self.w_crop_custom = QWidget()
        hc = QHBoxLayout(self.w_crop_custom)
        hc.setContentsMargins(0, 0, 0, 0)
        hc.setSpacing(3)
        self.spn_cx1 = QSpinBox()
        self.spn_cx2 = QSpinBox()
        self.spn_cy1 = QSpinBox()
        self.spn_cy2 = QSpinBox()
        for sp, val in ((self.spn_cx1, 0), (self.spn_cx2, 1341), (self.spn_cy1, 0), (self.spn_cy2, 1201)):
            sp.setRange(0, 10000)
            sp.setValue(val)
            sp.valueChanged.connect(self._on_2d_opt_changed)
        hc.addWidget(QLabel("X:"))
        hc.addWidget(self.spn_cx1)
        hc.addWidget(self.spn_cx2)
        hc.addWidget(QLabel("Y:"))
        hc.addWidget(self.spn_cy1)
        hc.addWidget(self.spn_cy2)
        self.row_crop_custom_lbl = QLabel("范围")
        f3.addRow(self.row_crop_custom_lbl, self.w_crop_custom)

        h_ctr = QHBoxLayout()
        self.spn_geom_cx = QDoubleSpinBox()
        self.spn_geom_cx.setRange(-2000, 10000)
        self.spn_geom_cx.setDecimals(2)
        self.spn_geom_cx.setValue(C2.DEFAULT_CENTER_X)
        self.spn_geom_cx.valueChanged.connect(self._on_geom_changed)
        self.spn_geom_cz = QDoubleSpinBox()
        self.spn_geom_cz.setRange(-2000, 10000)
        self.spn_geom_cz.setDecimals(2)
        self.spn_geom_cz.setValue(C2.DEFAULT_CENTER_Z)
        self.spn_geom_cz.valueChanged.connect(self._on_geom_changed)
        h_ctr.addWidget(self.spn_geom_cx, 1)
        h_ctr.addWidget(self.spn_geom_cz, 1)
        f3.addRow("中心 X, Z", h_ctr)

        h_gp = QHBoxLayout()
        self.spn_sdd = QDoubleSpinBox()
        self.spn_sdd.setRange(1.0, 20000.0)
        self.spn_sdd.setDecimals(2)
        self.spn_sdd.setValue(C2.DEFAULT_SDD_MM)
        self.spn_sdd.setSuffix("mm")
        self.spn_sdd.setMinimumWidth(68)
        self.spn_sdd.valueChanged.connect(self._on_geom_changed)
        self.spn_px = QDoubleSpinBox()
        self.spn_px.setRange(1.0, 2000.0)
        self.spn_px.setDecimals(1)
        self.spn_px.setValue(C2.DEFAULT_PIXEL_UM)
        self.spn_px.setSuffix("μm")
        self.spn_px.setMinimumWidth(62)
        self.spn_px.valueChanged.connect(self._on_geom_changed)
        self.spn_wl = QDoubleSpinBox()
        self.spn_wl.setRange(0.1, 10.0)
        self.spn_wl.setDecimals(5)
        self.spn_wl.setValue(C2.DEFAULT_WAVELENGTH_A)
        self.spn_wl.setSuffix("Å")
        self.spn_wl.setMinimumWidth(72)
        self.spn_wl.valueChanged.connect(self._on_geom_changed)
        h_gp.addWidget(self.spn_sdd)
        h_gp.addWidget(self.spn_px)
        h_gp.addWidget(self.spn_wl)
        f3.addRow("SDD/px/λ", h_gp)
        l3.addLayout(f3)
        ctrl.addWidget(c3)

        # 卡片 4：论文标注与导出
        c4, l4 = _make_card()
        l4.addWidget(_section_title("4. 论文标注与高清导出"))
        f4 = QFormLayout()
        f4.setHorizontalSpacing(8)
        f4.setVerticalSpacing(5)

        self.cmb_axis = QComboBox()
        self.cmb_axis.addItem("纯图（无坐标轴）", "none")
        self.cmb_axis.addItem("像素坐标 (px)", "pixel")
        self.cmb_axis.addItem("q (nm⁻¹)", "q_nm")
        self.cmb_axis.addItem("q (Å⁻¹)", "q_A")
        self.cmb_axis.addItem("散射角 2θ (°)", "2theta")
        self.cmb_axis.currentIndexChanged.connect(self._on_2d_opt_changed)
        f4.addRow("坐标模式", self.cmb_axis)

        h_sb = QHBoxLayout()
        self.chk_scalebar = QCheckBox("比例尺 (nm⁻¹)")
        self.chk_scalebar.toggled.connect(self._on_2d_opt_changed)
        self.spn_sb = QDoubleSpinBox()
        self.spn_sb.setRange(0.1, 100.0)
        self.spn_sb.setValue(5.0)
        self.spn_sb.setMaximumWidth(75)
        self.spn_sb.valueChanged.connect(self._on_2d_opt_changed)
        h_sb.addWidget(self.chk_scalebar)
        h_sb.addWidget(self.spn_sb)
        f4.addRow("ScaleBar", h_sb)

        h_cb = QHBoxLayout()
        self.chk_cbar = QCheckBox("显示色标")
        self.chk_cbar.setChecked(True)
        self.chk_cbar.toggled.connect(self._on_2d_opt_changed)
        self.cmb_cbar_pos = QComboBox()
        self.cmb_cbar_pos.addItem("右侧", "right")
        self.cmb_cbar_pos.addItem("底部", "bottom")
        self.cmb_cbar_pos.currentIndexChanged.connect(self._on_2d_opt_changed)
        h_cb.addWidget(self.chk_cbar)
        h_cb.addWidget(self.cmb_cbar_pos)
        f4.addRow("Colorbar", h_cb)

        self.ed_cbar_lbl = QLineEdit("Intensity (a.u.)")
        self.ed_cbar_lbl.editingFinished.connect(self._on_2d_opt_changed)
        f4.addRow("色标标题", self.ed_cbar_lbl)

        h_ti = QHBoxLayout()
        self.chk_title = QCheckBox("显示标题")
        self.chk_title.setChecked(False)
        self.chk_title.toggled.connect(self._on_2d_opt_changed)
        self.ed_title = QLineEdit()
        self.ed_title.setPlaceholderText("留空则用文件名")
        self.ed_title.editingFinished.connect(self._on_2d_opt_changed)
        h_ti.addWidget(self.chk_title)
        h_ti.addWidget(self.ed_title, 1)
        f4.addRow("图标题", h_ti)

        h_md1 = QHBoxLayout()
        self.chk_md = QCheckBox("显示")
        self.chk_md.toggled.connect(self._on_2d_opt_changed)
        self.cmb_md_style = QComboBox()
        self.cmb_md_style.addItem("MD/TD 直角轴", "md_td")
        self.cmb_md_style.addItem("单向双箭头", "single")
        self.cmb_md_style.currentIndexChanged.connect(self._on_2d_opt_changed)
        self.btn_md_col = QPushButton("色")
        self.btn_md_col.setMaximumWidth(34)
        self.btn_md_col.clicked.connect(self._pick_md_color)
        self.btn_md_reset = QPushButton("左下")
        self.btn_md_reset.setMaximumWidth(44)
        self.btn_md_reset.clicked.connect(self._reset_md_pos)
        h_md1.addWidget(self.chk_md)
        h_md1.addWidget(self.cmb_md_style, 1)
        h_md1.addWidget(self.btn_md_col)
        h_md1.addWidget(self.btn_md_reset)
        f4.addRow("拉伸方向", h_md1)

        h_md2 = QHBoxLayout()
        self.ed_md_lbl = QLineEdit("MD")
        self.ed_md_lbl.setMaximumWidth(56)
        self.ed_md_lbl.editingFinished.connect(self._on_2d_opt_changed)
        self.ed_td_lbl = QLineEdit("TD")
        self.ed_td_lbl.setMaximumWidth(56)
        self.ed_td_lbl.editingFinished.connect(self._on_2d_opt_changed)
        self.spn_md_ang = QDoubleSpinBox()
        self.spn_md_ang.setRange(0.0, 360.0)
        self.spn_md_ang.setValue(90.0)
        self.spn_md_ang.setSuffix("°")
        self.spn_md_ang.setMaximumWidth(74)
        self.spn_md_ang.valueChanged.connect(self._on_2d_opt_changed)
        h_md2.addWidget(QLabel("轴1:"))
        h_md2.addWidget(self.ed_md_lbl)
        h_md2.addWidget(QLabel("轴2:"))
        h_md2.addWidget(self.ed_td_lbl)
        h_md2.addWidget(self.spn_md_ang)
        h_md2.addStretch(1)
        f4.addRow("轴标/角", h_md2)

        h_ov = QHBoxLayout()
        self.chk_center = QCheckBox("光束中心十字")
        self.chk_center.toggled.connect(self._on_2d_opt_changed)
        self.ed_ref_tth = QLineEdit()
        self.ed_ref_tth.setPlaceholderText("参考2θ圆 如 20.5")
        self.ed_ref_tth.editingFinished.connect(self._on_2d_opt_changed)
        h_ov.addWidget(self.chk_center)
        h_ov.addWidget(self.ed_ref_tth, 1)
        f4.addRow("辅助叠加", h_ov)

        h_ex = QHBoxLayout()
        self.cmb_dpi = QComboBox()
        self.cmb_dpi.addItem("300 DPI", 300)
        self.cmb_dpi.addItem("600 DPI", 600)
        self.cmb_dpi.currentIndexChanged.connect(self._on_2d_opt_changed)
        b_exp2d = QPushButton("导出高清 2D 图…")
        b_exp2d.setProperty("accent", "primary")
        b_exp2d.clicked.connect(self.export_2d_dialog)
        h_ex.addWidget(self.cmb_dpi)
        h_ex.addWidget(b_exp2d, 1)
        f4.addRow("导出", h_ex)

        l4.addLayout(f4)
        ctrl.addWidget(c4)

        # 卡片 5：多晶面标注与箭头（支持鼠标拖拽）
        c5, l5 = _make_card()
        l5.addWidget(_section_title("5. 多晶面标注与箭头（可鼠标拖拽）"))
        self.lst_ann = QListWidget()
        self.lst_ann.setMaximumHeight(82)
        self.lst_ann.currentRowChanged.connect(self._on_ann_selected)
        l5.addWidget(self.lst_ann)

        ha1 = QHBoxLayout()
        self.ed_ann_text = QLineEdit()
        self.ed_ann_text.setPlaceholderText("如 110/200_β 或 001_α")
        self.ed_ann_text.returnPressed.connect(self._add_annotation)
        self.chk_ann_arrow = QCheckBox("箭头")
        self.chk_ann_arrow.setChecked(True)
        btn_ann_add = QPushButton("+ 添加")
        btn_ann_add.setProperty("accent", "primary")
        btn_ann_add.clicked.connect(self._add_annotation)
        btn_ann_del = QPushButton("删除")
        btn_ann_del.clicked.connect(self._delete_annotation)
        ha1.addWidget(self.ed_ann_text, 1)
        ha1.addWidget(self.chk_ann_arrow)
        ha1.addWidget(btn_ann_add)
        ha1.addWidget(btn_ann_del)
        l5.addLayout(ha1)

        ha2 = QHBoxLayout()
        ha2.addWidget(QLabel("当前字号:"))
        self.spn_ann_size = QDoubleSpinBox()
        self.spn_ann_size.setRange(6.0, 28.0)
        self.spn_ann_size.setSingleStep(0.5)
        self.spn_ann_size.setValue(11.5)
        self.spn_ann_size.setMaximumWidth(64)
        self.spn_ann_size.valueChanged.connect(self._on_ann_style_changed)
        self.chk_ann_box = QCheckBox("底框")
        self.chk_ann_box.toggled.connect(self._on_ann_style_changed)
        self.btn_ann_col = QPushButton("颜色")
        self.btn_ann_col.clicked.connect(self._pick_ann_color)
        ha2.addWidget(self.spn_ann_size)
        ha2.addWidget(self.chk_ann_box)
        ha2.addWidget(self.btn_ann_col)
        ha2.addStretch(1)
        l5.addLayout(ha2)

        lbl_tip = QLabel("提示：在右侧 2D 图上用鼠标左键拖拽文字、箭头尖端或 MD/TD 坐标轴即可移动位置。")
        lbl_tip.setWordWrap(True)
        lbl_tip.setStyleSheet("color:#64748b;font-size:11px;")
        l5.addWidget(lbl_tip)
        ctrl.addWidget(c5)
        ctrl.addStretch(1)
        scroll.setWidget(ctrl_host)
        outer.addWidget(scroll)

        # ---- 右侧画布 + 底部提取方位角条
        right_col = QVBoxLayout()
        right_col.setSpacing(6)

        plot_card, pl = _make_card((8, 6, 8, 6), 4)
        self.fig_2d = Figure(figsize=(7.5, 6.2), dpi=100)
        self.canvas_2d = Canvas(self.fig_2d)
        self.canvas_2d.mpl_connect("button_press_event", self._on_canvas_press)
        self.canvas_2d.mpl_connect("motion_notify_event", self._on_canvas_motion)
        self.canvas_2d.mpl_connect("button_release_event", self._on_canvas_release)
        self.toolbar_2d = Toolbar(self.canvas_2d, self)
        pl.addWidget(self.toolbar_2d)
        pl.addWidget(self.canvas_2d, 1)
        right_col.addWidget(plot_card, 1)

        ext_card, el = _make_card((10, 6, 10, 6), 4)
        er = QHBoxLayout()
        er.addWidget(QLabel("<b>备用：直接从当前 2D 图提取衍射环方位角</b>"))
        er.addWidget(QLabel("2θ:"))
        self.spn_ext_lo = QDoubleSpinBox()
        self.spn_ext_lo.setRange(0.5, 80.0)
        self.spn_ext_lo.setValue(18.5)
        self.spn_ext_lo.setSuffix("°")
        self.spn_ext_hi = QDoubleSpinBox()
        self.spn_ext_hi.setRange(0.5, 80.0)
        self.spn_ext_hi.setValue(22.5)
        self.spn_ext_hi.setSuffix("°")
        self.spn_ext_step = QDoubleSpinBox()
        self.spn_ext_step.setRange(0.25, 10.0)
        self.spn_ext_step.setValue(1.0)
        self.spn_ext_step.setPrefix("步长 ")
        self.spn_ext_step.setSuffix("°")
        b_ext = QPushButton("提取并送入取向度计算 →")
        b_ext.setProperty("accent", "primary")
        b_ext.clicked.connect(self.extract_azimuthal_to_orientation)
        er.addWidget(self.spn_ext_lo)
        er.addWidget(QLabel("–"))
        er.addWidget(self.spn_ext_hi)
        er.addWidget(self.spn_ext_step)
        er.addStretch(1)
        er.addWidget(b_ext)
        el.addLayout(er)
        right_col.addWidget(ext_card)

        outer.addLayout(right_col, 1)
        self._update_crop_visibility()
        self.subtabs.addTab(page, "2D 伪彩图绘制")
        self.render_2d()

    # ==================================================================
    # 子页 2：晶面取向度计算 (Polanyi / Herman)
    # ==================================================================
    def _build_orientation_subtab(self):
        page = QWidget()
        outer = QHBoxLayout(page)
        outer.setContentsMargins(4, 4, 4, 4)
        outer.setSpacing(8)

        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QFrame.Shape.NoFrame)
        scroll.setFixedWidth(415)
        ctrl_host = QWidget()
        ctrl = QVBoxLayout(ctrl_host)
        ctrl.setContentsMargins(0, 0, 4, 0)
        ctrl.setSpacing(8)

        # 卡片 1：方位角数据列表
        c1, l1 = _make_card()
        l1.addWidget(_section_title("1. 方位角扫描数据列表"))
        self.lst_ori = QListWidget()
        self.lst_ori.setMaximumHeight(110)
        self.lst_ori.currentRowChanged.connect(self._on_ori_sample_changed)
        l1.addWidget(self.lst_ori)
        r1 = QHBoxLayout()
        b_imp = QPushButton("导入曲线…")
        b_imp.setProperty("accent", "primary")
        b_imp.clicked.connect(self.import_ori_dialog)
        b_paste = QPushButton("粘贴两列…")
        b_paste.clicked.connect(self.paste_ori_dialog)
        b_del = QPushButton("删除")
        b_del.clicked.connect(self.delete_ori_sample)
        r1.addWidget(b_imp)
        r1.addWidget(b_paste)
        r1.addWidget(b_del)
        l1.addLayout(r1)
        ctrl.addWidget(c1)

        # 卡片 2：Polanyi / Herman 参数
        c2, l2 = _make_card()
        l2.addWidget(_section_title("2. Polanyi / Herman 计算参数"))
        f2 = QFormLayout()
        f2.setHorizontalSpacing(8)
        f2.setVerticalSpacing(6)

        h_tth = QHBoxLayout()
        self.spn_ori_2th = QDoubleSpinBox()
        self.spn_ori_2th.setRange(0.5, 170.0)
        self.spn_ori_2th.setDecimals(3)
        self.spn_ori_2th.setValue(20.500)
        self.spn_ori_2th.setSuffix("°")
        self.spn_ori_2th.valueChanged.connect(self._on_ori_2th_changed)
        self.spn_ori_th = QDoubleSpinBox()
        self.spn_ori_th.setRange(0.25, 85.0)
        self.spn_ori_th.setDecimals(3)
        self.spn_ori_th.setValue(10.250)
        self.spn_ori_th.setSuffix("°")
        self.spn_ori_th.valueChanged.connect(self._on_ori_th_changed)
        h_tth.addWidget(QLabel("2θ:"))
        h_tth.addWidget(self.spn_ori_2th, 1)
        h_tth.addWidget(QLabel("θ:"))
        h_tth.addWidget(self.spn_ori_th, 1)
        f2.addRow("布拉格角", h_tth)

        h_pk = QHBoxLayout()
        self.cmb_peak_mode = QComboBox()
        self.cmb_peak_mode.addItem("自动找主峰", "auto")
        self.cmb_peak_mode.addItem("手动 χ₀", "manual")
        self.cmb_peak_mode.currentIndexChanged.connect(self._on_ori_opt_changed)
        self.spn_chi0 = QDoubleSpinBox()
        self.spn_chi0.setRange(-360.0, 360.0)
        self.spn_chi0.setDecimals(2)
        self.spn_chi0.setValue(0.0)
        self.spn_chi0.setSuffix("°")
        self.spn_chi0.setEnabled(False)
        self.spn_chi0.valueChanged.connect(self._on_ori_opt_changed)
        h_pk.addWidget(self.cmb_peak_mode, 1)
        h_pk.addWidget(self.spn_chi0)
        f2.addRow("峰中心归零", h_pk)

        self.cmb_half = QComboBox()
        self.cmb_half.addItem("右侧 [0°, +90°]", "right")
        self.cmb_half.addItem("左侧 [-90°, 0°]", "left")
        self.cmb_half.addItem("左右对称平均 [0°, 90°]", "avg")
        self.cmb_half.currentIndexChanged.connect(self._on_ori_opt_changed)
        f2.addRow("积分半区", self.cmb_half)

        self.cmb_base = QComboBox()
        self.cmb_base.addItem("区间最小值归零（对标模板）", "min")
        self.cmb_base.addItem("尾部角度区间均值", "tail")
        self.cmb_base.addItem("手动输入基线", "manual")
        self.cmb_base.addItem("不扣除基线", "none")
        self.cmb_base.currentIndexChanged.connect(self._on_ori_base_mode_changed)
        f2.addRow("非晶基线", self.cmb_base)

        self.w_tail = QWidget()
        ht = QHBoxLayout(self.w_tail)
        ht.setContentsMargins(0, 0, 0, 0)
        self.spn_tail_lo = QDoubleSpinBox()
        self.spn_tail_lo.setRange(0.0, 90.0)
        self.spn_tail_lo.setValue(70.0)
        self.spn_tail_lo.setSuffix("°")
        self.spn_tail_lo.valueChanged.connect(self._on_ori_opt_changed)
        self.spn_tail_hi = QDoubleSpinBox()
        self.spn_tail_hi.setRange(0.0, 90.0)
        self.spn_tail_hi.setValue(90.0)
        self.spn_tail_hi.setSuffix("°")
        self.spn_tail_hi.valueChanged.connect(self._on_ori_opt_changed)
        ht.addWidget(self.spn_tail_lo, 1)
        ht.addWidget(QLabel("–"))
        ht.addWidget(self.spn_tail_hi, 1)
        self.lbl_tail = QLabel("尾部区间")
        f2.addRow(self.lbl_tail, self.w_tail)

        self.spn_base_man = QDoubleSpinBox()
        self.spn_base_man.setRange(-1e9, 1e9)
        self.spn_base_man.setDecimals(4)
        self.spn_base_man.setValue(0.0)
        self.spn_base_man.valueChanged.connect(self._on_ori_opt_changed)
        self.lbl_base_man = QLabel("基线数值")
        f2.addRow(self.lbl_base_man, self.spn_base_man)

        self.cmb_int = QComboBox()
        self.cmb_int.addItem("梯形法（与 Origin 一致）", "trapz")
        self.cmb_int.addItem("Simpson 法", "simpson")
        self.cmb_int.currentIndexChanged.connect(self._on_ori_opt_changed)
        f2.addRow("积分方法", self.cmb_int)
        l2.addLayout(f2)
        ctrl.addWidget(c2)

        # 卡片 3：KPI 结果卡片
        c3, l3 = _make_card()
        l3.addWidget(_section_title("3. 取向度计算结果"))
        self.lbl_ori_kpi = QLabel("请导入方位角曲线，或从「2D 伪彩图绘制」页提取衍射环。")
        self.lbl_ori_kpi.setWordWrap(True)
        self.lbl_ori_kpi.setTextFormat(Qt.TextFormat.RichText)
        self.lbl_ori_kpi.setStyleSheet("font-size: 12px; line-height: 1.55;")
        l3.addWidget(self.lbl_ori_kpi)
        ctrl.addWidget(c3)

        # 卡片 4：导出
        c4, l4 = _make_card()
        l4.addWidget(_section_title("4. 报告导出"))
        b_exp_one = QPushButton("导出当前取向 Excel 明细…")
        b_exp_one.setProperty("accent", "primary")
        b_exp_one.clicked.connect(self.export_ori_single)
        b_exp_all = QPushButton("导出多样品取向汇总 Excel…")
        b_exp_all.clicked.connect(self.export_ori_batch)
        l4.addWidget(b_exp_one)
        l4.addWidget(b_exp_all)
        ctrl.addWidget(c4)
        ctrl.addStretch(1)
        scroll.setWidget(ctrl_host)
        outer.addWidget(scroll)

        # ---- 右侧：上绘图 + 下 11 列明细表
        splitter = QSplitter(Qt.Orientation.Vertical)
        plot_card, pl = _make_card((8, 6, 8, 6), 4)
        self.fig_ori = Figure(figsize=(8.0, 4.4), dpi=100)
        self.canvas_ori = Canvas(self.fig_ori)
        self.toolbar_ori = Toolbar(self.canvas_ori, self)
        pl.addWidget(self.toolbar_ori)
        pl.addWidget(self.canvas_ori, 1)
        splitter.addWidget(plot_card)

        tbl_card, tl = _make_card((8, 6, 8, 6), 4)
        tl.addWidget(_section_title("Polanyi 逐点计算明细（u ∈ [0°, 90°]，对标 Excel 模板）"))
        headers = [
            "u (°)",
            "u (rad)",
            "cos(u)",
            "cosθ",
            "cosν",
            "cos²ν",
            "sinν",
            "I_raw",
            "I_corr",
            "I·cos²ν·sinν",
            "I·sinν",
        ]
        self.tbl_ori = QTableWidget(0, len(headers))
        self.tbl_ori.setHorizontalHeaderLabels(headers)
        self.tbl_ori.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        self.tbl_ori.setAlternatingRowColors(True)
        self.tbl_ori.verticalHeader().setVisible(False)
        self.tbl_ori.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.Stretch)
        tl.addWidget(self.tbl_ori, 1)
        splitter.addWidget(tbl_card)
        splitter.setSizes([460, 260])

        outer.addWidget(splitter, 1)
        self._update_ori_base_visibility()
        self.subtabs.addTab(page, "晶面取向度计算 (Polanyi / Herman)")

    # ==================================================================
    # 2D 伪彩图交互逻辑
    # ==================================================================
    def current_2d(self) -> tuple[int, C2.Image2DRecord] | None:
        r = self.lst_2d.currentRow()
        if 0 <= r < len(self.recs_2d):
            return r, self.recs_2d[r]
        return None

    def import_2d_dialog(self):
        paths, _ = QFileDialog.getOpenFileNames(
            self,
            "导入 2D-WAXS 数据",
            "",
            "2D 图像 (*.ctxti *.edf *.txt *.asc);;所有文件 (*.*)",
        )
        if paths:
            self.import_2d_files(paths)

    def import_2d_files(self, paths: list[str]):
        last_geom = None
        if self.recs_2d:
            r0 = self.recs_2d[-1]
            last_geom = (r0.center_x, r0.center_z, r0.pixel_um, r0.sdd_mm, r0.wavelength_A)
        added = 0
        errs = []
        for p in paths:
            try:
                rec = C2.load_2d_file(p, default_geom=last_geom)
                self.recs_2d.append(rec)
                last_geom = (rec.center_x, rec.center_z, rec.pixel_um, rec.sdd_mm, rec.wavelength_A)
                added += 1
            except Exception as ex:
                errs.append(f"{Path(p).name}: {ex}")
        if added:
            self._rebuild_2d_list(len(self.recs_2d) - 1)
        if errs:
            QMessageBox.warning(self, "部分 2D 文件导入失败", "\n".join(errs))

    def _rebuild_2d_list(self, select_row: int = 0):
        self.lst_2d.blockSignals(True)
        self.lst_2d.clear()
        for r in self.recs_2d:
            h, w = r.shape
            src = r.meta.get("source", "")
            self.lst_2d.addItem(f"{r.name}  [{h}×{w}, {src}]")
        if self.recs_2d:
            self.lst_2d.setCurrentRow(max(0, min(len(self.recs_2d) - 1, select_row)))
        self.lst_2d.blockSignals(False)
        self._sync_geom_from_sample()
        self.render_2d()

    def delete_2d_sample(self):
        r = self.lst_2d.currentRow()
        if 0 <= r < len(self.recs_2d):
            del self.recs_2d[r]
            self._rebuild_2d_list(max(0, r - 1))

    def _on_2d_sample_changed(self, _row: int):
        self._sync_geom_from_sample()
        self.render_2d()

    def _sync_geom_from_sample(self):
        cur = self.current_2d()
        if cur is None:
            return
        _, rec = cur
        h, w = rec.shape
        self._syncing_2d = True
        self.spn_geom_cx.setValue(rec.center_x)
        self.spn_geom_cz.setValue(rec.center_z)
        self.spn_sdd.setValue(rec.sdd_mm)
        self.spn_px.setValue(rec.pixel_um)
        self.spn_wl.setValue(rec.wavelength_A)
        self.spn_cx2.setMaximum(max(100, w))
        self.spn_cy2.setMaximum(max(100, h))
        if self.opts_2d.crop_mode == "full":
            self.spn_cx1.setValue(0)
            self.spn_cx2.setValue(w)
            self.spn_cy1.setValue(0)
            self.spn_cy2.setValue(h)
        self._syncing_2d = False

    def _on_geom_changed(self):
        if self._syncing_2d:
            return
        cur = self.current_2d()
        if cur is None:
            return
        _, rec = cur
        rec.center_x = self.spn_geom_cx.value()
        rec.center_z = self.spn_geom_cz.value()
        rec.sdd_mm = self.spn_sdd.value()
        rec.pixel_um = self.spn_px.value()
        rec.wavelength_A = self.spn_wl.value()
        self.render_2d()

    def _update_crop_visibility(self):
        m = self.cmb_crop.currentData()
        self.row_crop_half_lbl.setVisible(m == "square_center")
        self.spn_crop_half.setVisible(m == "square_center")
        self.row_crop_custom_lbl.setVisible(m == "custom")
        self.w_crop_custom.setVisible(m == "custom")

    def _on_crop_mode_changed(self):
        self._update_crop_visibility()
        self._on_2d_opt_changed()

    def _on_lock_clim_toggled(self, checked: bool):
        if checked:
            self.opts_2d.vmin, self.opts_2d.vmax = self._last_clim
            self._syncing_2d = True
            self.spn_vmin.setValue(self.opts_2d.vmin)
            self.spn_vmax.setValue(self.opts_2d.vmax)
            self.chk_auto_clim.setChecked(False)
            self._syncing_2d = False
        self._on_2d_opt_changed()

    def _on_2d_manual_clim(self):
        if self._syncing_2d:
            return
        self._syncing_2d = True
        self.chk_auto_clim.setChecked(False)
        self._syncing_2d = False
        self._on_2d_opt_changed()

    def _pick_md_color(self):
        col = QColorDialog.getColor(QColor(self.opts_2d.md_color), self, "选择 MD/TD 箭头颜色")
        if col.isValid():
            self.opts_2d.md_color = col.name()
            self.render_2d()

    def _reset_md_pos(self):
        self.opts_2d.md_x = 0.06
        self.opts_2d.md_y = 0.06
        self.render_2d()

    def _rebuild_ann_list(self, select_row: int = -1):
        self.lst_ann.blockSignals(True)
        self.lst_ann.clear()
        for a in self.opts_2d.annotations:
            tag = " [箭头]" if a.has_arrow else ""
            self.lst_ann.addItem(f"{a.text}{tag}")
        if self.opts_2d.annotations:
            row = select_row if 0 <= select_row < len(self.opts_2d.annotations) else len(self.opts_2d.annotations) - 1
            self.lst_ann.setCurrentRow(row)
        self.lst_ann.blockSignals(False)
        self._on_ann_selected(self.lst_ann.currentRow())

    def _add_annotation(self):
        text = self.ed_ann_text.text().strip()
        if not text:
            text = "110/200_β"
        n = len(self.opts_2d.annotations)
        # 错开初始位置，避免多标注叠加在一起
        tx = 0.20 + (n % 3) * 0.28
        ty = 0.84 - (n // 3) * 0.16
        tx = max(0.10, min(0.90, tx))
        ty = max(0.12, min(0.90, ty))
        ax_x = tx + (-0.08 if tx > 0.55 else 0.08)
        ax_y = max(0.08, ty - 0.10)
        ann = C2.Annotation2D(
            text=text,
            tx=tx,
            ty=ty,
            has_arrow=self.chk_ann_arrow.isChecked(),
            ax_x=ax_x,
            ax_y=ax_y,
            color="#ffffff",
            fontsize=self.spn_ann_size.value(),
            show_box=self.chk_ann_box.isChecked(),
        )
        self.opts_2d.annotations.append(ann)
        self.ed_ann_text.clear()
        self._rebuild_ann_list(len(self.opts_2d.annotations) - 1)
        self.render_2d()

    def _delete_annotation(self):
        r = self.lst_ann.currentRow()
        if 0 <= r < len(self.opts_2d.annotations):
            del self.opts_2d.annotations[r]
            self._rebuild_ann_list(max(0, r - 1))
            self.render_2d()

    def _on_ann_selected(self, row: int):
        if 0 <= row < len(self.opts_2d.annotations):
            a = self.opts_2d.annotations[row]
            self._syncing_2d = True
            self.spn_ann_size.setValue(a.fontsize)
            self.chk_ann_box.setChecked(a.show_box)
            self._syncing_2d = False
            self.render_2d()

    def _on_ann_style_changed(self):
        if self._syncing_2d:
            return
        r = self.lst_ann.currentRow()
        if 0 <= r < len(self.opts_2d.annotations):
            a = self.opts_2d.annotations[r]
            a.fontsize = self.spn_ann_size.value()
            a.show_box = self.chk_ann_box.isChecked()
            self.render_2d()

    def _pick_ann_color(self):
        r = self.lst_ann.currentRow()
        if not (0 <= r < len(self.opts_2d.annotations)):
            return
        a = self.opts_2d.annotations[r]
        col = QColorDialog.getColor(QColor(a.color), self, "选择标注文字/箭头颜色")
        if col.isValid():
            a.color = col.name()
            self.render_2d()

    # ---- 画布鼠标拖拽事件（移动标注文字、箭头尖端与 MD/TD 坐标轴）
    def _event_to_axes_frac(self, event) -> tuple[float, float] | None:
        ax = self._last_2d_ax
        if ax is None or event.x is None or event.y is None:
            return None
        fx, fy = ax.transAxes.inverted().transform((event.x, event.y))
        return float(fx), float(fy)

    def _on_canvas_press(self, event):
        if event.button != 1 or event.inaxes is None or self.toolbar_2d.mode != "":
            return
        pos = self._event_to_axes_frac(event)
        if pos is None:
            return
        fx, fy = pos
        opt = self.opts_2d

        # 1. 优先命中标注箭头尖端
        best_tip = None
        best_d = 0.045
        for i, a in enumerate(opt.annotations):
            if a.has_arrow:
                d = math.hypot(fx - a.ax_x, fy - a.ax_y)
                if d < best_d:
                    best_d = d
                    best_tip = i
        if best_tip is not None:
            self._drag_target = ("ann_tip", best_tip)
            self._drag_offset = (0.0, 0.0)
            self.lst_ann.blockSignals(True)
            self.lst_ann.setCurrentRow(best_tip)
            self.lst_ann.blockSignals(False)
            return

        # 2. 命中标注文字中心
        best_txt = None
        best_d = 0.068
        for i, a in enumerate(opt.annotations):
            d = math.hypot(fx - a.tx, fy - a.ty)
            if d < best_d:
                best_d = d
                best_txt = i
        if best_txt is not None:
            a = opt.annotations[best_txt]
            self._drag_target = ("ann_text", best_txt)
            self._drag_offset = (a.tx - fx, a.ty - fy)
            self.lst_ann.blockSignals(True)
            self.lst_ann.setCurrentRow(best_txt)
            self.lst_ann.blockSignals(False)
            return

        # 3. 命中 MD/TD 坐标轴区域
        if opt.show_md_arrow:
            cx_m = opt.md_x + 0.04
            cy_m = opt.md_y + 0.04
            if math.hypot(fx - cx_m, fy - cy_m) < 0.095:
                self._drag_target = ("md_origin", 0)
                self._drag_offset = (opt.md_x - fx, opt.md_y - fy)

    def _on_canvas_motion(self, event):
        if self._drag_target is None or event.inaxes is None:
            return
        pos = self._event_to_axes_frac(event)
        if pos is None:
            return
        fx, fy = pos
        kind, idx = self._drag_target
        ox, oy = self._drag_offset
        nx = max(0.02, min(0.98, fx + ox))
        ny = max(0.02, min(0.98, fy + oy))
        if kind == "ann_tip" and 0 <= idx < len(self.opts_2d.annotations):
            self.opts_2d.annotations[idx].ax_x = nx
            self.opts_2d.annotations[idx].ax_y = ny
        elif kind == "ann_text" and 0 <= idx < len(self.opts_2d.annotations):
            self.opts_2d.annotations[idx].tx = nx
            self.opts_2d.annotations[idx].ty = ny
        elif kind == "md_origin":
            self.opts_2d.md_x = max(0.02, min(0.90, nx))
            self.opts_2d.md_y = max(0.02, min(0.90, ny))
        self.render_2d()

    def _on_canvas_release(self, _event):
        self._drag_target = None

    def _pull_2d_options(self) -> C2.Plot2DOptions:
        o = self.opts_2d
        o.cmap = self.cmb_cmap.currentText()
        o.cmap_reverse = self.chk_cmap_rev.isChecked()
        o.scale_mode = self.cmb_scale.currentData()
        o.gamma = self.spn_gamma.value()
        o.auto_range = self.chk_auto_clim.isChecked()
        o.p_low = self.spn_plo.value()
        o.p_high = self.spn_phi.value()
        o.vmin = self.spn_vmin.value()
        o.vmax = self.spn_vmax.value()
        o.lock_clim = self.chk_lock_clim.isChecked()
        o.median_filter = self.chk_median.isChecked()
        o.mask_bs_visual = self.chk_bs.isChecked()
        o.bs_radius_px = self.spn_bs_r.value()
        o.rotate_deg = int(self.cmb_rot.currentData())
        o.flip_h = self.chk_fliph.isChecked()
        o.flip_v = self.chk_flipv.isChecked()
        o.crop_mode = self.cmb_crop.currentData()
        o.crop_half_px = self.spn_crop_half.value()
        o.crop_x1 = self.spn_cx1.value()
        o.crop_x2 = self.spn_cx2.value()
        o.crop_y1 = self.spn_cy1.value()
        o.crop_y2 = self.spn_cy2.value()
        o.axis_mode = self.cmb_axis.currentData()
        o.show_title = self.chk_title.isChecked()
        o.title_text = self.ed_title.text().strip()
        o.show_colorbar = self.chk_cbar.isChecked()
        o.cbar_pos = self.cmb_cbar_pos.currentData()
        o.cbar_label = self.ed_cbar_lbl.text()
        o.show_scalebar = self.chk_scalebar.isChecked()
        o.scalebar_val = self.spn_sb.value()
        o.show_md_arrow = self.chk_md.isChecked()
        o.md_style = self.cmb_md_style.currentData()
        o.md_angle_deg = self.spn_md_ang.value()
        o.md_label = self.ed_md_lbl.text().strip() or "MD"
        o.td_label = self.ed_td_lbl.text().strip() or "TD"
        o.show_center = self.chk_center.isChecked()
        o.ref_2theta_str = self.ed_ref_tth.text().strip()
        o.dpi = int(self.cmb_dpi.currentData())
        return o

    def _on_2d_opt_changed(self):
        if self._syncing_2d:
            return
        self.render_2d()

    def draw_2d_into_figure(self, fig: Figure, rec: C2.Image2DRecord, opt: C2.Plot2DOptions, interactive: bool = False):
        fig.clear()
        ax = fig.add_subplot(111)
        if interactive:
            self._last_2d_ax = ax
        img, cx_loc, cz_loc, extent = C2.transform_and_crop_2d(rec, opt)
        disp, vmin, vmax = C2.compute_display_image(img, opt)
        self._last_clim = (vmin, vmax)

        import matplotlib as mpl

        cmap_obj = mpl.colormaps[opt.cmap].copy()
        if opt.cmap_reverse:
            cmap_obj = cmap_obj.reversed()
        cmap_obj.set_bad(color="#1e293b")

        im = ax.imshow(
            disp,
            cmap=cmap_obj,
            origin="upper",
            extent=extent,
            aspect="equal",
            interpolation="nearest",
        )

        # 坐标轴模式
        if opt.axis_mode == "none":
            ax.set_xticks([])
            ax.set_yticks([])
            for sp in ax.spines.values():
                sp.set_visible(False)
        else:
            xl, yl = C2.axis_label_for_mode(opt.axis_mode)
            ax.set_xlabel(xl, fontsize=10.5)
            ax.set_ylabel(yl, fontsize=10.5)

        # 锁定坐标轴范围，避免参考虚线圆等 patch 撑出底部白边
        ch, cw = img.shape
        x0_ext, x1_ext, y_bot, y_top = extent
        ax.set_xlim(x0_ext, x1_ext)
        ax.set_ylim(y_bot, y_top)
        ax.set_anchor("C")

        # 光束中心坐标（在 extent 坐标系下）
        cx_ext = x0_ext + (cx_loc / max(cw, 1)) * (x1_ext - x0_ext)
        cz_ext = y_top + (cz_loc / max(ch, 1)) * (y_bot - y_top)

        if opt.show_center:
            ax.plot(cx_ext, cz_ext, "+", color="#ffffff", markersize=14, markeredgewidth=1.6, zorder=6)

        # 参考 2θ 同心虚线圆（使用精确圆半径并裁剪至图框内）
        if opt.ref_2theta_str:
            p_mm = rec.pixel_um * 1e-3
            sdd = max(rec.sdd_mm, 1e-6)
            sx = abs(x1_ext - x0_ext) / max(cw, 1)
            for tok in opt.ref_2theta_str.replace("，", ",").split(","):
                tok = tok.strip()
                if not tok:
                    continue
                try:
                    tth_d = float(tok)
                    r_px = sdd * math.tan(math.radians(tth_d)) / max(p_mm, 1e-9)
                    r_ext = r_px * sx
                    circ = Circle(
                        (cx_ext, cz_ext),
                        r_ext,
                        fill=False,
                        edgecolor="#ffffff",
                        linestyle="--",
                        linewidth=1.0,
                        alpha=0.85,
                        zorder=5,
                        clip_on=True,
                    )
                    ax.add_patch(circ)
                    ax.text(
                        cx_ext,
                        cz_ext + (r_ext if y_top > y_bot else -r_ext),
                        f"{tth_d:g}°",
                        color="#ffffff",
                        fontsize=8.5,
                        ha="center",
                        va="bottom",
                        clip_on=True,
                    )
                except ValueError:
                    pass

        # Scale Bar（以 q_nm 为基准换算到像素）
        if opt.show_scalebar and opt.scalebar_val > 0:
            q_val_nm = opt.scalebar_val
            q_A = q_val_nm / 10.0
            s_arg = min(0.999, q_A * rec.wavelength_A / (4.0 * math.pi))
            tth_sb = 2.0 * math.asin(s_arg)
            r_px = rec.sdd_mm * math.tan(tth_sb) / max(rec.pixel_um * 1e-3, 1e-9)
            bar_w = r_px * abs(x1_ext - x0_ext) / max(cw, 1)
            xb = x0_ext + 0.06 * (x1_ext - x0_ext)
            yb = y_bot + 0.07 * (y_top - y_bot)
            ax.plot([xb, xb + bar_w], [yb, yb], color="#ffffff", linewidth=3.2, solid_capstyle="butt", zorder=7)
            ax.text(
                xb + 0.5 * bar_w,
                yb + 0.025 * (y_top - y_bot),
                rf"{q_val_nm:g} nm$^{{-1}}$",
                color="#ffffff",
                fontsize=9.5,
                fontweight="bold",
                ha="center",
                va="bottom" if y_top > y_bot else "top",
                zorder=7,
            )

        # 拉伸方向箭头（L 形 MD/TD 直角轴 或 单向双箭头）
        if opt.show_md_arrow:
            ang = math.radians(opt.md_angle_deg)
            ox, oy = opt.md_x, opt.md_y
            L = opt.md_len
            if opt.md_style == "md_td":
                dx_m, dy_m = math.cos(ang) * L, math.sin(ang) * L
                ang_td = ang - math.pi / 2.0
                dx_t, dy_t = math.cos(ang_td) * L, math.sin(ang_td) * L
                stroke = [pe.withStroke(linewidth=2.2, foreground="#0f172a", alpha=0.7)]
                ax.annotate(
                    "",
                    xy=(ox + dx_m, oy + dy_m),
                    xytext=(ox, oy),
                    xycoords="axes fraction",
                    arrowprops=dict(arrowstyle="->", color=opt.md_color, lw=2.4, shrinkA=0, shrinkB=0),
                    zorder=8,
                )
                ax.text(
                    ox + dx_m * 1.32,
                    oy + dy_m * 1.32,
                    opt.md_label,
                    transform=ax.transAxes,
                    color=opt.md_color,
                    fontsize=11.0,
                    fontweight="bold",
                    ha="center",
                    va="center",
                    path_effects=stroke,
                    zorder=8,
                )
                ax.annotate(
                    "",
                    xy=(ox + dx_t, oy + dy_t),
                    xytext=(ox, oy),
                    xycoords="axes fraction",
                    arrowprops=dict(arrowstyle="->", color=opt.md_color, lw=2.4, shrinkA=0, shrinkB=0),
                    zorder=8,
                )
                ax.text(
                    ox + dx_t * 1.38,
                    oy + dy_t * 1.38,
                    opt.td_label,
                    transform=ax.transAxes,
                    color=opt.md_color,
                    fontsize=11.0,
                    fontweight="bold",
                    ha="center",
                    va="center",
                    path_effects=stroke,
                    zorder=8,
                )
            else:
                dx_a = math.cos(ang) * (L * 0.72)
                dy_a = math.sin(ang) * (L * 0.72)
                px0, py0 = ox + 0.04, oy + 0.06
                ax.annotate(
                    "",
                    xy=(px0 + dx_a, py0 + dy_a),
                    xytext=(px0 - dx_a, py0 - dy_a),
                    xycoords="axes fraction",
                    arrowprops=dict(arrowstyle="<->", color=opt.md_color, lw=2.0),
                    zorder=8,
                )
                ax.text(
                    px0 + (0.045 if abs(math.cos(ang)) < 0.7 else 0.0),
                    py0 + (0.0 if abs(math.cos(ang)) < 0.7 else 0.05),
                    opt.md_label,
                    transform=ax.transAxes,
                    color=opt.md_color,
                    fontsize=10.5,
                    fontweight="bold",
                    ha="left",
                    va="center",
                    zorder=8,
                )

        # 多晶面标注与箭头（支持下标与交互拖拽提示点）
        sel_ann = self.lst_ann.currentRow() if interactive else -1
        for i, ann in enumerate(opt.annotations):
            lbl = C2.format_crystal_label(ann.text)
            bbox = (
                dict(boxstyle="round,pad=0.22", facecolor="#0f172a", alpha=0.45, edgecolor="none")
                if ann.show_box
                else None
            )
            txt_fx = None if ann.show_box else [pe.withStroke(linewidth=2.0, foreground="#0f172a", alpha=0.65)]
            if ann.has_arrow:
                ax.annotate(
                    lbl,
                    xy=(ann.ax_x, ann.ax_y),
                    xytext=(ann.tx, ann.ty),
                    xycoords="axes fraction",
                    textcoords="axes fraction",
                    color=ann.color,
                    fontsize=ann.fontsize,
                    fontweight="bold",
                    ha="center",
                    va="center",
                    bbox=bbox,
                    path_effects=txt_fx,
                    arrowprops=dict(arrowstyle="->", color=ann.color, lw=1.6, shrinkA=3, shrinkB=2),
                    zorder=9,
                )
                if interactive and i == sel_ann:
                    ax.plot(
                        ann.ax_x,
                        ann.ax_y,
                        "o",
                        transform=ax.transAxes,
                        mfc="none",
                        mec=ann.color,
                        mew=1.2,
                        markersize=7,
                        alpha=0.85,
                        zorder=10,
                    )
            else:
                ax.text(
                    ann.tx,
                    ann.ty,
                    lbl,
                    transform=ax.transAxes,
                    color=ann.color,
                    fontsize=ann.fontsize,
                    fontweight="bold",
                    ha="center",
                    va="center",
                    bbox=bbox,
                    path_effects=txt_fx,
                    zorder=9,
                )

        if opt.show_colorbar:
            orient = "vertical" if opt.cbar_pos == "right" else "horizontal"
            cbar = fig.colorbar(im, ax=ax, orientation=orient, fraction=0.042, pad=0.03)
            tpos, tlbl = C2.scale_ticks_for_display(vmin, vmax, opt)
            cbar.set_ticks(tpos)
            cbar.set_ticklabels(tlbl)
            if opt.cbar_label:
                cbar.set_label(opt.cbar_label, fontsize=10, labelpad=6)

        if opt.show_title:
            ax.set_title(opt.title_text.strip() or rec.name, fontsize=11, pad=6)
        fig.tight_layout(rect=(0.0, 0.0, 0.96, 1.0), pad=1.0)

    def render_2d(self):
        cur = self.current_2d()
        if cur is None:
            self.fig_2d.clear()
            ax = self.fig_2d.add_subplot(111)
            ax.text(
                0.5,
                0.5,
                "请拖入 .ctxti / .edf 文件\n或点击左侧「导入 2D 图…」",
                ha="center",
                va="center",
                color="#64748b",
                fontsize=12,
                transform=ax.transAxes,
            )
            ax.axis("off")
            self.canvas_2d.draw_idle()
            return

        _, rec = cur
        opt = self._pull_2d_options()
        self.draw_2d_into_figure(self.fig_2d, rec, opt, interactive=True)
        if opt.auto_range and not opt.lock_clim:
            self._syncing_2d = True
            self.spn_vmin.setValue(self._last_clim[0])
            self.spn_vmax.setValue(self._last_clim[1])
            self._syncing_2d = False
        self.canvas_2d.draw_idle()

    def export_2d_figure(self, path: Path | str, rec: C2.Image2DRecord | None = None, dpi: int | None = None):
        if rec is None:
            cur = self.current_2d()
            if cur is None:
                raise ValueError("当前没有可导出的 2D 样品")
            _, rec = cur
        opt = self._pull_2d_options()
        exp_fig = Figure(figsize=(7.2, 6.0), dpi=dpi or opt.dpi)
        self.draw_2d_into_figure(exp_fig, rec, opt, interactive=False)
        exp_fig.savefig(Path(path), dpi=dpi or opt.dpi, bbox_inches="tight", facecolor="#ffffff")

    def export_2d_dialog(self):
        cur = self.current_2d()
        if cur is None:
            return
        _, rec = cur
        self.export_dir.mkdir(exist_ok=True)
        path, _ = QFileDialog.getSaveFileName(
            self,
            "导出高清 2D-WAXS 伪彩图",
            str(self.export_dir / f"{rec.name}_2D.png"),
            "PNG (*.png);;TIFF (*.tiff *.tif);;PDF (*.pdf);;SVG (*.svg)",
        )
        if not path:
            return
        try:
            self.export_2d_figure(path, rec)
        except Exception as ex:
            QMessageBox.warning(self, "导出失败", str(ex))

    def batch_export_2d(self):
        if not self.recs_2d:
            return
        self.export_dir.mkdir(exist_ok=True)
        out_dir = QFileDialog.getExistingDirectory(self, "选择批量导出文件夹", str(self.export_dir))
        if not out_dir:
            return
        errs = []
        for rec in self.recs_2d:
            try:
                self.export_2d_figure(Path(out_dir) / f"{rec.name}_2D.png", rec)
            except Exception as ex:
                errs.append(f"{rec.name}: {ex}")
        if errs:
            QMessageBox.warning(self, "部分导出失败", "\n".join(errs))
        else:
            QMessageBox.information(self, "导出完成", f"已按当前色标配置批量导出 {len(self.recs_2d)} 张高清 2D 图至：\n{out_dir}")

    def extract_azimuthal_to_orientation(self):
        cur = self.current_2d()
        if cur is None:
            return
        _, rec = cur
        lo = self.spn_ext_lo.value()
        hi = self.spn_ext_hi.value()
        step = self.spn_ext_step.value()
        try:
            ori = C2.extract_azimuthal_from_2d(rec, lo, hi, step)
        except Exception as ex:
            QMessageBox.warning(self, "提取失败", str(ex))
            return
        self.recs_ori.append(ori)
        self._syncing_ori = True
        self.spn_ori_2th.setValue(0.5 * (lo + hi))
        self.spn_ori_th.setValue(0.25 * (lo + hi))
        self._syncing_ori = False
        self._rebuild_ori_list(len(self.recs_ori) - 1)
        self.subtabs.setCurrentIndex(1)

    # ==================================================================
    # 晶面取向度计算交互逻辑
    # ==================================================================
    def current_ori(self) -> tuple[int, C2.OrientationRecord] | None:
        r = self.lst_ori.currentRow()
        if 0 <= r < len(self.recs_ori):
            return r, self.recs_ori[r]
        return None

    def import_ori_dialog(self):
        paths, _ = QFileDialog.getOpenFileNames(
            self,
            "导入方位角扫描曲线",
            "",
            "方位角数据 (*.txt *.csv *.dat *.xlsx *.xlsm);;所有文件 (*.*)",
        )
        if paths:
            self.import_orientation_files(paths)

    def import_orientation_files(self, paths: list[str]):
        added = 0
        errs = []
        for p in paths:
            try:
                rec = C2.load_azimuthal_1d(p)
                self.recs_ori.append(rec)
                added += 1
            except Exception as ex:
                errs.append(f"{Path(p).name}: {ex}")
        if added:
            self._rebuild_ori_list(len(self.recs_ori) - 1)
        if errs:
            QMessageBox.warning(self, "部分文件导入失败", "\n".join(errs))

    def paste_ori_dialog(self):
        dlg = _PasteAzimuthDialog(self)
        if dlg.exec() != QDialog.DialogCode.Accepted:
            return
        try:
            rec = C2.parse_azimuthal_text(dlg.txt.toPlainText(), name=dlg.ed_name.text().strip() or "pasted")
        except Exception as ex:
            QMessageBox.warning(self, "粘贴数据格式错误", str(ex))
            return
        self.recs_ori.append(rec)
        self._rebuild_ori_list(len(self.recs_ori) - 1)

    def delete_ori_sample(self):
        r = self.lst_ori.currentRow()
        if 0 <= r < len(self.recs_ori):
            del self.recs_ori[r]
            self.res_ori.clear()
            self._rebuild_ori_list(max(0, r - 1))

    def _rebuild_ori_list(self, select_row: int = 0):
        self.lst_ori.blockSignals(True)
        self.lst_ori.clear()
        for r in self.recs_ori:
            self.lst_ori.addItem(f"{r.name}  ({r.chi_deg.size} 点)")
        if self.recs_ori:
            self.lst_ori.setCurrentRow(max(0, min(len(self.recs_ori) - 1, select_row)))
        self.lst_ori.blockSignals(False)
        self.recompute_orientation()

    def _on_ori_sample_changed(self, _row: int):
        self.recompute_orientation()

    def _on_ori_2th_changed(self, val: float):
        if self._syncing_ori:
            return
        self._syncing_ori = True
        self.spn_ori_th.setValue(val / 2.0)
        self._syncing_ori = False
        self.recompute_orientation()

    def _on_ori_th_changed(self, val: float):
        if self._syncing_ori:
            return
        self._syncing_ori = True
        self.spn_ori_2th.setValue(val * 2.0)
        self._syncing_ori = False
        self.recompute_orientation()

    def _update_ori_base_visibility(self):
        bm = self.cmb_base.currentData()
        self.lbl_tail.setVisible(bm == "tail")
        self.w_tail.setVisible(bm == "tail")
        self.lbl_base_man.setVisible(bm == "manual")
        self.spn_base_man.setVisible(bm == "manual")

    def _on_ori_base_mode_changed(self):
        self._update_ori_base_visibility()
        self.recompute_orientation()

    def _on_ori_opt_changed(self):
        if self._syncing_ori:
            return
        self.spn_chi0.setEnabled(self.cmb_peak_mode.currentData() == "manual")
        self.recompute_orientation()

    def _pull_ori_options(self) -> C2.OrientationOptions:
        return C2.OrientationOptions(
            two_theta_deg=self.spn_ori_2th.value(),
            peak_mode=self.cmb_peak_mode.currentData(),
            manual_peak_deg=self.spn_chi0.value(),
            half_mode=self.cmb_half.currentData(),
            baseline_mode=self.cmb_base.currentData(),
            tail_min_deg=self.spn_tail_lo.value(),
            tail_max_deg=self.spn_tail_hi.value(),
            manual_baseline=self.spn_base_man.value(),
            integrate_method=self.cmb_int.currentData(),
        )

    def recompute_orientation(self):
        cur = self.current_ori()
        self.fig_ori.clear()
        if cur is None:
            self.tbl_ori.setRowCount(0)
            self.lbl_ori_kpi.setText("请导入方位角曲线，或从「2D 伪彩图绘制」页提取衍射环。")
            ax = self.fig_ori.add_subplot(111)
            ax.text(0.5, 0.5, "暂无方位角曲线数据", ha="center", va="center", color="#64748b", transform=ax.transAxes)
            ax.axis("off")
            self.canvas_ori.draw_idle()
            return

        idx, rec = cur
        opt = self._pull_ori_options()
        try:
            res = C2.compute_herman_orientation(rec, opt)
            self.res_ori[idx] = res
        except Exception as ex:
            self.lbl_ori_kpi.setText(f"<span style='color:#b91c1c;'><b>计算异常：</b>{ex}</span>")
            self.tbl_ori.setRowCount(0)
            self.canvas_ori.draw_idle()
            return

        if math.isfinite(res.f_hkl) and res.f_hkl < 0:
            fc_line = f"链轴 f_c = -2 f_hkl = <b style='color:#1d4658;'>{_fmt(res.f_chain, 4)}</b><br>"
            note_s = (
                "<span style='color:#475569;font-size:11px;'>"
                "说明：f_hkl &lt; 0 表示晶面法线垂直于参考轴 χ₀（分子链平行于 χ₀ 方向），"
                "此时 f_c = -2 f_hkl 为链轴 Herman 取向因子（0 无规 → 1 完全取向）。"
                "</span>"
            )
        else:
            fc_line = "链轴 f_c = <span style='color:#64748b;'>—（仅当 χ₀ 设为 MD 且 f_hkl &lt; 0 时适用）</span><br>"
            note_s = (
                "<span style='color:#475569;font-size:11px;'>"
                f"说明：当前以 χ₀={res.chi_peak_deg:.1f}° 为参考轴，f_hkl 为晶面法线相对该方向的 "
                "Herman 取向因子（0 无规 → 1 完全取向；峰在赤道即表明分子链平行 MD）。"
                "若需沿 MD 的链轴 f_c，请将峰中心改为手动 MD 方向（如 90°）。"
                "</span>"
            )

        self.lbl_ori_kpi.setText(
            f"<b>{res.name}</b><br>"
            f"归零峰中心 χ₀ = <b>{res.chi_peak_deg:.2f}°</b>　｜　基线 = <b>{res.baseline_val:.3f}</b><br>"
            f"积分分子 = <b>{res.int_num:.4f}</b>　｜　积分分母 = <b>{res.int_den:.4f}</b><br>"
            f"&lt;cos²ν&gt; = <b>{_fmt(res.cos2_avg, 5)}</b><br>"
            f"Herman <b style='color:#1d4658;font-size:14px;'>f_hkl = {_fmt(res.f_hkl, 4)}</b><br>"
            f"{fc_line}"
            f"FWHM = <b>{_fmt(res.fwhm_deg, 2)}°</b>　｜　Π = <b>{_fmt(res.pi_pct, 2)}%</b><br>"
            f"{note_s}"
        )

        # 绘制双联图
        ax1 = self.fig_ori.add_subplot(1, 2, 1)
        ax1.plot(res.chi_raw, res.i_raw, color="#2563eb", lw=1.4, label="原始 I(χ)")
        ax1.axvline(res.chi_peak_deg, color="#d6531e", ls="--", lw=1.1, label=rf"$\chi_0$ = {res.chi_peak_deg:.1f}°")
        ax1.axhline(res.baseline_val, color="#2a9d5b", ls=":", lw=1.1, label=f"基线 = {res.baseline_val:.2f}")
        ax1.set_title("原始方位角曲线 I(χ)", fontsize=10.5)
        ax1.set_xlabel("Azimuth χ (°)")
        ax1.set_ylabel("Intensity (a.u.)")
        ax1.grid(True, alpha=0.45)
        ax1.legend(fontsize=8.5, frameon=True)

        ax2 = self.fig_ori.add_subplot(1, 2, 2)
        ax2.plot(res.u_deg, res.y_den, color="#2563eb", lw=1.5, label="I·sinν（分母）")
        ax2.fill_between(res.u_deg, 0, res.y_den, color="#2563eb", alpha=0.12)
        ax2.plot(res.u_deg, res.y_num, color="#d6531e", lw=1.5, label="I·cos²ν·sinν（分子）")
        ax2.fill_between(res.u_deg, 0, res.y_num, color="#d6531e", alpha=0.22)
        ax2.set_title(f"Polanyi 积分 [0°, 90°]   f_hkl = {_fmt(res.f_hkl, 4)}", fontsize=10.5)
        ax2.set_xlabel("归零方位角 u (°)")
        ax2.set_ylabel("加权强度")
        ax2.set_xlim(0, 90)
        ax2.grid(True, alpha=0.45)
        ax2.legend(fontsize=8.5, frameon=True)

        self.fig_ori.tight_layout(pad=1.0)
        self.canvas_ori.draw_idle()

        # 填充 11 列明细表
        n = res.u_deg.size
        self.tbl_ori.setRowCount(n)
        for i in range(n):
            vals = [
                f"{res.u_deg[i]:.2f}",
                f"{res.u_rad[i]:.5f}",
                f"{res.cos_u[i]:.5f}",
                f"{res.cos_theta[i]:.5f}",
                f"{res.cos_nu[i]:.5f}",
                f"{res.cos2_nu[i]:.5f}",
                f"{res.sin_nu[i]:.5f}",
                f"{res.i_half_raw[i]:.3f}",
                f"{res.i_corr[i]:.3f}",
                f"{res.y_num[i]:.4f}",
                f"{res.y_den[i]:.4f}",
            ]
            for c, s in enumerate(vals):
                it = QTableWidgetItem(s)
                it.setTextAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
                self.tbl_ori.setItem(i, c, it)

    def export_ori_single(self):
        cur = self.current_ori()
        if cur is None:
            return
        idx, rec = cur
        res = self.res_ori.get(idx)
        if res is None:
            self.recompute_orientation()
            res = self.res_ori.get(idx)
            if res is None:
                return
        self.export_dir.mkdir(exist_ok=True)
        path, _ = QFileDialog.getSaveFileName(
            self,
            "导出取向度 Excel 明细",
            str(self.export_dir / f"{rec.name}_orientation.xlsx"),
            "Excel (*.xlsx)",
        )
        if not path:
            return
        p = Path(path)
        if p.suffix.lower() != ".xlsx":
            p = p.with_suffix(".xlsx")
        try:
            C2.write_orientation_xlsx(p, res)
        except Exception as ex:
            QMessageBox.warning(self, "导出失败", str(ex))

    def export_ori_batch(self):
        if not self.recs_ori:
            return
        opt = self._pull_ori_options()
        results: list[C2.OrientationResult] = []
        errs = []
        for i, rec in enumerate(self.recs_ori):
            try:
                r = C2.compute_herman_orientation(rec, opt)
                self.res_ori[i] = r
                results.append(r)
            except Exception as ex:
                errs.append(f"{rec.name}: {ex}")
        if not results:
            QMessageBox.warning(self, "无可导出数据", "\n".join(errs))
            return
        self.export_dir.mkdir(exist_ok=True)
        path, _ = QFileDialog.getSaveFileName(
            self,
            "导出多样品取向汇总 Excel",
            str(self.export_dir / "WAXS_orientation_summary.xlsx"),
            "Excel (*.xlsx)",
        )
        if not path:
            return
        p = Path(path)
        if p.suffix.lower() != ".xlsx":
            p = p.with_suffix(".xlsx")
        try:
            C2.write_orientation_batch_xlsx(p, results)
        except Exception as ex:
            QMessageBox.warning(self, "导出失败", str(ex))
