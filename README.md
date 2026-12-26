# PVDF Phase Tool

[![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![GUI](https://img.shields.io/badge/GUI-PySide6%20(Qt6)-41CD52)](https://doc.qt.io/qtforpython-6/)
[![License: GPL v3](https://img.shields.io/badge/License-GPLv3-blue.svg)](LICENSE)

## Windows x64 免安装版

在 [Releases](https://github.com/ZhiJieH-mat/PVDF-Phase-Tool/releases) 中选择对应版本的 `PVDF_Phase_Tool.exe`。将文件保存到可写目录后双击，无需安装 Python。首次启动需要解压运行库，请稍候。

- 记录和设置位于 EXE 旁的 `PVDF_Phase_Tool_files/data/`。迁移时请先关闭程序，再复制整个 `PVDF_Phase_Tool_files` 文件夹。
- 发布包不含个人记录。FTIR 特征峰数据库已内置。需要纯相参考谱的功能请按下文导入。
- 在 Windows x64 上自行构建时，先按下文安装源码依赖，在同一虚拟环境执行 `python -m pip install pyinstaller==6.22.3`，再运行 `build_windows.bat`。生成文件位于 `dist/`。构建环境为 Python 3.13.7。


面向 **聚偏氟乙烯（PVDF）** 多晶型结构表征的桌面端科研分析软件，集成 **1D WAXS 分峰拟合与晶粒尺寸**、**2D-WAXS 发表级伪彩出图与 Polanyi/Herman 晶面取向度计算**、以及 **透射红外（Transmission FTIR）四模式晶相定量与可信度体检**。

A desktop scientific analysis suite for **Poly(vinylidene fluoride) (PVDF)** polymorph characterization, integrating **1D WAXS peak deconvolution & crystallite size**, **publication-grade 2D-WAXS plotting & Polanyi/Herman orientation factor**, and **4-mode Transmission FTIR phase quantification with cross-method credibility diagnostics**.

---

## 核心功能 / Key Features

### 1. 1D WAXS 分峰与晶粒尺寸 (`waxs_core.py`, `phase_gui.py`)
- 支持拖放导入 `.txt` / `.xy` / `.csv` / `.dat` 1D 衍射数据，自动裁切、贴底直线 / 宽谱谷底 PCHIP 样条基线与面积归一化。
- 支持 Gaussian、Pearson VII、Pseudo-Voigt 峰形函数，NNLS 初值估计 + 两步有界 TRF 拟合。
- 输出总体积结晶度 $\chi_v$、非晶占比、晶内 $\alpha/\beta/\gamma$ 相对含量、Scherrer 晶粒尺寸（可选仪器展宽校正）、参数相关性（Dependency）与边界触碰诊断。
- 一键导出单样品 **5 工作表 Excel 报告**与多样品批量对比汇总表。

### 2. 2D-WAXS 伪彩图与晶面取向度 (`waxs2d_core.py`, `waxs2d_tab.py`)
- 直接读取 `.edf` / `.ctxti` 2D 散射图，提供 10 种科研色带、线性 / Log / Gamma / Asinh 强度映射、多图统一色标锁定、3×3 中值去噪与 Beamstop 视觉遮罩。
- 支持画布内自由拖拽 MD/TD 直角轴与晶面箭头标注，导出 300 DPI 无交互辅助线的发表级图片。
- 导入 1D 方位角曲线后，自动按 Polanyi 球面几何计算 $\langle\cos^2\nu\rangle$、Herman 取向因子 $f_{hkl}$ / 链轴 $f_c$ 及取向度 $\Pi$。

### 3. 透射红外（Transmission FTIR）多晶型定量 (`ftir_core.py`, `ftir_tab.py`, `ftir_peak_db.json`)
- 原生解析 **Bruker OPUS 二进制文件（`.0`/`.1`/`.2`）**、ASCII 文本（`.dpt`/`.csv`/`.txt`）及 `.xlsx`，支持 OPUS 块 / 表头关键词 / 数值范围多级 `T / A` 识别与吸光度饱和质检。
- **基线与防冲突机制**：局部线性基线自动在端点 `±6 cm⁻¹` 内吸附真实峰谷；开启全局 ALS 基线时自动禁用模式 4（NNLS），防止误扣宽非晶包络与双重扣基线。
- **三步定性诊断与避坑决策树**：骨架校验 + `614 cm⁻¹` 有序 $\gamma$ 相预警 + `600 cm⁻¹` 非晶预警 + 二阶导 `1275 cm⁻¹` 肩峰陷阱检测。
- **四模式定量引擎**：
  - **模式 1**：Cai et al. (2017) `763 / 840*` + P2VHR 峰谷高度差法；
  - **模式 2**：Mireja & Khakhar (2023) `1140–1320 cm⁻¹` 约束多高斯分峰（默认启用 $\beta\ 1275$ 同中心窄+宽双高斯，可选 **902.5 归零纯非晶差谱扣除**）；
  - **模式 3**：`902.5 cm⁻¹` 非晶定量（三峰 / 双峰 / 纯非晶谱 902.5 自标定，同步对齐 `740 cm⁻¹` 标尺）求 $t_{\text{am}}$、$\chi_{\text{am}}$、$\chi_c$；
  - **模式 4**：四相纯标准谱 NNLS 全谱重构（支持屏蔽饱和区与内置线性基线项）。
- **综合可信度与跨方法一致性体检**：自动检测吸光度饱和、参数触界、模式 2 vs 4 分歧、结晶度分歧、等效厚度偏差与 `902.5 / 740` 交叉偏差，并导出 5 表 Excel 报告。

---

## 快速安装与运行 / Installation & Usage

```bash
# 1. 克隆仓库 / Clone the repository
git clone https://github.com/ZhiJieH-mat/PVDF-Phase-Tool.git
cd PVDF-Phase-Tool

# 2. 创建并激活虚拟环境 / Create & activate a virtual environment
python -m venv .venv
# Windows (PowerShell):
.\.venv\Scripts\Activate.ps1
# macOS / Linux:
# source .venv/bin/activate

# 3. 安装依赖 / Install dependencies
pip install -r requirements.txt

# 4. 启动软件 / Launch the GUI
python phase_gui.py
```

Windows 用户配置好 `.venv` 后，也可直接双击 `启动PVDF多晶型分析工具.bat` 启动（支持将光谱文件直接拖放到窗口内自动分流导入）。

---

## 第三方纯标准谱说明 / Pure Reference Spectra (Mode 4 & Amorphous Subtraction)

为遵守数据版权规范，本仓库不包含第三方实测纯标准谱文件。若需使用 FTIR **模式 4（四相纯谱 NNLS）** 或 **模式 2/3 的纯非晶参考谱自标定/差谱扣除**，请从 Mireja & Khakhar (2023) 的公开数据集获取：
- **Mendeley Data**: `sfbpt6sjb3`（1 µm 纯非晶 / $\alpha$ / $\beta$ / $\gamma$ PVDF 透射红外光谱）
- 下载后在软件「透射红外」页点击 **「管理纯谱…」** 一键导入即可（亦支持导入你自建的室温四相纯谱）。

---

## 参考文献 / References

1. Purushothaman, M. et al., *ACS Appl. Polym. Mater.* **2024** (WAXS deconvolution & crystallite analysis).
2. Cai, X. et al., *RSC Adv.* **2017**, 7, 15382–15389 (Critical analysis of $\alpha$, $\beta$, and $\gamma$ phases in PVDF using FTIR).
3. Mireja, S.; Khakhar, D. V., *Polym. Eng. Sci.* **2023**, DOI: `10.1002/pen.26410` (Methods to characterize crystal polymorphs of PVDF using FTIR).
4. Benz, M.; Euler, W. B., *J. Appl. Polym. Sci.* **2003**, 89, 1093–1100.

---

## 示例数据与算法验证 / Examples & Verification

仓库内置了纯数学合成的示例光谱（位于 `examples/`，不涉及任何未发表实测数据）与回归验证脚本（`tests/test_core.py`），克隆后可直接运行以验证本地环境与算法精度：

```bash
python tests/test_core.py
```

也可以将 `examples/synthetic_waxs_pvdf.txt` 或 `examples/synthetic_ftir_pvdf.csv` 直接拖入软件窗口体验完整流程。

---

## 科研方法说明与免责声明 / Scientific Methodology & Disclaimer

- 本软件面向科研辅助分析，所有拟合与定量结果（尤其是 WAXS 晶相分峰、FTIR $\beta/\gamma$ 分离、绝对结晶度 $\chi_c$ 及全谱 NNLS 重构）均依赖于基线策略、峰形模型、实测膜厚与样品取向状态等假设条件。
- 对于高取向薄膜、吸光度饱和（$A > 2.0$）样品或存在显著散射/干涉条纹的光谱，建议结合多模式交叉检验与软件内置的“综合可信度体检”提示，并与 WAXS、DSC 等独立表征手段相互印证。
- 作者不对基于本软件结果得出的科研结论承担法律责任，正式发表前请用户自行核查原始数据与拟合残差。

---

## 作者说明与反馈 / About & Feedback

我是 2025 级研究生，预计于 2028 年毕业。我在 GPT 和 Gemini 的帮助下完成了这个项目。

如果你对项目有任何建议，欢迎发邮件至 [2512671668@qq.com](mailto:2512671668@qq.com)。在我毕业前，只要相关 AI 服务的订阅仍然有效，我就会根据大家的建议持续改进这个项目。

## 作者与许可协议 / Author & License

- **作者 / Author**: HSIAO ([@ZhiJieH-mat](https://github.com/ZhiJieH-mat)) · ORCID: [0009-0009-6017-0128](https://orcid.org/0009-0009-6017-0128)
- **许可协议 / License**: 本项目采用 [GNU General Public License v3.0 (GPL-3.0)](LICENSE) 开源（与 `PySide6` 的 LGPL-3.0 / GPL-3.0 许可兼容）。
- **引用 / Citation**: 如本软件对您的研究有所帮助，请点击 GitHub 右侧栏 **Cite this repository** 或参考 [`CITATION.cff`](CITATION.cff)。
