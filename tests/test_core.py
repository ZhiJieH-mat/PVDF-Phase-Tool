"""Minimal verification tests for PVDF_Phase_Tool using synthetic data."""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np
import waxs_core
import ftir_core


def test_waxs_synthetic():
    ex_file = ROOT / "examples" / "synthetic_waxs_pvdf.txt"
    assert ex_file.exists(), f"Missing example file: {ex_file}"
    rec = waxs_core.parse_spectrum_file(ex_file)
    res = waxs_core.fit_waxs_peaks(rec)
    assert res.r2 > 0.99, f"Expected WAXS R2 > 0.99, got {res.r2:.4f}"
    assert 30.0 < res.chi_v_pct < 85.0, f"Unexpected crystallinity chi_v_pct={res.chi_v_pct:.2f}%"
    beta_rel = res.phase_in_cr_pct.get("β", 0.0)
    assert beta_rel > 50.0, f"Expected beta-dominant synthetic WAXS, got {beta_rel:.2f}%"
    print(f"[PASS] WAXS synthetic fit: R2={res.r2:.5f}, chi_v={res.chi_v_pct:.2f}%, beta_rel={beta_rel:.2f}%")


def test_ftir_synthetic():
    ex_file = ROOT / "examples" / "synthetic_ftir_pvdf.csv"
    assert ex_file.exists(), f"Missing example file: {ex_file}"
    rec = ftir_core.parse_pasted_ftir_text("synthetic_ftir", ex_file.read_text(encoding="utf-8"))
    rec.opt.thickness_um = 8.0
    rec.opt.baseline_mode = "local"
    rec.opt.quant_mode = "deconv2023"

    res = ftir_core.analyze_ftir(rec)
    assert np.isfinite(res.mode1_cai["F_EA_percent"]), "Mode 1 (Cai 2017) failed"
    assert res.mode2_deconv["ok"], "Mode 2 (Mireja 2023) failed"
    assert res.mode2_deconv["R2"] > 0.98, f"Expected Mode 2 R2 > 0.98, got {res.mode2_deconv['R2']:.4f}"
    assert res.mode3_amorphous["ok"], "Mode 3 (902.5 amorphous) failed"
    assert res.F_EA > 60.0, f"Expected F(EA) > 60%, got {res.F_EA:.2f}%"
    assert res.F_beta > res.F_gamma, f"Expected beta > gamma, got beta={res.F_beta:.2f}%, gamma={res.F_gamma:.2f}%"

    # Verify ALS mutual exclusion with Mode 4 (NNLS)
    rec.opt.baseline_mode = "als"
    rec.opt.quant_mode = "nnls_pure"
    res_als = ftir_core.analyze_ftir(rec)
    assert not res_als.mode4_nnls["ok"] and res_als.mode4_nnls.get("disabled_by_als"), (
        "Mode 4 (NNLS) must be disabled when global ALS baseline is active"
    )
    assert np.isnan(res_als.F_beta), "Disabled Mode 4 should report NaN instead of silent fallback"
    print(
        f"[PASS] FTIR synthetic fit: F(EA)={res.F_EA:.2f}%, "
        f"Mode2 R2={res.mode2_deconv['R2']:.5f} (beta={res.F_beta:.2f}%, gamma={res.F_gamma:.2f}%), "
        f"ALS-NNLS exclusion verified"
    )


if __name__ == "__main__":
    test_waxs_synthetic()
    test_ftir_synthetic()
    print("All PVDF_Phase_Tool core tests passed.")
