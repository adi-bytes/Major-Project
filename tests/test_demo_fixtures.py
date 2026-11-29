"""Automated verification and integrity tests for demonstration test fixtures.

Verifies:
- All files in data/demo/ exist and adhere strictly to API schemas
- Zero NaN, infinite, or unphysical values in test cases and expected outputs
- Reverse recovery matches ground truth within scientific tolerances
- Design synthesis verdicts (met, compromise, infeasible) trigger accurately
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from pgsbd.api.schemas import (
    DesignRequest,
    DesignResponse,
    PredictRequest,
    PredictResponse,
    ReverseRequest,
    ReverseResponse,
)

DEMO_DIR = Path("data/demo")


# 1. Manifest and Directory Structure Tests
def test_demo_manifest_and_files_exist():
    """Verify manifest exists and every listed file is present on disk."""
    manifest_path = DEMO_DIR / "demo_manifest.json"
    assert manifest_path.exists(), "demo_manifest.json missing"

    with open(manifest_path, "r", encoding="utf-8") as f:
        manifest = json.load(f)

    assert manifest["project"].startswith("PG-SBD Designer")
    assert manifest["summary"]["forward_prediction_cases"] == 8
    assert manifest["summary"]["reverse_mode_cases"] == 6
    assert manifest["summary"]["design_mode_scenarios"] == 6

    for rel_path in manifest["files"]:
        p = Path(rel_path)
        assert p.exists(), f"Listed file {rel_path} does not exist on disk"


# 2. Forward Prediction Test Cases & Expected Outputs
def test_forward_test_cases_integrity():
    """Verify forward test cases and expected outputs conform to Pydantic schemas."""
    cases_path = DEMO_DIR / "forward" / "forward_test_cases.json"
    outputs_path = DEMO_DIR / "expected_outputs" / "forward_expected_outputs.json"
    csv_path = DEMO_DIR / "forward" / "forward_test_cases.csv"

    assert cases_path.exists()
    assert outputs_path.exists()
    assert csv_path.exists()

    with open(cases_path, "r", encoding="utf-8") as f:
        cases = json.load(f)
    with open(outputs_path, "r", encoding="utf-8") as f:
        outputs = json.load(f)

    assert len(cases) == 8
    assert len(outputs) == 8

    for c in cases:
        t_id = c["id"]
        inp = c["inputs"]

        # Validate with Pydantic request schema
        req = PredictRequest(wf=inp["wf"], temperature=inp["temperature"])
        assert 4.99 <= req.wf <= 5.19
        assert 300.0 <= req.temperature <= 500.0

        # Validate with Pydantic response schema
        assert t_id in outputs
        out = outputs[t_id]
        resp = PredictResponse.model_validate(out)

        assert len(resp.V) == 52
        assert len(resp.I_mean) == 52
        assert np.all(np.isfinite(resp.I_mean))
        assert np.all(np.array(resp.I_mean) > 0)
        assert resp.metrics.v_o > 0.2
        assert resp.metrics.r_on_sp > 1.0


# 3. Reverse Mode Test Cases & Ground Truth Accuracy
def test_reverse_test_cases_integrity():
    """Verify reverse mode test cases, curves, and recovery accuracy."""
    cases_path = DEMO_DIR / "reverse" / "reverse_test_cases.json"
    outputs_path = DEMO_DIR / "expected_outputs" / "reverse_expected_outputs.json"
    curves_path = DEMO_DIR / "reverse" / "reverse_iv_curves.csv"

    with open(cases_path, "r", encoding="utf-8") as f:
        cases = json.load(f)
    with open(outputs_path, "r", encoding="utf-8") as f:
        outputs = json.load(f)

    assert len(cases) == 6
    assert len(outputs) == 6
    assert curves_path.exists()

    for c in cases:
        r_id = c["id"]
        iv = c["input_iv_curve"]

        # Validate request schema
        req = ReverseRequest(v=iv["v"], i=iv["i"])
        assert len(req.v) == 52
        assert len(req.i) == 52

        # Validate response schema
        assert r_id in outputs
        out = outputs[r_id]
        resp = ReverseResponse.model_validate(out)

        rec = resp.recovered
        gt = c["ground_truth"]

        # Check recovery error
        wf_err = abs(rec.WF - gt["wf"])
        t_err = abs(rec.T - gt["temperature"])

        # Advisory scientific recovery tolerances
        assert wf_err < 0.025, f"High WF recovery error for {r_id}: {wf_err}"
        assert t_err < 15.0, f"High T recovery error for {r_id}: {t_err}"

        # Fit residual checks
        assert resp.fit_residual.mae_decades < 0.05
        assert np.isfinite(resp.fit_residual.objective_loss)

    # Check that REV-06 triggers boundary warnings
    rev06_out = outputs["REV-06"]
    assert len(rev06_out["warnings"]) >= 2
    assert any("boundary" in w.lower() for w in rev06_out["warnings"])


# 4. Design Mode Scenarios & Multi-Objective Verdict Integrity
def test_design_test_cases_integrity():
    """Verify design scenarios conform to schemas and display verified verdicts."""
    cases_path = DEMO_DIR / "design" / "design_test_cases.json"
    outputs_path = DEMO_DIR / "expected_outputs" / "design_expected_outputs.json"
    csv_path = DEMO_DIR / "design" / "design_test_cases.csv"

    with open(cases_path, "r", encoding="utf-8") as f:
        cases = json.load(f)
    with open(outputs_path, "r", encoding="utf-8") as f:
        outputs = json.load(f)

    assert len(cases) == 6
    assert len(outputs) == 6
    assert csv_path.exists()

    for c in cases:
        d_id = c["id"]
        req_dict = c["requirements"]

        # Validate request schema
        req = DesignRequest(
            target_v_br=req_dict["target_v_br"],
            target_r_on_sp=req_dict["target_r_on_sp"],
            target_v_o=req_dict["target_v_o"],
            target_ss=req_dict["target_ss"],
            target_i_on_4v=req_dict["target_i_on_4v"],
            tolerance=req_dict["tolerance"],
            method=c["method"],
            fixed_temperature=req_dict["fixed_temperature"],
        )
        assert req.tolerance > 0

        # Validate response schema
        assert d_id in outputs
        out = outputs[d_id]
        resp = DesignResponse.model_validate(out)

        assert len(resp.candidates) > 0
        assert len(resp.pareto_front) > 0

        for cand in resp.candidates:
            assert cand.verdict in ["met", "met_within_tolerance", "compromise", "infeasible"]
            p = cand.parameters
            assert 4.99 <= p["WF"] <= 5.19
            assert 3.0 <= p["t_D_um"] <= 15.0
            assert 1.0e15 <= p["N_net_cm3"] <= 6.0e16
            assert 50.0 <= p["d_um"] <= 500.0

            m = cand.metrics
            assert m["v_br"] > 100.0
            assert m["r_on_sp"] > 0.01

    # Check specific verdict triggers
    assert outputs["DSG-01"]["candidates"][0]["verdict"] == "met"
    assert outputs["DSG-05"]["candidates"][0]["verdict"] == "compromise"
    assert outputs["DSG-06"]["candidates"][0]["verdict"] == "infeasible"
