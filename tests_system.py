"""
tests_system.py
EcoFlow AI — Comprehensive Functional Verification & Streamlit Page Test Suite

Every test verifies real computational behavior and fails strictly if a required feature
is missing, broken, leaking future data, or silently falling back to heuristics.
"""

import os
import sys
import io
import glob
import time
import tempfile
import py_compile
import datetime
import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.abspath(__file__))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)


def banner(title: str):
    print("\n" + "=" * 72)
    print(f"  {title}")
    print("=" * 72)


def main():
    banner("ECOFLOW AI — COMPLETE FUNCTIONAL & UI VERIFICATION SUITE")

    # ── 1. PYTHON SYNTAX COMPILATION ──────────────────────────────────────────
    print("\n[TEST 1/10] Python Syntax Compilation Across All Source Files...")
    py_files = sorted(
        glob.glob(os.path.join(ROOT, "*.py"))
        + glob.glob(os.path.join(ROOT, "config", "*.py"))
        + glob.glob(os.path.join(ROOT, "modules", "*.py"))
        + glob.glob(os.path.join(ROOT, "pages", "*.py"))
        + glob.glob(os.path.join(ROOT, "data", "*.py"))
    )
    assert len(py_files) == 21, f"Expected 21 Python source files, found {len(py_files)}"
    with tempfile.TemporaryDirectory() as tmpdir:
        for idx, fp in enumerate(py_files):
            py_compile.compile(fp, cfile=os.path.join(tmpdir, f"mod_{idx}.pyc"), doraise=True)
    print(f"  ✓ Compiled all {len(py_files)} Python files with 0 syntax errors.")

    # ── 2. DEPENDENCY & ENVIRONMENT CHECK ─────────────────────────────────────
    print("\n[TEST 2/10] Verifying All Dependencies & Minimum API Versions from requirements.txt...")
    required_imports = {
        "streamlit": "streamlit",
        "pandas": "pandas",
        "numpy": "numpy",
        "scikit-learn": "sklearn",
        "ortools": "ortools",
        "plotly": "plotly",
        "reportlab": "reportlab",
        "openpyxl": "openpyxl",
        "Pillow": "PIL",
    }
    for pkg_name, mod_name in required_imports.items():
        mod = __import__(mod_name)
        ver = getattr(mod, "__version__", "installed")
        print(f"  ✓ {pkg_name:14s}: {ver}")
        if pkg_name == "streamlit":
            ver_tuple = tuple(int(x) for x in ver.split(".")[:3])
            assert ver_tuple >= (1, 50, 0), f"Streamlit >= 1.50.0 required for width='stretch', found {ver}"
            print("  ✓ Verified Streamlit >= 1.50.0 (supports width='stretch', st.switch_page, AppTest).")

    # ── 3. DATASET LOADING, VALIDATION, CSV & EXCEL UPLOAD ────────────────────
    print("\n[TEST 3/10] Dataset Loading, Validation, CSV & Excel Upload...")
    from modules.data_loader import load_sample_data, load_uploaded_data, validate_dataset, get_dataset_info
    from modules.preprocessor import clean_data

    df = load_sample_data()
    is_valid, issues = validate_dataset(df)
    assert is_valid, f"Sample dataset failed validation: {issues}"
    info = get_dataset_info(df)
    assert info["n_rows"] > 100 and info["n_locations"] >= 3
    print(f"  ✓ Bundled synthetic demo dataset: {info['n_rows']} rows, {info['n_locations']} locations, {info['date_range']['start']} -> {info['date_range']['end']}")

    # Valid CSV upload (including duplicate and negative row to verify cleaning)
    csv_buf = io.BytesIO(
        b"date,location,waste_quantity_kg\n"
        b"2025-01-01,Library,10.0\n"
        b"2025-01-01,Library,12.0\n"
        b"2025-01-02,Library,-5.0\n"
        b"2025-01-03,Library,14.0\n"
    )
    csv_buf.name = "custom_test.csv"
    df_csv = load_uploaded_data(csv_buf)
    ok_csv, err_csv = validate_dataset(df_csv)
    assert ok_csv, f"Valid CSV rejected: {err_csv}"
    csv_info = get_dataset_info(df_csv)
    assert csv_info["date_location_duplicates"] == 1, "Duplicate (date, location) count not detected!"
    assert csv_info["negative_waste_count"] == 1, "Negative waste count not detected!"
    df_csv_clean = clean_data(df_csv)
    assert len(df_csv_clean) == 3, f"Expected 3 deduplicated rows after cleaning, got {len(df_csv_clean)}"
    assert (df_csv_clean["waste_quantity_kg"] >= 0).all(), "Negative waste remained after clean_data!"
    print("  ✓ CSV upload, duplicate detection, negative-value sanitization, and cleaning passed.")

    # Valid Excel (.xlsx) upload
    xlsx_buf = io.BytesIO()
    df_csv.to_excel(xlsx_buf, index=False, engine="openpyxl")
    xlsx_buf.seek(0)
    xlsx_buf.name = "custom_test.xlsx"
    df_xlsx = load_uploaded_data(xlsx_buf)
    ok_xlsx, err_xlsx = validate_dataset(df_xlsx)
    assert ok_xlsx and len(df_xlsx) == len(df_csv), f"Excel (.xlsx) upload failed: {err_xlsx}"
    print("  ✓ Excel (.xlsx) upload via openpyxl passed.")

    # Invalid CSV rejection
    bad_buf = io.BytesIO(b"foo,bar\n1,2\n")
    bad_buf.name = "invalid.csv"
    ok_bad, err_bad = validate_dataset(load_uploaded_data(bad_buf))
    assert not ok_bad and len(err_bad) > 0, "Invalid CSV without required columns should fail validation!"
    print("  ✓ Invalid CSV schema properly rejected.")

    # ── 4. LEAKAGE-FREE TEMPORAL VALIDATION & ADVERSARIAL LEAKAGE PROBE ───────
    print("\n[TEST 4/10] Leakage-Free Temporal Validation & Adversarial Leakage Probe...")
    from modules.preprocessor import train_test_split_temporal
    from modules.ml_models import train_prediction_pipeline, evaluate_recursive_multiday

    X_tr, X_te_wf, y_tr, y_te, feat_cols, enc, meta = train_test_split_temporal(df, test_ratio=0.20)
    cutoff_dt = pd.to_datetime(meta["cutoff_date"])
    assert pd.to_datetime(meta["train_date_range"][1]) < cutoff_dt, "Training window crossed cutoff_date!"
    assert pd.to_datetime(meta["test_date_range"][0]) >= cutoff_dt, "Test window preceded cutoff_date!"

    # Adversarial Leakage Probe A: Mutate future test values massively & inject an unseen test location.
    # Training statistics and encoder classes MUST remain 100% invariant!
    df_perturbed = df.copy()
    df_perturbed["date"] = pd.to_datetime(df_perturbed["date"])
    future_mask = df_perturbed["date"] >= cutoff_dt
    df_perturbed.loc[future_mask, "waste_quantity_kg"] = 9999.0
    # Add an unseen location strictly in the test period
    extra_row = pd.DataFrame([{"date": cutoff_dt, "location": "Unseen Future Lab", "waste_quantity_kg": 42.0}])
    df_perturbed = pd.concat([df_perturbed, extra_row], ignore_index=True)

    X_tr_p, _, y_tr_p, _, _, enc_p, meta_p = train_test_split_temporal(df_perturbed, test_ratio=0.20)
    assert meta_p["train_global_mean"] == meta["train_global_mean"], "LEAKAGE DETECTED: test values altered training mean!"
    assert list(enc_p.classes_) == list(enc.classes_), "LEAKAGE DETECTED: unseen test location leaked into LabelEncoder!"
    assert "Unseen Future Lab" in meta_p["unseen_test_locations"], "Unseen test location was not safely tracked!"
    assert np.allclose(y_tr_p.to_numpy(), y_tr.to_numpy()), "LEAKAGE DETECTED: test mutation altered y_train!"
    print(f"  ✓ Chronological split verified: Train {meta['train_date_range'][0]}..{meta['train_date_range'][1]} | Test {meta['test_date_range'][0]}..{meta['test_date_range'][1]}")
    print("  ✓ Adversarial leakage probe passed: training stats, targets, and encoder 100% invariant to future test mutations.")

    # ── 5. ML TRAINING, METRIC MATH VERIFICATION & RECURSIVE ZERO-LEAKAGE ─────
    print("\n[TEST 5/10] Linear Regression & Random Forest Training + Metric Verification...")
    tm, err = train_prediction_pipeline(df, n_estimators=80, max_depth=8, test_ratio=0.20)
    assert tm is not None and tm.is_trained and err is None, f"Model training failed: {err}"
    assert tm.rf_model.n_estimators == 80 and tm.rf_model.max_depth == 8, "Hyperparameters did not propagate to RandomForest!"

    # Verify MAE, RMSE, R² mathematically against raw numpy calculations
    for label, metrics in [("Linear Regression", tm.lr_metrics), ("Random Forest", tm.rf_metrics)]:
        act = np.asarray(metrics["actuals"], dtype=float)
        prd = np.asarray(metrics["predictions"], dtype=float)
        calc_mae = round(float(np.mean(np.abs(act - prd))), 3)
        calc_rmse = round(float(np.sqrt(np.mean((act - prd) ** 2))), 3)
        ss_res = float(np.sum((act - prd) ** 2))
        ss_tot = float(np.sum((act - np.mean(act)) ** 2))
        calc_r2 = round(1.0 - ss_res / ss_tot, 3)
        assert abs(calc_mae - metrics["mae"]) < 1e-6, f"{label} MAE mismatch!"
        assert abs(calc_rmse - metrics["rmse"]) < 1e-6, f"{label} RMSE mismatch!"
        assert abs(calc_r2 - metrics["r2"]) < 1e-6, f"{label} R² mismatch!"
        print(f"  ✓ {label:18s} (Recursive Multi-Day): MAE={metrics['mae']:.3f} kg | RMSE={metrics['rmse']:.3f} kg | R²={metrics['r2']:.3f}")

    # Adversarial Leakage Probe B: Confirm recursive predictions NEVER use actual future test waste
    test_eval_mutated = tm.test_eval_df.copy()
    test_eval_mutated["waste_quantity_kg"] = test_eval_mutated["waste_quantity_kg"] * 50.0 + 500.0
    rf_rec_mut = evaluate_recursive_multiday(
        tm.rf_model,
        test_eval_mutated,
        tm.metadata["train_history_by_location"],
        tm.feature_cols,
        tm.metadata["train_loc_means"],
        tm.metadata["train_global_mean"],
    )
    assert np.allclose(rf_rec_mut["predictions"], tm.rf_metrics["predictions"]), (
        "LEAKAGE DETECTED: recursive multi-day predictions changed when future test actuals were mutated!"
    )
    expected_best = "Linear Regression" if tm.lr_metrics["mae"] < tm.rf_metrics["mae"] else "Random Forest Regressor"
    assert tm.best_model_name == expected_best, "best_model_name does not match actual lower MAE!"
    print(f"  ✓ Recursive evaluation verified: predictions 100% independent of future test actuals.")
    print(f"  ✓ Empirical test-set leader: {tm.best_model_name} (dynamic, never hardcoded).")

    # Verify Streamlit model cache reuse & invalidation on dataset/hyperparameter changes
    from modules.ml_models import get_trained_models
    from modules.data_loader import compute_dataset_fingerprint
    key_a = compute_dataset_fingerprint(df)
    tm_c1, _ = get_trained_models(df, key_a, n_estimators=60, max_depth=8, test_ratio=0.20)
    tm_c2, _ = get_trained_models(df, key_a, n_estimators=60, max_depth=8, test_ratio=0.20)
    assert tm_c1 is tm_c2, "Model cache missed on identical dataset + hyperparameters!"

    df_mod = df.copy()
    df_mod.loc[0, "waste_quantity_kg"] = float(df_mod.loc[0, "waste_quantity_kg"]) + 25.0
    key_b = compute_dataset_fingerprint(df_mod)
    assert key_b != key_a, "Dataset fingerprint failed to detect data modification!"
    tm_c3, _ = get_trained_models(df_mod, key_b, n_estimators=60, max_depth=8, test_ratio=0.20)
    assert tm_c3 is not tm_c1, "Model cache returned stale model after dataset changed!"

    tm_c4, _ = get_trained_models(df, key_a, n_estimators=120, max_depth=8, test_ratio=0.20)
    assert tm_c4 is not tm_c1 and tm_c4.rf_model.n_estimators == 120, "Model cache ignored hyperparameter change!"
    print("  ✓ Model cache reuse (same inputs) and invalidation (new dataset / hyperparams) verified.")

    # ── 6. USER-INPUT WASTE PREDICTION RESPONSIVENESS ─────────────────────────
    print("\n[TEST 6/10] Waste Prediction Responsiveness to User Inputs...")
    tomorrow = datetime.date.today() + datetime.timedelta(days=1)
    next_week = datetime.date.today() + datetime.timedelta(days=8)

    f_canteen_high = tm.forecast_future(df, "College Canteen", tomorrow, baseline_kg=30.0, category_multiplier=1.0)
    f_canteen_low = tm.forecast_future(df, "College Canteen", tomorrow, baseline_kg=6.0, category_multiplier=1.0)
    f_canteen_org = tm.forecast_future(df, "College Canteen", tomorrow, baseline_kg=30.0, category_multiplier=0.65)
    f_library = tm.forecast_future(df, "Library", next_week, baseline_kg=4.5, category_multiplier=1.0)
    f_unknown = tm.forecast_future(df, "Brand New Building", tomorrow, baseline_kg=10.0, category_multiplier=1.0)

    assert f_canteen_high["lr_pred_kg"] != f_canteen_low["lr_pred_kg"], "LR prediction did not respond to baseline_kg change!"
    assert f_canteen_high["rf_pred_kg"] != f_canteen_low["rf_pred_kg"], "RF prediction did not respond to baseline_kg change!"
    assert abs(f_canteen_org["rf_pred_kg"] - round(f_canteen_high["rf_total_kg"] * 0.65, 3)) <= 0.01, "Category multiplier mismatch!"
    assert f_library["horizon_days"] >= 7, "Multi-day future date did not advance recursive horizon!"
    assert not f_unknown["is_known_location"] and f_unknown["rf_pred_kg"] >= 0, "Unknown location handling failed!"
    print(f"  ✓ College Canteen (30 kg baseline): LR={f_canteen_high['lr_pred_kg']:.2f} kg, RF={f_canteen_high['rf_pred_kg']:.2f} kg")
    print(f"  ✓ College Canteen ( 6 kg baseline): LR={f_canteen_low['lr_pred_kg']:.2f} kg, RF={f_canteen_low['rf_pred_kg']:.2f} kg")
    print(f"  ✓ Library (+8d recursive)         : LR={f_library['lr_pred_kg']:.2f} kg, RF={f_library['rf_pred_kg']:.2f} kg")
    print(f"  ✓ Unknown location fallback       : LR={f_unknown['lr_pred_kg']:.2f} kg, RF={f_unknown['rf_pred_kg']:.2f} kg")

    # ── 7. GOOGLE OR-TOOLS ROUTE OPTIMIZATION (N=2,3,4,5,8 + DEPOT) ───────────
    print("\n[TEST 7/10] Google OR-Tools TSP Route Optimization (N=2, 3, 4, 5, 8)...")
    from modules.route_optimizer import (
        ORTOOLS_AVAILABLE,
        ORTOOLS_VERSION,
        compute_distance_matrix,
        compute_original_route_distance,
        compute_route_distance,
        optimize_route_ortools,
        format_route_results,
    )
    from config.settings import LOCATIONS, LOCATION_COORDS

    assert ORTOOLS_AVAILABLE, "CRITICAL FAILURE: Google OR-Tools is NOT installed or failed to import!"
    print(f"  ✓ Google OR-Tools verified installed: v{ORTOOLS_VERSION}")

    # Test N=2 direct round trip labeling
    sub2 = LOCATIONS[:2]
    mat2 = compute_distance_matrix(sub2, LOCATION_COORDS)
    orig2 = compute_original_route_distance(sub2, mat2, depot_index=0)
    r2, d2, eng2, stype2 = optimize_route_ortools(sub2, mat2, depot_index=0)
    res2 = format_route_results(sub2, r2, orig2, d2, solver_engine=eng2, solver_type=stype2, depot_name=sub2[0])
    assert res2["solver_type"] == "direct_roundtrip" and not res2["is_ortools"] and not res2["is_fallback"]
    assert abs(orig2 - d2) < 1e-6, "2-point original and direct round trip distances must be equal!"
    print(f"  ✓ N=2 direct round trip honestly labeled: '{eng2}' ({d2:.3f} km)")

    # Test N=3, 4, 5, 8 with Google OR-Tools strictly required (FAIL if fallback is used)
    last_route_results = None
    for k in [3, 4, 5, len(LOCATIONS)]:
        sub = LOCATIONS[:k]
        depot_idx = 2 if k >= 4 else 0
        depot_name = sub[depot_idx]
        mat = compute_distance_matrix(sub, LOCATION_COORDS)
        orig_d = compute_original_route_distance(sub, mat, depot_index=depot_idx)
        opt_r, opt_d, eng, stype = optimize_route_ortools(
            sub, mat, depot_index=depot_idx, time_limit_seconds=2
        )
        res = format_route_results(sub, opt_r, orig_d, opt_d, solver_engine=eng, solver_type=stype, depot_name=depot_name)

        # STRICT SOLVER ASSERTION: Must use actual OR-Tools, NEVER fallback
        if stype != "ortools" or res["is_fallback"] or not res["is_ortools"]:
            raise AssertionError(f"CRITICAL FAILURE: Fallback used instead of Google OR-Tools for N={k}: {eng}")

        # Route topology assertions: starts & ends at designated depot, every stop visited exactly once
        assert opt_r[0] == depot_name and opt_r[-1] == depot_name, f"Route for N={k} did not start/end at depot '{depot_name}'!"
        assert len(opt_r) == k + 1, f"Expected {k+1} stops in closed tour, got {len(opt_r)}"
        assert len(set(opt_r[:-1])) == k and set(opt_r[:-1]) == set(sub), f"Stops not visited exactly once for N={k}!"

        # Distance calculation consistency check
        recomputed = compute_route_distance(opt_r, sub, mat)
        assert abs(recomputed - opt_d) < 1e-6, f"Distance calculation inconsistency: {recomputed} vs {opt_d}"
        assert opt_d <= orig_d + 1e-6, f"Optimized distance ({opt_d}) exceeded original ({orig_d})!"
        assert res["vehicle_capacity_enforced"] is False

        print(
            f"  ✓ N={k} (Depot='{depot_name}'): Orig={orig_d:.3f} km -> OR-Tools={opt_d:.3f} km "
            f"(Saved {res['distance_saved_km']:.3f} km / {res['percentage_reduction']:.1f}%) | {eng}"
        )
        last_route_results = res

    # Verify Settings strategy propagation (SAVINGS + TABU_SEARCH)
    r_alt, d_alt, eng_alt, stype_alt = optimize_route_ortools(
        LOCATIONS,
        compute_distance_matrix(LOCATIONS, LOCATION_COORDS),
        depot_index=0,
        first_solution_strategy="SAVINGS",
        local_search_metaheuristic="TABU_SEARCH",
        time_limit_seconds=1,
    )
    assert stype_alt == "ortools" and "SAVINGS" in eng_alt and "TABU_SEARCH" in eng_alt
    print(f"  ✓ Custom OR-Tools strategy settings verified: {eng_alt} ({d_alt:.3f} km)")

    # Verify fallback nearest-neighbour method when OR-Tools is unavailable (simulated safely)
    import modules.route_optimizer as ro_mod
    orig_avail = ro_mod.ORTOOLS_AVAILABLE
    try:
        ro_mod.ORTOOLS_AVAILABLE = False
        mat_fb = compute_distance_matrix(LOCATIONS, LOCATION_COORDS)
        orig_fb = compute_original_route_distance(LOCATIONS, mat_fb, depot_index=2)
        fb_route, fb_dist, fb_eng, fb_type = optimize_route_ortools(LOCATIONS, mat_fb, depot_index=2)
        fb_res = format_route_results(LOCATIONS, fb_route, orig_fb, fb_dist, solver_engine=fb_eng, solver_type=fb_type, depot_name=LOCATIONS[2])
        assert fb_type == "fallback" and fb_res["is_fallback"] is True and fb_res["is_ortools"] is False
        assert "Nearest-Neighbour Fallback" in fb_res["solver_used"]
        assert fb_route[0] == LOCATIONS[2] and fb_route[-1] == LOCATIONS[2]
        assert len(fb_route) == len(LOCATIONS) + 1 and set(fb_route[:-1]) == set(LOCATIONS)
        assert fb_res["vehicle_capacity_enforced"] is False
        print(f"  ✓ Fallback verified (simulated OR-Tools unavailable): {fb_dist:.3f} km | '{fb_eng}' (is_ortools=False, is_fallback=True)")
    finally:
        ro_mod.ORTOOLS_AVAILABLE = orig_avail

    # ── 8. ANALYTICS, INSIGHTS, CSV & PDF REPORTS (WITH & WITHOUT OPTIONAL DATA) ─
    print("\n[TEST 8/10] Analytics, Insights, and CSV/PDF Report Generation...")
    from modules.analytics import (
        compute_summary_kpis, get_daily_stats, get_weekly_stats, get_monthly_stats,
        get_location_stats, get_day_of_week_stats, generate_ai_insights, build_campus_map
    )
    from modules.report_generator import generate_csv_report, generate_pdf_report

    kpis = compute_summary_kpis(df)
    assert kpis["total_waste_kg"] > 0 and not get_daily_stats(df).empty
    assert not get_weekly_stats(df).empty and not get_monthly_stats(df).empty
    assert not get_location_stats(df).empty and not get_day_of_week_stats(df).empty

    insights = generate_ai_insights(df, trained_models=tm, route_results=last_route_results)
    assert len(insights) == 5
    map_fig = build_campus_map(
        [{"name": l, "lat": LOCATION_COORDS[l][0], "lon": LOCATION_COORDS[l][1], "avg_waste": 10.0, "pred_waste": None, "priority": "Normal"} for l in LOCATIONS],
        route_order=last_route_results["optimized_route"],
    )
    assert map_fig is not None and len(map_fig.data) >= 2

    m_metrics = {"Linear Regression": tm.lr_metrics, "Random Forest Regressor": tm.rf_metrics}
    prio_list = [("College Canteen", f_canteen_high["recommended_pred_kg"]), ("Library", f_library["recommended_pred_kg"])]

    csv_full = generate_csv_report(df, model_metrics=m_metrics, route_results=last_route_results)
    pdf_full = generate_pdf_report(df, model_metrics=m_metrics, priority_locations=prio_list, route_results=last_route_results)
    assert len(csv_full) > 5000 and b"MODEL PERFORMANCE" in csv_full and b"ROUTE OPTIMIZATION" in csv_full
    assert len(pdf_full) > 2500 and pdf_full.startswith(b"%PDF")

    # Verify graceful handling when models and routes are absent
    csv_min = generate_csv_report(df, model_metrics=None, route_results=None)
    pdf_min = generate_pdf_report(df, model_metrics=None, priority_locations=None, route_results=None)
    assert len(csv_min) > 1000 and pdf_min.startswith(b"%PDF")
    print(f"  ✓ Analytics & OpenStreetMap verified (KPI total={kpis['total_waste_kg']:.1f} kg, {len(insights)} insights).")
    print(f"  ✓ Reports verified: Full CSV={len(csv_full):,} B | Full PDF={len(pdf_full):,} B | Missing-data PDF={len(pdf_min):,} B.")

    # ── 9. ALL 8 STREAMLIT PAGES HEADLESS UI EXECUTION (AppTest) ──────────────
    print("\n[TEST 9/10] Executing All 8 Streamlit Pages via streamlit.testing.v1.AppTest...")
    from streamlit.testing.v1 import AppTest

    pages = [
        ("01_Overview_Dashboard.py", "Overview Dashboard"),
        ("02_Waste_Prediction.py", "Waste Prediction"),
        ("03_Location_Management.py", "Location Management"),
        ("04_Smart_Route_Optimizer.py", "Smart Route Optimizer"),
        ("05_Analytics_&_Reports.py", "Analytics & Reports"),
        ("06_Dataset_Management.py", "Dataset Management"),
        ("07_Model_Performance.py", "Model Performance"),
        ("08_Settings.py", "Settings"),
    ]

    page_timings = []
    for fname, title in pages:
        fpath = os.path.join(ROOT, "pages", fname)
        at = AppTest.from_file(fpath, default_timeout=30)
        t0 = time.perf_counter()
        at.run()
        t_first_ms = (time.perf_counter() - t0) * 1000.0
        if at.exception:
            raise AssertionError(f"Page '{fname}' raised exception on load: {at.exception[0].value}")

        t1 = time.perf_counter()
        at.run()
        t_second_ms = (time.perf_counter() - t1) * 1000.0
        if at.exception:
            raise AssertionError(f"Page '{fname}' raised exception on 2nd visit: {at.exception[0].value}")
        page_timings.append((title, fname, t_first_ms, t_second_ms))

        # Interactive control verification across ALL 8 pages
        if fname == "01_Overview_Dashboard.py":
            assert len(at.selectbox) >= 1, "Overview location filter selectbox missing!"
            at.selectbox[0].select("College Canteen").run()
            assert not at.exception, f"Overview location filter failed: {at.exception}"
            reset_btns = [b for b in at.button if "Reset Filters" in b.label]
            assert reset_btns, "Reset Filters button missing!"
            reset_btns[0].click().run()
            assert not at.exception, f"Overview Reset Filters failed: {at.exception}"

        elif fname == "02_Waste_Prediction.py":
            assert len(at.selectbox) >= 2, "Waste Prediction dropdowns missing!"
            assert len(at.date_input) >= 1, "Waste Prediction date input missing!"
            assert len(at.number_input) >= 1, "Waste Prediction baseline input missing!"
            pred_btns = [b for b in at.button if "Predict Waste Quantity" in b.label]
            assert pred_btns, "Predict Waste Quantity button missing!"

            # Submission 1: College Canteen with 28.5 kg baseline, Total Mixed Solid Waste
            at.selectbox(key="pred_input_loc").select("College Canteen").run()
            at.number_input(key="pred_input_base").set_value(28.5).run()
            [b for b in at.button if "Predict Waste Quantity" in b.label][0].click().run()
            assert not at.exception, f"Predict click #1 crashed: {at.exception}"
            pred1 = dict(at.session_state["latest_prediction"])
            assert pred1["lr_pred_val"] > 0 and pred1["rf_pred_val"] > 0
            assert "College Canteen" in at.session_state["predictions"]

            # Submission 2: Change baseline to 7.5 kg & waste category to Organic (65% share)
            at.number_input(key="pred_input_base").set_value(7.5).run()
            at.selectbox(key="pred_input_cat").select("Organic & Food Fraction (Est. 65% Share)").run()
            [b for b in at.button if "Predict Waste Quantity" in b.label][0].click().run()
            assert not at.exception, f"Predict click #2 crashed: {at.exception}"
            pred2 = dict(at.session_state["latest_prediction"])
            assert pred2["lr_pred_val"] != pred1["lr_pred_val"], "UI LR prediction did not change with user inputs!"
            assert pred2["rf_pred_val"] != pred1["rf_pred_val"], "UI RF prediction did not change with user inputs!"

        elif fname == "03_Location_Management.py":
            assert len(at.text_input) >= 1 and len(at.selectbox) >= 1
            at.text_input[0].input("Canteen").run()
            assert not at.exception, f"Location search failed: {at.exception}"
            add_btns = [b for b in at.button if "Add Location" in b.label]
            assert add_btns, "Add Location toggle button missing!"
            add_btns[0].click().run()
            assert not at.exception, f"Add Location form toggle failed: {at.exception}"

        elif fname == "04_Smart_Route_Optimizer.py":
            assert len(at.multiselect) >= 1 and len(at.selectbox) >= 1
            at.selectbox(key="route_depot_loc").select("Library").run()
            opt_btns = [b for b in at.button if "Run Route Optimization" in b.label]
            assert opt_btns, "Run Route Optimization button missing!"
            opt_btns[0].click().run()
            assert not at.exception, f"Route optimization button click crashed: {at.exception}"
            rr = at.session_state["route_results"]
            assert rr and rr.get("solver_type") == "ortools" and rr.get("depot") == "Library", f"Expected OR-Tools route from Library, got: {rr}"

        elif fname == "05_Analytics_&_Reports.py":
            # Verify lazy section loading: initial load is Time-Series only (no eager PDF/CSV generated)
            assert "_last_csv_bytes" not in at.session_state and "_last_pdf_bytes" not in at.session_state
            assert len(at.radio) >= 1, "Temporal aggregation radio missing!"
            at.radio[0].set_value("Weekly").run()
            assert not at.exception, f"Weekly aggregation switch failed: {at.exception}"
            at.radio[0].set_value("Monthly").run()
            assert not at.exception, f"Monthly aggregation switch failed: {at.exception}"

            # Switch across all lazy segmented sections
            nav = at.get("button_group")[0]
            nav.select("📍 Location Intelligence").run()
            assert not at.exception, f"Location Intelligence section failed: {at.exception}"
            at.get("button_group")[0].select("🤖 Model & Route Benchmark").run()
            assert not at.exception, f"Model & Route Benchmark section failed: {at.exception}"
            at.get("button_group")[0].select("📥 Downloadable Reports").run()
            assert not at.exception, f"Downloadable Reports section failed: {at.exception}"

            # Verify on-demand CSV & PDF generation
            csv_btns = [b for b in at.button if "Prepare CSV Report" in b.label]
            pdf_btns = [b for b in at.button if "Generate PDF Document" in b.label]
            assert csv_btns and pdf_btns, "CSV/PDF generate buttons missing in Reports section!"
            csv_btns[0].click().run()
            assert not at.exception, f"CSV button click crashed: {at.exception}"
            assert "_last_csv_bytes" in at.session_state and len(at.session_state["_last_csv_bytes"]) > 1000
            [b for b in at.button if "Generate PDF Document" in b.label][0].click().run()
            assert not at.exception, f"PDF button click crashed: {at.exception}"
            assert "_last_pdf_bytes" in at.session_state and at.session_state["_last_pdf_bytes"].startswith(b"%PDF")

        elif fname == "06_Dataset_Management.py":
            # Section 1: Data Sources & Upload (default)
            restore_btns = [b for b in at.button if "Restore Bundled Synthetic Demo Dataset" in b.label]
            assert restore_btns, "Restore Bundled Synthetic Demo Dataset button missing!"
            restore_btns[0].click().run()
            assert not at.exception, f"Restore sample dataset button crashed: {at.exception}"

            # Section 2: Dataset Preview & Quality (lazy)
            at.get("button_group")[0].select("👁️ Dataset Preview & Quality").run()
            assert not at.exception, f"Dataset Preview & Quality section failed: {at.exception}"

            # Section 3: Clean & Preprocess Data (lazy)
            at.get("button_group")[0].select("🧹 Clean & Preprocess Data").run()
            assert not at.exception, f"Clean & Preprocess section failed: {at.exception}"
            clean_btns = [b for b in at.button if "Run Data Cleansing Pipeline" in b.label]
            assert clean_btns, "Run Data Cleansing Pipeline button missing!"
            clean_btns[0].click().run()
            assert not at.exception, f"Data cleansing button click crashed: {at.exception}"
            assert "_cleaned_df" in at.session_state and not at.session_state["_cleaned_df"].empty

            # Section 4: Download CSV Template (lazy)
            at.get("button_group")[0].select("📋 Download CSV Template").run()
            assert not at.exception, f"Download CSV Template section failed: {at.exception}"

        elif fname == "07_Model_Performance.py":
            tm_ui = at.session_state["trained_models"]
            assert tm_ui is not None and getattr(tm_ui, "is_trained", False), "Models failed to train on Model Performance page!"

        elif fname == "08_Settings.py":
            save_ops = [b for b in at.button if "Save Operational Thresholds" in b.label]
            assert save_ops, "Save Operational Thresholds button missing!"
            save_ops[0].click().run()
            assert not at.exception, f"Save Operational Thresholds failed: {at.exception}"

            at.get("button_group")[0].select("🤖 ML & OR-Tools Configuration").run()
            assert not at.exception, f"ML & OR-Tools Settings section failed: {at.exception}"
            save_algo = [b for b in at.button if "Save & Apply Algorithm Settings" in b.label]
            assert save_algo, "Save & Apply Algorithm Settings button missing!"
            save_algo[0].click().run()
            assert not at.exception, f"Save & Apply Algorithm Settings failed: {at.exception}"

            at.get("button_group")[0].select("🎨 Visual Theme & Palette").run()
            assert not at.exception
            at.get("button_group")[0].select("📖 About & Specifications").run()
            assert not at.exception

        print(f"  ✓ {title:22s} ({fname:28s}) | 1st: {t_first_ms:6.1f} ms | 2nd: {t_second_ms:5.1f} ms")

    tot_1st = sum(x[2] for x in page_timings)
    tot_2nd = sum(x[3] for x in page_timings)
    print(f"  ──────────────────────────────────────────────────────────────────────")
    print(f"  ✓ All 8 pages total timing | 1st visit: {tot_1st:7.1f} ms | 2nd visit: {tot_2nd:6.1f} ms (avg {tot_2nd/len(page_timings):.1f} ms/page)")

    # ── 10. GITHUB READINESS & NAVIGATION STRUCTURE CHECK ─────────────────────
    print("\n[TEST 10/10] Verifying Navigation Entrypoint, .gitignore & Required Files...")
    required_project_files = [
        ".gitignore",
        ".streamlit/config.toml",
        "app.py",
        "README.md",
        "requirements.txt",
        "assets/styles.css",
        "config/settings.py",
        "data/sample_dataset.csv",
    ]
    for rel in required_project_files:
        assert os.path.exists(os.path.join(ROOT, rel)), f"Required project file missing: {rel}"

    with open(os.path.join(ROOT, ".gitignore"), "r", encoding="utf-8") as gf:
        gi_text = gf.read()
    for pat in ["__pycache__/", "*.py[cod]", ".venv/", "venv/", ".env", ".streamlit/secrets.toml", "*.tmp", "*.log"]:
        assert pat in gi_text, f".gitignore missing required exclusion pattern: {pat}"

    # Verify sidebar page numbering 01..08 matches expected multi-page navigation
    discovered_pages = sorted(
        os.path.basename(p) for p in glob.glob(os.path.join(ROOT, "pages", "[0-9][0-9]_*.py"))
    )
    assert len(discovered_pages) == 8, f"Expected 8 numbered sidebar pages, found {len(discovered_pages)}: {discovered_pages}"
    with open(os.path.join(ROOT, "app.py"), "r", encoding="utf-8") as af:
        app_src = af.read()
    assert "pages/01_Overview_Dashboard.py" in app_src, "app.py does not route to 01_Overview_Dashboard.py!"
    print(f"  ✓ All {len(required_project_files)} core project files present; .gitignore excludes caches, venvs, secrets & temps.")
    print(f"  ✓ Verified app.py entrypoint + all 8 numbered sidebar pages: {', '.join(discovered_pages)}")

    banner("ALL 10 VERIFICATION STAGES PASSED (10/10 PASSED, 0 FAILED)!")


if __name__ == "__main__":
    main()
