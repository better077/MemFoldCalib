"""Unit tests for MemFoldCalib core calibration functions (SAP v3.1.3 E1/E2 compliant)."""

import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

from memfoldcalib.calibration import (
    bh_fdr,
    calibrate_hits_dataframe,
    check_domain_applicability,
    compress_fit_scores,
    compute_tm_overlap_frac,
    evaluate_stratum_pvals,
    expand_fit_scores,
    fit_gpd_tail_model,
    is_untestable_stratum,
    list_pretrained_models,
    load_pretrained_models,
    node_cluster_fpr_ci,
    parse_tmbed_pred,
    pred_to_tm_spans,
    wilson_ci,
)
from memfoldcalib.cli import main as cli_main


class TestMemFoldCalib(unittest.TestCase):
    def test_bh_fdr_monotonic(self):
        p = np.array([0.001, 0.02, 0.015, 0.5, 0.8])
        q = bh_fdr(p)
        self.assertEqual(len(q), len(p))
        self.assertTrue(np.all((q >= 0.0) & (q <= 1.0)))
        self.assertTrue(np.all(q >= p))
        order = np.argsort(p)
        self.assertTrue(np.all(np.diff(q[order]) >= -1e-12))

    def test_wilson_ci_bounds(self):
        p, lo, hi = wilson_ci(30, 100)
        self.assertAlmostEqual(p, 0.30, places=6)
        self.assertLess(lo, p)
        self.assertGreater(hi, p)
        self.assertGreaterEqual(lo, 0.0)
        self.assertLessEqual(hi, 1.0)

    def test_tmbed_parsing_and_overlap(self):
        txt = ">protA\nACDEFGHIKLMN\n...HHHHHH...\n"
        with tempfile.TemporaryDirectory() as td:
            fp = Path(td) / "test.pred"
            fp.write_text(txt, encoding="utf-8")
            parsed = parse_tmbed_pred(fp)
        self.assertIn("protA", parsed)
        spans = pred_to_tm_spans(parsed["protA"][1])
        self.assertEqual(spans, [(4, 9)])
        self.assertAlmostEqual(compute_tm_overlap_frac(1, 12, spans), 6 / 12, places=6)
        self.assertAlmostEqual(compute_tm_overlap_frac(4, 9, spans), 1.0, places=6)
        self.assertEqual(compute_tm_overlap_frac(1, 3, spans), 0.0)

    def test_gpd_e1_exponential_refit_and_floor(self):
        rng = np.random.default_rng(7)
        # Uniform bounded tail guarantees raw MLE c_shape < 0 -> triggers E1 refit!
        fit_s = rng.uniform(0.0, 20.0, size=1500)
        hold_s = rng.uniform(0.0, 20.0, size=1500)
        m = fit_gpd_tail_model(fit_s, hold_s, tail_quantiles=(0.95,), seed=7)
        self.assertLess(m["c_shape_raw"], 0.0)
        self.assertEqual(m["c_shape"], 0.0)
        self.assertTrue(m["refit_exponential_e1"])
        # Even at extreme score 10000, p-value respects p_floor (never 1e-300!)
        if not m["use_ecdf_fallback"]:
            pv = evaluate_stratum_pvals(np.array([10000.0]), m)
            self.assertAlmostEqual(pv[0], m["p_floor"], places=15)
            self.assertGreater(pv[0], 1e-20)

    def test_gpd_ecdf_fallback_and_e2_untestable(self):
        m_bad = fit_gpd_tail_model(np.zeros(200), np.full(200, 50.0), seed=7)
        self.assertTrue(m_bad["use_ecdf_fallback"])
        self.assertAlmostEqual(m_bad["p_floor"], 1.0 / 201.0, places=10)
        self.assertTrue(is_untestable_stratum(m_tests=10**9, p_floor=1e-6, q_target=0.01, max_rank=1))
        self.assertFalse(is_untestable_stratum(m_tests=100, p_floor=1e-6, q_target=0.01, max_rank=1))

    def test_mismatched_topology_and_span_cov_short(self):
        rng = np.random.default_rng(11)
        m_easy = fit_gpd_tail_model(rng.exponential(2.0, 1000), rng.exponential(2.0, 1000), seed=1)
        m_hard = fit_gpd_tail_model(rng.exponential(10.0, 1000), rng.exponential(10.0, 1000), seed=2)
        models = {"0TM": m_easy, "4TM": m_hard}
        df = pd.DataFrame([
            {"query": "q1", "target": "t1", "qlen": 100, "tlen": 200, "qstart": 11, "qend": 80,
             "tstart": 1, "tend": 70, "alnlen": 95, "bits": 30.0, "evalue": 1e-6,
             "q_stratum": "0TM", "t_stratum": "0TM", "tm_aln_frac_max": 0.0},
            {"query": "q2", "target": "t2", "qlen": 100, "tlen": 200, "qstart": 1, "qend": 50,
             "tstart": 1, "tend": 50, "alnlen": 65, "bits": 30.0, "evalue": 1e-6,
             "q_stratum": "0TM", "t_stratum": "4TM", "tm_aln_frac_max": 0.7},
        ])
        cal = calibrate_hits_dataframe(df, models=models, n_db=1000, cov_short_thr=0.60, tm_thr=0.50)
        # Span-based cov_short: (80-11+1)/100 = 0.70 (PASS); (50-1+1)/100 = 0.50 (FAIL, even though alnlen=65!)
        self.assertAlmostEqual(cal.loc[0, "cov_short"], 0.70, places=6)
        self.assertAlmostEqual(cal.loc[1, "cov_short"], 0.50, places=6)
        self.assertTrue(bool(cal.loc[0, "pass_cov_short"]))
        self.assertFalse(bool(cal.loc[1, "pass_cov_short"]))
        self.assertEqual(cal.loc[0, "tier"], "Tier-A")
        self.assertEqual(cal.loc[1, "tier"], "Tier-B")
        self.assertGreaterEqual(cal.loc[1, "p_gpd_or_ecdf"], cal.loc[0, "p_gpd_or_ecdf"])

    def test_node_cluster_fpr_ci(self):
        res = node_cluster_fpr_ci(["a", "b", "c", "a"], ["b", "c", "d", "d"], [1, 0, 0, 1], n_boot=200, seed=5)
        self.assertAlmostEqual(res["fpr"], 0.5, places=6)
        self.assertLessEqual(res["ci_lo"], res["fpr"])
        self.assertGreaterEqual(res["ci_hi"], res["fpr"])

    def test_compress_expand_exact_ecdf_equivalence(self):
        rng = np.random.default_rng(19)
        fit_s = rng.integers(0, 40, size=600).astype(np.float64)
        hold_s = rng.integers(0, 40, size=600).astype(np.float64)
        m_full = fit_gpd_tail_model(fit_s, hold_s, seed=19)
        m_comp = {k: v for k, v in m_full.items() if k != "fit_scores_sorted"}
        m_comp["fit_scores_counts"] = compress_fit_scores(m_full["fit_scores_sorted"])
        np.testing.assert_array_equal(expand_fit_scores(m_full), expand_fit_scores(m_comp))
        probes = np.array([-1.0, 0.0, 5.0, 12.0, 25.0, 39.0, 55.0, 200.0])
        for ecdf_flag in (False, True):
            mf = dict(m_full, use_ecdf_fallback=ecdf_flag)
            mc = dict(m_comp, use_ecdf_fallback=ecdf_flag)
            np.testing.assert_array_equal(evaluate_stratum_pvals(probes, mf), evaluate_stratum_pvals(probes, mc))

    def test_vectorized_calibrate_multi_strata(self):
        rng = np.random.default_rng(23)
        models = {
            "0TM": fit_gpd_tail_model(rng.exponential(2.0, 800), rng.exponential(2.0, 800), seed=1),
            "1TM": fit_gpd_tail_model(rng.exponential(5.0, 800), rng.exponential(5.0, 800), seed=2),
            "4TM": fit_gpd_tail_model(rng.exponential(10.0, 800), rng.exponential(10.0, 800), seed=3),
        }
        rows = [
            {"query": "q1", "target": "t1", "qlen": 120, "tlen": 130, "alnlen": 90, "bits": 22.0, "evalue": 1e-4, "q_stratum": "0TM", "t_stratum": "4TM"},
            {"query": "q2", "target": "t2", "qlen": 120, "tlen": 130, "alnlen": 90, "bits": 18.0, "evalue": 1e-3, "q_stratum": "4TM", "t_stratum": "0TM"},
            {"query": "q3", "target": "t3", "qlen": 120, "tlen": 130, "alnlen": 90, "bits": 35.0, "evalue": 1e-5, "q_stratum": "1TM", "t_stratum": "1TM"},
            {"query": "q4", "target": "t4", "qlen": 120, "tlen": 130, "alnlen": 90, "bits": 15.0, "evalue": 1e-2, "q_stratum": "0TM", "t_stratum": "0TM"},
        ]
        df = pd.DataFrame(rows)
        cal = calibrate_hits_dataframe(df, models=models, n_db=1000)
        for i, r in enumerate(rows):
            p_q = float(evaluate_stratum_pvals(np.array([r["bits"]]), models[r["q_stratum"]])[0])
            p_t = float(evaluate_stratum_pvals(np.array([r["bits"]]), models[r["t_stratum"]])[0])
            p_exp = max(p_q, p_t)
            self.assertAlmostEqual(float(cal.loc[i, "p_gpd_or_ecdf"]), p_exp, places=15)
            self.assertAlmostEqual(float(cal.loc[i, "p_cons"]), max(float(cal.loc[i, "p_fs"]), p_exp), places=15)

    def test_pretrained_afdb5layer_bundle(self):
        info = list_pretrained_models()["afdb5layer"]
        if not info["available"]:
            self.skipTest("afdb5layer_fs2_models.json not yet exported in this environment.")
        payload = load_pretrained_models("afdb5layer")
        self.assertEqual(set(payload["models"].keys()), {"0TM", "1TM", "2TM", "Polytopic_ge3TM"})
        with tempfile.TemporaryDirectory() as td:
            in_tsv = Path(td) / "hits.tsv"
            out_tsv = Path(td) / "cal.tsv"
            pd.DataFrame([
                {"query": "q1", "target": "t1", "qlen": 150, "tlen": 160, "qstart": 1, "qend": 120,
                 "tstart": 5, "tend": 124, "alnlen": 120, "bits": 45.0, "evalue": 1e-6,
                 "q_stratum": "0TM", "t_stratum": "Polytopic_ge3TM"},
            ]).to_csv(in_tsv, sep="\t", index=False)
            cli_main([
                "calibrate", "--hits-tsv", str(in_tsv), "--pretrained", "afdb5layer",
                "--n-db", "5776417", "--out-tsv", str(out_tsv),
            ])
            res = pd.read_csv(out_tsv, sep="\t")
            self.assertEqual(len(res), 1)
            self.assertTrue(np.isfinite(float(res.loc[0, "p_cons"])))

    def test_e2e_pretrained_regression_and_domain_warnings(self):
        info = list_pretrained_models()["afdb5layer"]
        if not info["available"]:
            self.skipTest("afdb5layer_fs2_models.json not yet exported in this environment.")
        fixture = Path(__file__).resolve().parent / "fixtures" / "mini_hits_regression.tsv"
        self.assertTrue(fixture.exists(), f"Missing fixture: {fixture}")
        payload = load_pretrained_models("afdb5layer")
        df = pd.read_csv(fixture, sep="\t")
        dom_meta = payload.get("domain_of_applicability", {})
        self.assertEqual(dom_meta.get("length_min"), 45)
        self.assertEqual(dom_meta.get("length_max"), 250)
        cal = calibrate_hits_dataframe(df, models=payload["models"], n_db=309885, domain_metadata=None)
        self.assertEqual(len(cal), 6)
        # Verify exact gap-free shorter-chain span coverage & Tier-A/B assignment
        self.assertAlmostEqual(float(cal.loc[0, "cov_short"]), 96.0 / 120.0, places=6)
        self.assertEqual(cal.loc[3, "tier"], "Tier-B")
        self.assertEqual(cal.loc[0, "tier"], "Tier-A")
        # High-score cross-topology row must honor Polytopic_ge3TM p_floor (never < p_floor!)
        p_floor_poly = float(payload["models"]["Polytopic_ge3TM"]["p_floor"])
        self.assertGreaterEqual(float(cal.loc[5, "p_gpd_or_ecdf"]), p_floor_poly)
        # Domain-of-applicability warnings must fire for >250 aa, Polytopic_ge3TM, and p_cons < 1e-3
        msgs = check_domain_applicability(cal, dom_meta, models=payload["models"], calibrated_p=cal["p_cons"].to_numpy(np.float64))
        joined = "\n".join(msgs)
        self.assertIn("outside the reference length domain", joined)
        self.assertIn("Polytopic_ge3TM", joined)
        self.assertIn("NOT validated for extreme tail extrapolation", joined)


if __name__ == "__main__":
    unittest.main()
