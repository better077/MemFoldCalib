"""Unit tests for MemFoldCalib core calibration functions (SAP v3.1.3 E1/E2 compliant)."""

import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

from memfoldcalib.calibration import (
    bh_fdr,
    calibrate_hits_dataframe,
    compute_tm_overlap_frac,
    evaluate_stratum_pvals,
    fit_gpd_tail_model,
    is_untestable_stratum,
    node_cluster_fpr_ci,
    parse_tmbed_pred,
    pred_to_tm_spans,
    wilson_ci,
)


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


if __name__ == "__main__":
    unittest.main()
