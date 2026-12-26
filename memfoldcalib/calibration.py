"""Core statistical calibration routines for MemFoldCalib v0.2.0 (SAP v3.1.3 aligned)."""

from __future__ import annotations

import json
import math
import warnings
from importlib import resources
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy.stats import genpareto, kstest

PRETRAINED_REGISTRY: dict[str, str] = {
    "afdb5layer": "afdb5layer_fs2_models.json",
}


def compress_fit_scores(scores: np.ndarray | list[float]) -> list[list[float | int]]:
    """Losslessly compress sorted/unsorted numeric scores into [[value, count], ...] pairs."""
    arr = np.asarray(scores, dtype=np.float64)
    arr = arr[np.isfinite(arr)]
    if len(arr) == 0:
        return []
    vals, cnts = np.unique(arr, return_counts=True)
    return [[float(v), int(c)] for v, c in zip(vals, cnts)]


def expand_fit_scores(model: dict[str, Any]) -> np.ndarray:
    """Expand either `fit_scores_sorted` or lossless `fit_scores_counts` into a sorted 1D float64 array."""
    if "fit_scores_sorted" in model:
        return np.sort(np.asarray(model["fit_scores_sorted"], dtype=np.float64))
    if "fit_scores_counts" in model:
        pairs = model["fit_scores_counts"]
        if not pairs:
            return np.array([], dtype=np.float64)
        vals = np.asarray([p[0] for p in pairs], dtype=np.float64)
        cnts = np.asarray([int(p[1]) for p in pairs], dtype=np.int64)
        order = np.argsort(vals)
        return np.repeat(vals[order], cnts[order])
    raise ValueError("Model dict must contain either 'fit_scores_sorted' or 'fit_scores_counts'.")


def list_pretrained_models() -> dict[str, dict[str, Any]]:
    """Inspect bundled pretrained null calibration models available inside memfoldcalib.data."""
    out: dict[str, dict[str, Any]] = {}
    for key, fname in PRETRAINED_REGISTRY.items():
        res = resources.files("memfoldcalib.data").joinpath(fname)
        if res.is_file():
            payload = json.loads(res.read_text(encoding="utf-8"))
            out[key] = {
                "filename": fname,
                "available": True,
                "version": payload.get("version", "unknown"),
                "description": payload.get("description", ""),
                "source_doi": payload.get("preregistration_doi", payload.get("source_doi", "")),
                "transfer_status": payload.get("transfer_status", "unspecified"),
                "domain_of_applicability": payload.get("domain_of_applicability", {}),
                "strata": sorted(payload.get("models", {}).keys()),
                "models": payload.get("models", {}),
            }
        else:
            out[key] = {
                "filename": fname,
                "available": False,
                "version": None,
                "description": "Not bundled in this installation. Run F_02_export_afdb5layer_pretrained_json.py to export.",
                "source_doi": "10.5281/zenodo.25607272",
                "strata": [],
                "models": {},
            }
    return out


def load_pretrained_models(name: str = "afdb5layer") -> dict[str, Any]:
    """Load a bundled pretrained null model JSON payload by registry name."""
    if name not in PRETRAINED_REGISTRY:
        raise ValueError(f"Unknown pretrained model '{name}'. Available keys: {sorted(PRETRAINED_REGISTRY)}")
    fname = PRETRAINED_REGISTRY[name]
    res = resources.files("memfoldcalib.data").joinpath(fname)
    if not res.is_file():
        raise FileNotFoundError(
            f"Pretrained model '{name}' ({fname}) is not bundled in memfoldcalib/data/. "
            "Export it with scripts/F_02_export_afdb5layer_pretrained_json.py and reinstall."
        )
    return json.loads(res.read_text(encoding="utf-8"))


def parse_tmbed_pred(pred_path: Path | str) -> dict[str, tuple[str, str]]:
    """Parse 3-line tmbed prediction file (>id, SEQ, PRED)."""
    lines = [
        ln.strip()
        for ln in Path(pred_path).read_text(encoding="utf-8", errors="replace").splitlines()
        if ln.strip()
    ]
    out: dict[str, tuple[str, str]] = {}
    i = 0
    while i < len(lines):
        if lines[i].startswith(">"):
            rid = lines[i][1:].split()[0]
            if i + 2 >= len(lines):
                raise ValueError(f"Truncated tmbed record at header {rid}")
            seq, pred = lines[i + 1], lines[i + 2]
            if len(seq) != len(pred):
                raise ValueError(f"Sequence/prediction length mismatch for {rid}: {len(seq)} vs {len(pred)}")
            out[rid] = (seq, pred)
            i += 3
        else:
            i += 1
    return out


def pred_to_tm_spans(pred: str) -> list[tuple[int, int]]:
    """Extract 1-indexed inclusive contiguous TM spans (H/h/B/b) from tmbed string."""
    spans: list[tuple[int, int]] = []
    start: int | None = None
    for idx, ch in enumerate(pred, 1):
        if ch in ("H", "h", "B", "b") and start is None:
            start = idx
        elif ch not in ("H", "h", "B", "b") and start is not None:
            spans.append((start, idx - 1))
            start = None
    if start is not None:
        spans.append((start, len(pred)))
    return spans


def compute_tm_overlap_frac(start: int, end: int, spans: list[tuple[int, int]]) -> float:
    """Fraction of 1-indexed inclusive alignment interval [start, end] overlapping TM spans."""
    if end < start or not spans:
        return 0.0
    ov = 0
    for s, e in spans:
        lo, hi = max(start, s), min(end, e)
        if hi >= lo:
            ov += hi - lo + 1
    return ov / max(end - start + 1, 1)


def bh_fdr(pvals: np.ndarray | list[float]) -> np.ndarray:
    """Monotonic Benjamini-Hochberg FDR q-values."""
    p = np.clip(np.asarray(pvals, dtype=np.float64), 0.0, 1.0)
    m = len(p)
    if m == 0:
        return np.array([], dtype=np.float64)
    order = np.argsort(p)
    q_ord = p[order] * m / np.arange(1, m + 1, dtype=np.float64)
    q_ord = np.clip(np.minimum.accumulate(q_ord[::-1])[::-1], 0.0, 1.0)
    q = np.empty(m, dtype=np.float64)
    q[order] = q_ord
    return q


def wilson_ci(k: int, n: int, z: float = 1.959963984540054) -> tuple[float, float, float]:
    """95% Wilson score confidence interval for binomial proportion k / n."""
    if n <= 0:
        return float("nan"), float("nan"), float("nan")
    p = k / n
    denom = 1.0 + (z * z) / n
    center = (p + (z * z) / (2.0 * n)) / denom
    half = (z * math.sqrt((p * (1.0 - p) + (z * z) / (4.0 * n)) / n)) / denom
    return p, max(0.0, center - half), min(1.0, center + half)


def is_untestable_stratum(m_tests: int, p_floor: float, q_target: float, max_rank: int = 1) -> bool:
    """SAP v3.1.3 E2: True if even the strongest possible p_floor cannot pass BH at q_target."""
    if m_tests <= 0 or max_rank <= 0:
        return True
    return bool((float(m_tests) * float(p_floor) / float(max_rank)) > float(q_target))


def ecdf_pvals(scores: np.ndarray, fit_sorted: np.ndarray) -> np.ndarray:
    """Conservative upper-tail empirical p-values: (n_ge + 1) / (n_fit + 1)."""
    s = np.asarray(scores, dtype=np.float64)
    n_fit = len(fit_sorted)
    if n_fit == 0:
        return np.ones(len(s), dtype=np.float64)
    idx = np.searchsorted(fit_sorted, s, side="left")
    return np.clip((n_fit - idx + 1.0) / (n_fit + 1.0), 1.0e-300, 1.0)


def fit_gpd_tail_model(
    fit_scores: np.ndarray,
    holdout_scores: np.ndarray,
    tail_quantiles: tuple[float, ...] = (0.98, 0.95, 0.90),
    min_exc_fit: int = 30,
    n_ks_jitter: int = 200,
    ks_alpha: float = 0.05,
    ratio_bounds: tuple[float, float] = (0.33, 3.0),
    seed: int = 42,
) -> dict[str, Any]:
    """Fit upper-tail GPD with SAP v3.1.3 E1/E2 constraints.

    E1: If MLE gives c_shape < 0, refit exponential tail (c_shape = 0, scale_exp = mean(exc_fit)).
        Enforce p_floor = tail_frac * exp(-(s_max_decoy - u) / scale_exp) * 1e-3 (no 1e-300 floor!).
    E2: Expose p_floor cleanly so ECDF-fallback strata (p_floor = 1/(n_fit+1)) can be flagged untestable.
    """
    s_fit = np.asarray(fit_scores, dtype=np.float64)
    s_hold = np.asarray(holdout_scores, dtype=np.float64)
    s_fit = s_fit[np.isfinite(s_fit)]
    s_hold = s_hold[np.isfinite(s_hold)]
    if len(s_fit) < 50 or len(s_hold) < 50:
        raise ValueError(f"Insufficient decoy pairs to fit GPD: n_fit={len(s_fit)}, n_hold={len(s_hold)}")

    s_fit_sorted = np.sort(s_fit)
    s_max_decoy = float(s_fit_sorted[-1])
    min_emp_p = float(1.0 / (len(s_fit) + 1.0))

    tail_q_used: float | None = None
    u = float(np.quantile(s_fit, tail_quantiles[-1]))
    exc_fit = np.array([], dtype=np.float64)
    for q_try in tail_quantiles:
        u_try = float(np.quantile(s_fit, q_try))
        ef = s_fit[s_fit > u_try] - u_try
        if len(ef) >= min_exc_fit:
            tail_q_used, u, exc_fit = q_try, u_try, ef
            break
    if tail_q_used is None:
        tail_q_used = tail_quantiles[-1]
        u = float(np.quantile(s_fit, tail_q_used)) - 0.5
        exc_fit = s_fit[s_fit > u] - u

    if len(exc_fit) < 10:
        return {
            "n_fit": int(len(s_fit)),
            "n_hold": int(len(s_hold)),
            "tail_q_used": float(tail_q_used),
            "u": float(u),
            "s_max_decoy": s_max_decoy,
            "tail_frac": float(len(exc_fit) / len(s_fit)),
            "c_shape_raw": float("nan"),
            "c_shape": float("nan"),
            "scale": float("nan"),
            "scale_exp": float("nan"),
            "refit_exponential_e1": False,
            "ks_stat_med": float("nan"),
            "ks_p_med": float("nan"),
            "emp_1e2": float("nan"),
            "ratio_1e2": float("nan"),
            "gpd_pass": False,
            "use_ecdf_fallback": True,
            "min_emp_p": min_emp_p,
            "p_floor": min_emp_p,
            "fit_scores_sorted": s_fit_sorted.tolist(),
        }

    tail_frac = float(len(exc_fit) / len(s_fit))
    c_raw, _, scale_raw = genpareto.fit(exc_fit, floc=0.0)
    scale_exp = float(np.mean(exc_fit))
    if scale_exp <= 0.0:
        scale_exp = 1.0e-6

    # E1: Refit exponential tail (c_shape = 0) whenever c_shape < 0
    if c_raw < 0.0:
        c_used = 0.0
        scale_used = scale_exp
        refit_exp = True
    else:
        c_used = float(c_raw)
        scale_used = float(scale_raw)
        refit_exp = False

    # E1 exact p_floor using exponential scale anchored at s_max_decoy
    exponent = -max(0.0, s_max_decoy - u) / scale_exp
    p_floor_gpd = float(max(tail_frac * math.exp(max(exponent, -700.0)) * 1.0e-3, 1.0e-300))

    # 200x U(-0.5, 0.5) jittered discrete-aware KS test on holdout exceedances
    rng = np.random.default_rng(seed)
    exc_hold = s_hold[s_hold > u] - u
    ks_stats: list[float] = []
    ks_ps: list[float] = []
    if len(exc_hold) >= 10:
        for _ in range(n_ks_jitter):
            jh = exc_hold + rng.uniform(-0.5, 0.5, size=len(exc_hold))
            jh = jh[jh > 0.0]
            if len(jh) >= 8:
                st, pv = kstest(jh, "genpareto", args=(c_used, 0.0, scale_used))
                ks_stats.append(float(st))
                ks_ps.append(float(pv))
    ks_stat_med = float(np.median(ks_stats)) if ks_stats else float("nan")
    ks_p_med = float(np.median(ks_ps)) if ks_ps else float("nan")

    # Exceedance check at nominal p = 1e-2
    q_tail = 1.0 - 0.01 / max(tail_frac, 1.0e-12)
    if q_tail <= 0.0:
        thr_1e2 = u
    else:
        thr_1e2 = float(u + genpareto.ppf(min(q_tail, 1.0 - 1.0e-12), c_used, loc=0.0, scale=scale_used))
    emp_1e2 = float(np.mean(s_hold >= thr_1e2))
    ratio_1e2 = emp_1e2 / 0.01

    gpd_pass = bool(
        np.isfinite(ks_p_med)
        and ks_p_med >= ks_alpha
        and ratio_bounds[0] <= ratio_1e2 <= ratio_bounds[1]
    )
    use_ecdf = not gpd_pass
    p_floor_eff = min_emp_p if use_ecdf else p_floor_gpd

    return {
        "n_fit": int(len(s_fit)),
        "n_hold": int(len(s_hold)),
        "tail_q_used": float(tail_q_used),
        "u": float(u),
        "s_max_decoy": s_max_decoy,
        "tail_frac": tail_frac,
        "c_shape_raw": float(c_raw),
        "c_shape": c_used,
        "scale": scale_used,
        "scale_exp": scale_exp,
        "refit_exponential_e1": refit_exp,
        "ks_stat_med": ks_stat_med,
        "ks_p_med": ks_p_med,
        "emp_1e2": emp_1e2,
        "ratio_1e2": ratio_1e2,
        "gpd_pass": gpd_pass,
        "use_ecdf_fallback": use_ecdf,
        "min_emp_p": min_emp_p,
        "p_floor": p_floor_eff,
        "fit_scores_sorted": s_fit_sorted.tolist(),
    }


def evaluate_stratum_pvals(scores: np.ndarray, model: dict[str, Any]) -> np.ndarray:
    """Compute conservative upper-tail p-values enforcing E1 p_floor."""
    s = np.asarray(scores, dtype=np.float64)
    fit_sorted = expand_fit_scores(model)
    if model.get("use_ecdf_fallback", True):
        return ecdf_pvals(s, fit_sorted)
    u = float(model["u"])
    tail_frac = float(model["tail_frac"])
    c_shape = float(model["c_shape"])
    scale = float(model["scale"])
    p_floor = float(model["p_floor"])
    out = np.ones(len(s), dtype=np.float64)
    above = s > u
    if np.any(above):
        sf = genpareto.sf(s[above] - u, c_shape, loc=0.0, scale=scale)
        out[above] = np.clip(tail_frac * sf, p_floor, 1.0)
    if np.any(~above):
        out[~above] = np.maximum(ecdf_pvals(s[~above], fit_sorted), p_floor)
    return out


def node_cluster_fpr_ci(
    id1: np.ndarray | list[str],
    id2: np.ndarray | list[str],
    hits: np.ndarray | list[int],
    n_boot: int = 1000,
    seed: int = 42,
) -> dict[str, float]:
    """Protein-node cluster bootstrap 95% CI for empirical FPR/TPR (avoids pair pseudoreplication)."""
    a = np.asarray(id1)
    b = np.asarray(id2)
    h = np.asarray(hits, dtype=np.float64)
    if len(h) == 0:
        return {"fpr": float("nan"), "ci_lo": float("nan"), "ci_hi": float("nan")}
    nodes = sorted(set(a.tolist()).union(set(b.tolist())))
    nmap = {n: i for i, n in enumerate(nodes)}
    ia = np.array([nmap[x] for x in a], dtype=np.int32)
    ib = np.array([nmap[x] for x in b], dtype=np.int32)
    n_nodes = len(nodes)
    rng = np.random.default_rng(seed)
    boots: list[float] = []
    for _ in range(n_boot):
        w = np.bincount(rng.integers(0, n_nodes, size=n_nodes), minlength=n_nodes)
        ew = w[ia] * w[ib]
        tot = float(ew.sum())
        if tot > 0.0:
            boots.append(float(np.sum(ew * h) / tot))
    return {
        "fpr": float(np.mean(h)),
        "ci_lo": float(np.quantile(boots, 0.025)) if boots else float("nan"),
        "ci_hi": float(np.quantile(boots, 0.975)) if boots else float("nan"),
    }


def check_domain_applicability(
    df: pd.DataFrame,
    domain_metadata: dict[str, Any] | None,
    models: dict[str, dict[str, Any]] | None = None,
    calibrated_p: np.ndarray | None = None,
) -> list[str]:
    """Check whether input hits fall inside a reference null model's documented domain of applicability."""
    if not domain_metadata:
        return []
    msgs: list[str] = []
    lmin = int(domain_metadata.get("length_min", 45))
    lmax = int(domain_metadata.get("length_max", 250))
    if {"qlen", "tlen"}.issubset(df.columns) and len(df) > 0:
        ql = df["qlen"].to_numpy(np.float64)
        tl = df["tlen"].to_numpy(np.float64)
        ood = (ql < lmin) | (ql > lmax) | (tl < lmin) | (tl > lmax)
        if np.any(ood):
            msgs.append(
                f"[MemFoldCalib WARNING] {int(ood.sum())}/{len(df)} row(s) fall outside the reference "
                f"length domain [{lmin}, {lmax}] aa; tail extrapolation may severely inflate FPR."
            )
    poly_def = str(domain_metadata.get("polytopic_fit_definition", ""))
    if poly_def and {"q_stratum", "t_stratum"}.issubset(df.columns):
        has_p3 = (
            (df["q_stratum"].astype(str) == "Polytopic_ge3TM").any()
            or (df["t_stratum"].astype(str) == "Polytopic_ge3TM").any()
        )
        if has_p3 and ">=4-TM" in poly_def:
            msgs.append(
                "[MemFoldCalib WARNING] Input contains 'Polytopic_ge3TM' mapped onto a cellular "
                ">=4-TM reference fit (no 45-95 aa bin; small fit pool); treat tail p-values as exploratory."
            )
    valid_min = float(domain_metadata.get("valid_alpha_min", 1e-3))
    if calibrated_p is not None and len(calibrated_p) > 0:
        below = np.asarray(calibrated_p, dtype=np.float64) < valid_min
        if np.any(below):
            msgs.append(
                f"[MemFoldCalib WARNING] {int(below.sum())}/{len(calibrated_p)} row(s) have p_cons < "
                f"{valid_min:.1e}. This exploratory reference null was NOT validated for extreme tail "
                f"extrapolation below alpha={valid_min:.1e} or below stratum p_floor."
            )
    if models:
        fb_strata = [k for k, v in models.items() if v.get("use_ecdf_fallback", False)]
        if fb_strata:
            msgs.append(
                f"[MemFoldCalib INFO] ECDF-fallback strata (bounded at p_floor=1/(n_fit+1)): {sorted(fb_strata)}."
            )
    return msgs


def calibrate_hits_dataframe(
    df: pd.DataFrame,
    models: dict[str, dict[str, Any]],
    n_db: int,
    cov_short_thr: float = 0.60,
    tm_thr: float = 0.50,
    tier_a_q: float = 0.01,
    tier_b_q: float = 0.001,
    domain_metadata: dict[str, Any] | None = None,
) -> pd.DataFrame:
    """Apply E1/E2 conservative dual p-value calibration, aligned-span cov_short, Tier-A/B, and BH-FDR.

    Required columns: query, target, qlen, tlen, alnlen, bits, evalue, q_stratum, t_stratum
    Optional columns: qstart, qend, tstart, tend (for gap-free shorter-chain span coverage),
                      tm_aln_frac_max (defaults to 0.0 -> Tier-A if absent)
    """
    out = df.copy()
    ql = out["qlen"].to_numpy(np.float64)
    tl = out["tlen"].to_numpy(np.float64)
    if {"qstart", "qend", "tstart", "tend"}.issubset(out.columns):
        qspan = np.maximum(0.0, out["qend"].to_numpy(np.float64) - out["qstart"].to_numpy(np.float64) + 1.0)
        tspan = np.maximum(0.0, out["tend"].to_numpy(np.float64) - out["tstart"].to_numpy(np.float64) + 1.0)
        out["cov_short"] = np.where(ql <= tl, qspan / np.maximum(ql, 1.0), tspan / np.maximum(tl, 1.0))
    else:
        lmin = np.minimum(ql, tl)
        out["cov_short"] = out["alnlen"].to_numpy(np.float64) / np.maximum(lmin, 1.0)

    out["p_fs"] = np.clip(out["evalue"].to_numpy(np.float64) / float(max(n_db, 1)), 1.0e-300, 1.0)

    # Conservative mismatched-topology handling (SAP v3.1.3 R2): max(p_q_stratum, p_t_stratum)
    # Vectorized across unique (q_stratum, t_stratum) pairs for million-row scalability
    bits = out["bits"].to_numpy(np.float64)
    p_null = np.ones(len(out), dtype=np.float64)
    q_arr = out["q_stratum"].astype(str).to_numpy()
    t_arr = out["t_stratum"].astype(str).to_numpy()
    pair_df = pd.DataFrame({"q": q_arr, "t": t_arr})
    for (qs, ts), idx_obj in pair_df.groupby(["q", "t"], sort=False).groups.items():
        idxs = np.asarray(idx_obj, dtype=np.int64)
        cands = []
        if qs in models:
            cands.append(evaluate_stratum_pvals(bits[idxs], models[qs]))
        if ts in models and ts != qs:
            cands.append(evaluate_stratum_pvals(bits[idxs], models[ts]))
        if cands:
            p_null[idxs] = np.maximum.reduce(cands)
        else:
            p_null[idxs] = 1.0

    out["p_gpd_or_ecdf"] = p_null
    out["p_cons"] = np.maximum(out["p_fs"].to_numpy(np.float64), p_null)
    out["q_bh"] = bh_fdr(out["p_cons"].to_numpy(np.float64))

    if "tm_aln_frac_max" in out.columns:
        tm_v = out["tm_aln_frac_max"].fillna(0.0).to_numpy(np.float64)
    else:
        tm_v = np.zeros(len(out), dtype=np.float64)
    out["tier"] = np.where(tm_v >= tm_thr, "Tier-B", "Tier-A")
    q_thr = np.where(out["tier"] == "Tier-B", tier_b_q, tier_a_q)
    out["pass_cov_short"] = out["cov_short"] >= cov_short_thr
    out["pass_fdr"] = out["q_bh"] <= q_thr
    out["pass_gate"] = out["pass_cov_short"] & out["pass_fdr"]
    if domain_metadata:
        for msg in check_domain_applicability(out, domain_metadata, models=models, calibrated_p=out["p_cons"].to_numpy(np.float64)):
            warnings.warn(msg, UserWarning, stacklevel=2)
    return out
