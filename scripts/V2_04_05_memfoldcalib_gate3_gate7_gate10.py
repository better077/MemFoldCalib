#!/usr/bin/env python3
"""
V2_04_05_memfoldcalib_gate3_gate7_gate10.py
SAP v3.1.3 Confirmatory BFVD v3 Execution Stage 2 (Gates 3, 6, 7, 10; E1, E2, E5, E8, E9).

Uses frozen Stage 1 outputs from V2_04_04 (16.34M directed Dual-Realm decoy pairs,
306 directed viral spike-in pairs, 23.73M dsRNA query alignments) and `MemFoldCalib v0.1.1`:
  [1/6] Dual-Realm E1/E2 GPD calibration + Holdout FPR inflation audit vs native E/N_db
        & Community Baseline (nr30 & full 5.78M BFVD v3 scale), with node-cluster 95% CIs.
  [2/6] Gate 3 MSA depth covariate audit (`basemsa` & `loganmsa` quartiles).
  [3/6] Offline RTX A4000 GPU `tmbed` on all 686 dsRNA + 63 viral spike-in queries (E8).
  [4/6] Exact two-pass Gate 3 + Gate 6 calibration on 23.73M dsRNA hits (exact m=686*(N-1)),
        target GPU `tmbed` on Pass-1 candidates, R2 conservative max(p_q, p_t), exact real p*.
  [5/6] Gate 7 (E5) + Gate 10: Viral spike-in recall at REAL BH boundary p* vs Community
        Baseline (nr30 & 5.78M BFVD v3 scale) across real / 1.0% / 0.1% prevalences.
  [6/6] Print publication summary tables & write V2_04_05_SHA256.tsv.
"""

import csv
import gzip
import hashlib
import json
import os
import re
import shutil
import subprocess
from pathlib import Path

import numpy as np
import pandas as pd

from memfoldcalib.calibration import (
    compute_tm_overlap_frac,
    fit_gpd_tail_model,
    is_untestable_stratum,
    node_cluster_fpr_ci,
    parse_tmbed_pred,
    pred_to_tm_spans,
)

# ----------------------------- PATHS & CONSTANTS -----------------------------
NEW_ROOT = Path("/data/em_bioinfo/duplornaviricota_cross_order")
BFVD_DIR = Path("/data/em_bioinfo/databases/bfvd/unpacked/bfvd_foldseekdb")
BFVD_DB = BFVD_DIR / "bfvd"
META_TSV = Path("/data/em_bioinfo/databases/bfvd/unpacked/bfvd_v3_metadata.tsv")
HF_CACHE = Path("/data/em_bioinfo/struct_evo_env/cache/huggingface")

OUT_ROOT = NEW_ROOT / "v2_04_bfvd_preregistered"
PREP_DIR = OUT_ROOT / "prep"
RUN_DIR = OUT_ROOT / "confirmatory_run"
RES_DIR = OUT_ROOT / "stage2_calibration_results"

CONF_TSV = PREP_DIR / "V2_04_confirmatory_99pct_nr30.tsv"
QUERY_CSV = PREP_DIR / "V2_04_query_manifest.csv"
SPIKE_CSV = PREP_DIR / "V2_04_spikein_viral_manifest.csv"
SPIKE_PAIRS_CSV = PREP_DIR / "V2_04_spikein_viral_pairs.csv"

DECOY_MAN_CSV = RUN_DIR / "decoy_pool_manifest.csv"
DECOY_DEN_CSV = RUN_DIR / "decoy_stratum_denominators.csv"
DECOY_HITS_GZ = RUN_DIR / "hits_decoys_dual_realm.tsv.gz"
SPIKE_HITS_GZ = RUN_DIR / "hits_spikein_viral.tsv.gz"
DSRNA_HITS_GZ = RUN_DIR / "hits_dsrna_queries.tsv.gz"
TAX_LIN_TSV = RUN_DIR / "taxid_lineages.tsv"

N_BFVD_V3 = 5776417
COV_SHORT_THR = 0.60
PRIMARY_TM_THR = 0.50
SENS_TM_THR = 0.70
TIER_A_Q = 0.01
TIER_B_Q = 0.001
BASE_E_THR = 1e-3
BASE_COV_THR = 0.50
BASE_PROB_THR = 0.50

TM_CLASSES = ("0TM", "1TM", "2TM", "Polytopic_ge3TM")
LEN_BINS = ("Bin1_le95", "Bin2_96_155", "Bin3_156_250", "Bin4_gt250")
TRACKS = ("Track1_CrossRealm", "Track2_WithinRealm_CrossFamily")
ALPHA_LEVELS = (1e-2, 1e-3, 1e-4, 1e-5)

MAX_CAND_TARGETS_TMBED = 20000
CHUNK_SIZE = 1_000_000
TMBED_BIN = shutil.which("tmbed") or "tmbed"
COLS_12 = ["query", "target", "qstart", "qend", "qlen", "tstart", "tend", "tlen", "alnlen", "bits", "evalue", "prob"]
DECOY_COLS = COLS_12 + ["split", "track", "q_realm", "t_realm", "q_family", "t_family", "q_stratum", "t_stratum"]


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 22), b""):
            h.update(chunk)
    return h.hexdigest()


def assign_len_bin(length: int) -> str:
    if length <= 95:
        return "Bin1_le95"
    if length <= 155:
        return "Bin2_96_155"
    if length <= 250:
        return "Bin3_156_250"
    return "Bin4_gt250"


def assign_tm_class(n_tmh: int) -> str:
    if n_tmh <= 0:
        return "0TM"
    if n_tmh == 1:
        return "1TM"
    if n_tmh == 2:
        return "2TM"
    return "Polytopic_ge3TM"


def bh_fdr_sparse(p_obs: np.ndarray, m_total: int) -> np.ndarray:
    """Exact Benjamini-Hochberg q-values when only observed p <= cutoff rows are supplied."""
    p = np.clip(np.asarray(p_obs, dtype=np.float64), 0.0, 1.0)
    n = len(p)
    if n == 0 or m_total <= 0:
        return np.array([], dtype=np.float64)
    order = np.argsort(p)
    ranks = np.arange(1, n + 1, dtype=np.float64)
    q_ord = np.clip(p[order] * float(m_total) / ranks, 0.0, 1.0)
    q_ord = np.minimum.accumulate(q_ord[::-1])[::-1]
    q = np.empty(n, dtype=np.float64)
    q[order] = q_ord
    return q


def bh_p_star(p_obs: np.ndarray, m_total: int, q_thr: float) -> float:
    """Largest p-value passing exact BH-FDR at q_thr over m_total tests."""
    p = np.asarray(p_obs, dtype=np.float64)
    if len(p) == 0:
        return 0.0
    q = bh_fdr_sparse(p, m_total)
    ok = q <= q_thr
    return float(np.max(p[ok])) if np.any(ok) else 0.0


def bh_p_star_scaled_null(p_pos: np.ndarray, p_neg_obs: np.ndarray, neg_scale: float, n_neg_total: int, q_thr: float) -> float:
    """Exact BH acceptance boundary when negatives are scaled by `neg_scale` (zeros included in m_eff)."""
    n_p = len(p_pos)
    m_eff = float(n_p) + float(n_neg_total) * float(neg_scale)
    vals = np.concatenate([np.clip(p_pos, 0.0, 1.0), np.clip(p_neg_obs, 0.0, 1.0)])
    wts = np.concatenate([np.ones(n_p, dtype=np.float64), np.full(len(p_neg_obs), float(neg_scale), dtype=np.float64)])
    order = np.argsort(vals)
    cum_w = np.cumsum(wts[order])
    q_ord = np.clip(vals[order] * m_eff / cum_w, 0.0, 1.0)
    q_ord = np.minimum.accumulate(q_ord[::-1])[::-1]
    ok = q_ord <= q_thr
    return float(np.max(vals[order][ok])) if np.any(ok) else 0.0


def compact_fit_gpd(pos_fit: np.ndarray, n_fit_total: int, pos_hold: np.ndarray, n_hold_total: int, seed: int = 42) -> dict:
    """Call MemFoldCalib fit_gpd_tail_model with exact analytical zero-padding, then strip zeros for speed/RAM."""
    pf = np.asarray(pos_fit, dtype=np.float64)
    ph = np.asarray(pos_hold, dtype=np.float64)
    pf = pf[np.isfinite(pf) & (pf > 0.0)]
    ph = ph[np.isfinite(ph) & (ph > 0.0)]
    nz_fit = max(0, int(n_fit_total) - len(pf))
    nz_hold = max(0, int(n_hold_total) - len(ph))
    s_fit = np.concatenate([pf, np.zeros(nz_fit, dtype=np.float64)]) if nz_fit > 0 else pf
    s_hold = np.concatenate([ph, np.zeros(nz_hold, dtype=np.float64)]) if nz_hold > 0 else ph

    mdl = fit_gpd_tail_model(
        s_fit, s_hold,
        tail_quantiles=(0.98, 0.95, 0.90),
        min_exc_fit=30,
        n_ks_jitter=200,
        ks_alpha=0.05,
        ratio_bounds=(0.33, 3.0),
        seed=seed,
    )
    # Replace giant zero-padded list with compact non-zero sorted array + n_fit_total
    mdl.pop("fit_scores_sorted", None)
    mdl["pos_fit_sorted"] = np.sort(pf)
    mdl["n_fit_total"] = int(n_fit_total)
    mdl["n_hold_total"] = int(n_hold_total)
    mdl["n_hits_fit"] = int(len(pf))
    mdl["n_hits_hold"] = int(len(ph))
    return mdl


def eval_model_fast(scores: np.ndarray, mdl: dict) -> np.ndarray:
    """Exact bit-for-bit equivalent of MemFoldCalib evaluate_stratum_pvals using compact non-zero tail."""
    from scipy.stats import genpareto
    s = np.asarray(scores, dtype=np.float64)
    if len(s) == 0:
        return np.array([], dtype=np.float64)
    pos_sorted = mdl["pos_fit_sorted"]
    n_fit = int(mdl["n_fit_total"])
    n_pos = len(pos_sorted)

    def _ecdf(vals: np.ndarray) -> np.ndarray:
        idx = np.searchsorted(pos_sorted, vals, side="left")
        n_ge = np.where(vals <= 0.0, float(n_fit), (n_pos - idx).astype(np.float64))
        return np.clip((n_ge + 1.0) / (float(n_fit) + 1.0), 1e-300, 1.0)

    if mdl.get("use_ecdf_fallback", True):
        return _ecdf(s)
    u = float(mdl["u"])
    tail_frac = float(mdl["tail_frac"])
    c_shape = float(mdl["c_shape"])
    scale = float(mdl["scale"])
    p_floor = float(mdl["p_floor"])
    out = np.ones(len(s), dtype=np.float64)
    above = s > u
    if np.any(above):
        sf = genpareto.sf(s[above] - u, c_shape, loc=0.0, scale=scale)
        out[above] = np.clip(tail_frac * sf, p_floor, 1.0)
    if np.any(~above):
        out[~above] = np.maximum(_ecdf(s[~above]), p_floor)
    return out


def get_model(models: dict, track: str, tm_cls: str, len_bin: str) -> dict:
    diag_key = (track, f"{tm_cls}__{len_bin}")
    if diag_key in models:
        return models[diag_key]
    return models[(track, tm_cls)]


def eval_by_stratum(bits: np.ndarray, tm_arr: np.ndarray, lb_arr: np.ndarray, models: dict, track: str) -> np.ndarray:
    """Vectorized evaluation grouped by (tm_class, len_bin)."""
    out = np.ones(len(bits), dtype=np.float64)
    if len(bits) == 0:
        return out
    keys = tm_arr + "__" + lb_arr
    for uk in pd.unique(keys):
        mask = (keys == uk)
        tc, lb = uk.split("__", 1)
        mdl = get_model(models, track, tc, lb)
        out[mask] = eval_model_fast(bits[mask], mdl)
    return out


def compute_span_cov_short(qstart, qend, qlen, tstart, tend, tlen) -> np.ndarray:
    qs, qe, ql = np.asarray(qstart, np.float64), np.asarray(qend, np.float64), np.asarray(qlen, np.float64)
    ts, te, tl = np.asarray(tstart, np.float64), np.asarray(tend, np.float64), np.asarray(tlen, np.float64)
    qspan = np.maximum(0.0, qe - qs + 1.0)
    tspan = np.maximum(0.0, te - ts + 1.0)
    return np.where(ql <= tl, qspan / np.maximum(ql, 1.0), tspan / np.maximum(tl, 1.0))


def run_gpu_tmbed_for_accs(accs: list[str], pred_path: Path, acc_to_key: dict[str, str], label: str) -> dict[str, tuple[str, list[tuple[int, int]]]]:
    """Extract full-length AA sequences directly from BFVD and run offline RTX A4000 GPU tmbed."""
    uniq_accs = sorted(set(accs))
    fa_path = pred_path.with_suffix(".fasta")
    if not (pred_path.exists() and pred_path.stat().st_size > 100):
        print(f"  [E8 tmbed] Extracting {len(uniq_accs):,} full-length AA sequences ({label})...")
        keys = [acc_to_key[a] for a in uniq_accs if a in acc_to_key]
        want = set(keys)
        key_to_acc = {acc_to_key[a]: a for a in uniq_accs if a in acc_to_key}
        offsets = {}
        with Path(str(BFVD_DB) + ".index").open("r", encoding="utf-8") as fh:
            for line in fh:
                ps = line.rstrip("\r\n").split("\t")
                if len(ps) >= 3 and ps[0] in want:
                    offsets[ps[0]] = (int(ps[1]), int(ps[2]))
        n_w = 0
        with BFVD_DB.open("rb") as fdat, fa_path.open("w", encoding="utf-8") as fout:
            for k in keys:
                if k not in offsets:
                    continue
                off, ln = offsets[k]
                fdat.seek(off)
                raw = fdat.read(ln).rstrip(b"\x00\r\n ").decode("ascii", errors="ignore").upper()
                clean = re.sub(r"[^ACDEFGHIKLMNPQRSTVWYX]", "", raw)
                if clean:
                    fout.write(f">{key_to_acc[k]}\n{clean}\n")
                    n_w += 1
        print(f"  [E8 tmbed] Running RTX A4000 GPU tmbed (--batch-size 500 --no-cpu-fallback) on {n_w:,} proteins...")
        env = os.environ.copy()
        if HF_CACHE.exists():
            env["HF_HOME"] = str(HF_CACHE)
        env["HF_HUB_OFFLINE"] = "1"
        env["TRANSFORMERS_OFFLINE"] = "1"
        env["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"
        subprocess.run([
            TMBED_BIN, "predict", "-f", str(fa_path), "-p", str(pred_path),
            "--use-gpu", "--no-cpu-fallback", "--batch-size", "500"
        ], env=env, check=True)
    else:
        print(f"  [E8 tmbed] Reusing cached predictions: {pred_path.name}")

    raw = parse_tmbed_pred(pred_path)
    out = {}
    for acc, (_, pred) in raw.items():
        spans = pred_to_tm_spans(pred)
        out[acc] = (assign_tm_class(len(spans)), spans)
    return out


def load_metadata_subset(want_accs: set[str]) -> dict[str, dict]:
    meta = {}
    if not want_accs:
        return meta
    with META_TSV.open("r", encoding="utf-8", errors="replace") as fh:
        rdr = csv.DictReader(fh, delimiter="\t")
        for r in rdr:
            acc = (r.get("accession") or "").strip()
            if acc in want_accs:
                meta[acc] = {
                    "protein_name": r.get("protein_name", ""),
                    "length": int(float(r["length"])) if r.get("length") not in ("", "NA", None) else 0,
                    "plddt": float(r["plddt"]) if r.get("plddt") not in ("", "NA", None) else 0.0,
                    "ptm": r.get("ptm", ""),
                    "model": r.get("model", ""),
                    "basemsa": r.get("basemsa", ""),
                    "loganmsa": r.get("loganmsa", ""),
                    "taxid": r.get("taxid", ""),
                    "taxname": r.get("taxname", ""),
                    "ictv_id": r.get("ictv_id", ""),
                    "ictv_host_category": r.get("ictv_host_category", ""),
                }
    return meta


def main():
    RES_DIR.mkdir(parents=True, exist_ok=True)
    print("=== [0/6] LOADING FROZEN V2.04 STAGE 1 ASSETS (ZERO RE-SEARCH) ===")
    conf_df = pd.read_csv(CONF_TSV, sep="\t")
    conf_hc_accs = set(conf_df[conf_df["is_hc_af2"] == 1]["rep_accession"].astype(str))
    n_target = len(conf_hc_accs)
    scale_v3 = float(N_BFVD_V3) / float(n_target)

    q_df = pd.read_csv(QUERY_CSV)
    dsrna_accs = set(q_df["accession"].astype(str))
    sp_df = pd.read_csv(SPIKE_CSV)
    spike_accs = set(sp_df["accession"].astype(str))
    sp_pairs_df = pd.read_csv(SPIKE_PAIRS_CSV)

    m_dsrna_all = len(dsrna_accs) * (n_target - 1)
    m_spike_all = len(spike_accs) * (n_target - 1)
    print(f"  N_target_conf_HC_nr30 = {n_target:,} | scale_to_BFVD_v3 = {scale_v3:.2f}x")
    print(f"  Exact Gate 4a families: M_dsRNA = {m_dsrna_all:,} | M_spikein = {m_spike_all:,}")

    # Load lookup & taxonomy lineages
    acc_to_key = {}
    key_to_taxid = {}
    with (BFVD_DIR / "bfvd.lookup").open("r", encoding="utf-8", errors="replace") as fh:
        for line in fh:
            ps = line.rstrip("\r\n").split("\t")
            if len(ps) >= 2:
                acc_to_key[ps[1].split()[0]] = ps[0]
    with (BFVD_DIR / "bfvd_mapping").open("r", encoding="utf-8", errors="replace") as fh:
        for line in fh:
            ps = line.rstrip("\r\n").split("\t")
            if len(ps) >= 2:
                key_to_taxid[ps[0]] = ps[1]

    tax_df = pd.read_csv(TAX_LIN_TSV, sep="\t", dtype=str).fillna("")
    tax_map = tax_df.set_index("taxid").to_dict("index")
    duplo_taxids = {t for t, v in tax_map.items() if "duplornaviricota" in v["lineage"].lower()}
    n_non_duplo_targets = sum(
        1 for a in conf_hc_accs
        if key_to_taxid.get(acc_to_key.get(a, ""), "") not in duplo_taxids
    )
    m_dsrna_xphylum = len(dsrna_accs) * n_non_duplo_targets
    print(f"  Non-Duplornaviricota confirmatory targets = {n_non_duplo_targets:,} -> M_dsRNA_xphylum = {m_dsrna_xphylum:,}")

    # [1/6] Dual-Realm E1/E2 GPD Calibration & Holdout Inflation Audit
    print("\n=== [1/6] DUAL-REALM E1/E2 GPD CALIBRATION & HOLDOUT AUDIT (MemFoldCalib v0.1.1) ===")
    den_df = pd.read_csv(DECOY_DEN_CSV)
    decoy_man = pd.read_csv(DECOY_MAN_CSV)

    # Read decoy hits and keep max-bits HSP per directed (query, target)
    dec_df = pd.read_csv(DECOY_HITS_GZ, sep="\t", compression="gzip", header=0, names=DECOY_COLS)
    dec_df["bits"] = pd.to_numeric(dec_df["bits"], errors="coerce")
    dec_df["evalue"] = pd.to_numeric(dec_df["evalue"], errors="coerce")
    dec_df["prob"] = pd.to_numeric(dec_df["prob"], errors="coerce")
    dec_df = dec_df.sort_values("bits", ascending=False).drop_duplicates(subset=["query", "target"], keep="first").reset_index(drop=True)
    dec_df["q_tm"] = dec_df["q_stratum"].str.split("__", n=1).str[0]
    dec_df["q_lb"] = dec_df["q_stratum"].str.split("__", n=1).str[1]
    dec_df["t_tm"] = dec_df["t_stratum"].str.split("__", n=1).str[0]
    dec_df["t_lb"] = dec_df["t_stratum"].str.split("__", n=1).str[1]
    dec_df["cov_short"] = compute_span_cov_short(
        dec_df["qstart"], dec_df["qend"], dec_df["qlen"], dec_df["tstart"], dec_df["tend"], dec_df["tlen"]
    )
    dec_df["p_fs"] = np.clip(dec_df["evalue"].to_numpy(np.float64) / float(n_target), 1e-300, 1.0)
    print(f"  Deduplicated directed Dual-Realm decoy hits: {len(dec_df):,} (Fit={int((dec_df['split']=='Decoy_Fit').sum()):,}, Hold={int((dec_df['split']=='Decoy_Holdout').sum()):,})")

    models: dict[tuple[str, str], dict] = {}
    audit_rows = []
    compact_json_models = {}

    for trk in TRACKS:
        for tc in TM_CLASSES:
            # Exact denominator for marginal tm_class (q_tm == t_tm == tc)
            d_sub = den_df[
                (den_df["track"] == trk)
                & (den_df["q_stratum"].str.startswith(tc + "__"))
                & (den_df["t_stratum"].str.startswith(tc + "__"))
            ]
            n_fit_tot = int(d_sub[d_sub["split"] == "Decoy_Fit"]["n_total_directed_pairs"].sum())
            n_hold_tot = int(d_sub[d_sub["split"] == "Decoy_Holdout"]["n_total_directed_pairs"].sum())
            h_sub = dec_df[(dec_df["track"] == trk) & (dec_df["q_tm"] == tc) & (dec_df["t_tm"] == tc)]
            h_fit = h_sub[h_sub["split"] == "Decoy_Fit"]
            h_hold = h_sub[h_sub["split"] == "Decoy_Holdout"]

            mdl = compact_fit_gpd(h_fit["bits"].to_numpy(), n_fit_tot, h_hold["bits"].to_numpy(), n_hold_tot, seed=42)
            models[(trk, tc)] = mdl

            # Holdout evaluation: Native E/N_db vs Calibrated p_gpd vs Community Baseline
            p_fs_h = h_hold["p_fs"].to_numpy(np.float64)
            p_cal_h = eval_model_fast(h_hold["bits"].to_numpy(np.float64), mdl)
            p_dual_h = np.maximum(p_fs_h, p_cal_h)

            base_nr30 = int(((h_hold["evalue"] < BASE_E_THR) & (h_hold["cov_short"] >= BASE_COV_THR) & (h_hold["prob"] >= BASE_PROB_THR)).sum())
            base_v3 = int(((h_hold["evalue"] * scale_v3 < BASE_E_THR) & (h_hold["cov_short"] >= BASE_COV_THR) & (h_hold["prob"] >= BASE_PROB_THR)).sum())

            row = {
                "track": trk, "stratum": tc, "level": "marginal_tm_class",
                "n_fit_pairs": n_fit_tot, "n_hits_fit": len(h_fit),
                "n_hold_pairs": n_hold_tot, "n_hits_hold": len(h_hold),
                "tail_q": mdl["tail_q_used"], "u_bits": round(mdl["u"], 2),
                "c_raw": round(mdl["c_shape_raw"], 4) if np.isfinite(mdl["c_shape_raw"]) else np.nan,
                "c_used": round(mdl["c_shape"], 4) if np.isfinite(mdl["c_shape"]) else np.nan,
                "refit_exp_E1": int(mdl["refit_exponential_e1"]),
                "scale_used": round(mdl["scale"], 4) if np.isfinite(mdl["scale"]) else np.nan,
                "KS_p_med": round(mdl["ks_p_med"], 4) if np.isfinite(mdl["ks_p_med"]) else np.nan,
                "ratio_1e2_GPD": round(mdl["ratio_1e2"], 3) if np.isfinite(mdl["ratio_1e2"]) else np.nan,
                "GPD_PASS": int(mdl["gpd_pass"]), "ECDF_fallback": int(mdl["use_ecdf_fallback"]),
                "p_floor": mdl["p_floor"],
                "untestable_dsRNA_A": int(is_untestable_stratum(m_dsrna_all, mdl["p_floor"], TIER_A_Q)),
                "untestable_dsRNA_B": int(is_untestable_stratum(m_dsrna_all, mdl["p_floor"], TIER_B_Q)),
                "base_nr30_fpr": base_nr30 / max(n_hold_tot, 1),
                "base_v3_fpr": base_v3 / max(n_hold_tot, 1),
            }
            for al in ALPHA_LEVELS:
                tag = f"{al:.0e}".replace("-0", "-")
                fs_n = int(np.sum(p_fs_h <= al))
                cal_n = int(np.sum(p_dual_h <= al))
                row[f"fs_fpr_{tag}"] = fs_n / max(n_hold_tot, 1)
                row[f"fs_infl_{tag}"] = (fs_n / max(n_hold_tot, 1)) / al
                row[f"cal_fpr_{tag}"] = cal_n / max(n_hold_tot, 1)
                row[f"cal_ratio_{tag}"] = (cal_n / max(n_hold_tot, 1)) / al

            # Node-cluster bootstrap 95% CI at alpha = 1e-3 on non-zero hits + exact zero ratio
            h_hits_1e3 = (p_dual_h <= 1e-3).astype(int)
            if len(h_hits_1e3) > 0 and h_hits_1e3.sum() > 0:
                ci_info = node_cluster_fpr_ci(h_hold["query"].to_numpy(), h_hold["target"].to_numpy(), h_hits_1e3, n_boot=500, seed=42)
                frac_hit_hold = len(h_hold) / max(n_hold_tot, 1)
                row["cal_1e3_node_lo95"] = ci_info["ci_lo"] * frac_hit_hold
                row["cal_1e3_node_hi95"] = ci_info["ci_hi"] * frac_hit_hold
            else:
                row["cal_1e3_node_lo95"] = 0.0
                row["cal_1e3_node_hi95"] = (3.0 / max(n_hold_tot, 1))
            audit_rows.append(row)
            compact_json_models[f"{trk}::{tc}"] = {k: v for k, v in mdl.items() if k != "pos_fit_sorted"}

            # Diagonal (tm_class x len_bin) models when well-powered
            for lb in LEN_BINS:
                st = f"{tc}__{lb}"
                ds_l = den_df[(den_df["track"] == trk) & (den_df["q_stratum"] == st) & (den_df["t_stratum"] == st)]
                nf = int(ds_l[ds_l["split"] == "Decoy_Fit"]["n_total_directed_pairs"].sum())
                nh = int(ds_l[ds_l["split"] == "Decoy_Holdout"]["n_total_directed_pairs"].sum())
                hs_f = h_fit[(h_fit["q_lb"] == lb) & (h_fit["t_lb"] == lb)]
                hs_h = h_hold[(h_hold["q_lb"] == lb) & (h_hold["t_lb"] == lb)]
                if nf >= 500 and nh >= 500 and len(hs_f) >= 40:
                    mdl_d = compact_fit_gpd(hs_f["bits"].to_numpy(), nf, hs_h["bits"].to_numpy(), nh, seed=42)
                    models[(trk, st)] = mdl_d
                    compact_json_models[f"{trk}::{st}"] = {k: v for k, v in mdl_d.items() if k != "pos_fit_sorted"}

    aud_df = pd.DataFrame(audit_rows)
    aud_csv = RES_DIR / "V2_04_05_gpd_dual_realm_calibration_audit.csv"
    aud_df.to_csv(aud_csv, index=False)
    (RES_DIR / "V2_04_05_gpd_models.json").write_text(json.dumps(compact_json_models, indent=2), encoding="utf-8")

    print("\n--- [E1/E2] Dual-Realm GPD Fit Summary (BFVD v3 16.34M Decoy Pairs) ---")
    show_cols = ["track", "stratum", "n_fit_pairs", "n_hits_fit", "u_bits", "c_raw", "c_used", "refit_exp_E1", "KS_p_med", "GPD_PASS", "ECDF_fallback", "p_floor", "untestable_dsRNA_A"]
    print(aud_df[show_cols].to_string(index=False))

    print("\n--- Holdout Empirical FPR Inflation: Native Foldseek E/N_db vs MemFoldCalib ---")
    infl_cols = ["track", "stratum", "n_hold_pairs", "fs_infl_1e-2", "fs_infl_1e-3", "fs_infl_1e-4", "cal_ratio_1e-3", "cal_ratio_1e-4", "base_nr30_fpr", "base_v3_fpr"]
    print(aud_df[infl_cols].to_string(index=False))

    # [2/6] Gate 3 MSA Depth Covariate Audit
    print("\n=== [2/6] GATE 3 MSA DEPTH COVARIATE AUDIT (basemsa / loganmsa) ===")
    dm_map = decoy_man.set_index("accession")[["basemsa", "loganmsa"]].to_dict("index")
    t1_h = dec_df[(dec_df["track"] == "Track1_CrossRealm") & (dec_df["split"] == "Decoy_Holdout")].copy()
    t1_h["min_base"] = [min(float(dm_map[q]["basemsa"] or 0), float(dm_map[t]["basemsa"] or 0)) for q, t in zip(t1_h["query"], t1_h["target"])]
    t1_h["min_logan"] = [min(float(dm_map[q]["loganmsa"] or 0), float(dm_map[t]["loganmsa"] or 0)) for q, t in zip(t1_h["query"], t1_h["target"])]
    t1_h["p_cal"] = eval_by_stratum(t1_h["bits"].to_numpy(), t1_h["q_tm"].to_numpy(), t1_h["q_lb"].to_numpy(), models, "Track1_CrossRealm")
    t1_h["p_dual"] = np.maximum(t1_h["p_fs"].to_numpy(), t1_h["p_cal"].to_numpy())
    msa_rows = []
    for col_name in ("min_base", "min_logan"):
        qs = np.quantile(t1_h[col_name], [0.25, 0.50, 0.75])
        bins = [-1, qs[0], qs[1], qs[2], 1e12]
        labels = ["Q1_low", "Q2", "Q3", "Q4_high"]
        grp_lbl = pd.cut(t1_h[col_name], bins=bins, labels=labels, duplicates="drop")
        for lb in labels:
            sub = t1_h[grp_lbl == lb]
            if len(sub) == 0:
                continue
            msa_rows.append({
                "metric": col_name, "quartile": lb, "n_hits": len(sub),
                "bits_p95": round(float(np.quantile(sub["bits"], 0.95)), 2),
                "bits_p99": round(float(np.quantile(sub["bits"], 0.99)), 2),
                "frac_hit_fs_le_1e3": round(float((sub["p_fs"] <= 1e-3).mean()), 5),
                "frac_hit_cal_le_1e3": round(float((sub["p_dual"] <= 1e-3).mean()), 5),
            })
    msa_df = pd.DataFrame(msa_rows)
    msa_df.to_csv(RES_DIR / "V2_04_05_msa_covariate_audit.csv", index=False)
    print(msa_df.to_string(index=False))

    # [3/6] Offline RTX A4000 GPU tmbed on 686 dsRNA + 63 Viral Spike-In Queries
    print("\n=== [3/6] OFFLINE GPU TMBED ON 686 dsRNA + 63 VIRAL SPIKE-IN QUERIES (E8) ===")
    q_all_accs = sorted(dsrna_accs.union(spike_accs))
    tb_queries = run_gpu_tmbed_for_accs(q_all_accs, RES_DIR / "query_749_full_tmbed.pred", acc_to_key, "686 dsRNA + 63 spike-in")
    print(f"  Parsed {len(tb_queries)}/{len(q_all_accs)} query tmbed predictions (with_TM={sum(1 for _, sp in tb_queries.values() if sp)}).")
    q_tm_map = {a: tb_queries.get(a, ("0TM", []))[0] for a in q_all_accs}
    q_sp_map = {a: tb_queries.get(a, ("0TM", []))[1] for a in q_all_accs}

    # [4/6] Exact Two-Pass Gate 3 + Gate 6 Calibration on 23.73M dsRNA Hits
    print(f"\n=== [4/6] TWO-PASS GATE 3 + GATE 6 ON dsRNA HITS (m_all={m_dsrna_all:,}, m_xphylum={m_dsrna_xphylum:,}) ===")
    cols = ["query", "target", "qstart", "qend", "qlen", "tstart", "tend", "tlen", "alnlen", "bits", "evalue", "prob"]
    kept_chunks = []
    n_ds_raw, n_ds_keep = 0, 0
    base_all_nr30, base_all_v3, base_xp_nr30, base_xp_v3 = 0, 0, 0, 0

    for ci, chunk in enumerate(pd.read_csv(DSRNA_HITS_GZ, sep="\t", compression="gzip", chunksize=CHUNK_SIZE, header=0, names=COLS_12), 1):
        n_ds_raw += len(chunk)
        q_arr = chunk["query"].astype(str).to_numpy()
        t_arr = chunk["target"].astype(str).to_numpy()
        ql_arr = chunk["qlen"].to_numpy(np.int64)
        tl_arr = chunk["tlen"].to_numpy(np.int64)
        bits_arr = chunk["bits"].to_numpy(np.float64)
        ev_arr = chunk["evalue"].to_numpy(np.float64)
        prob_arr = chunk["prob"].to_numpy(np.float64)
        cov_arr = compute_span_cov_short(chunk["qstart"], chunk["qend"], ql_arr, chunk["tstart"], chunk["tend"], tl_arr)

        is_xp = np.array([key_to_taxid.get(acc_to_key.get(t, ""), "") not in duplo_taxids for t in t_arr], dtype=bool)
        b_mask_nr = (ev_arr < BASE_E_THR) & (cov_arr >= BASE_COV_THR) & (prob_arr >= BASE_PROB_THR)
        b_mask_v3 = (ev_arr * scale_v3 < BASE_E_THR) & (cov_arr >= BASE_COV_THR) & (prob_arr >= BASE_PROB_THR)
        base_all_nr30 += int(b_mask_nr.sum())
        base_all_v3 += int(b_mask_v3.sum())
        base_xp_nr30 += int((b_mask_nr & is_xp).sum())
        base_xp_v3 += int((b_mask_v3 & is_xp).sum())

        p_fs = np.clip(ev_arr / float(n_target), 1e-300, 1.0)
        q_tm = np.array([q_tm_map.get(q, "0TM") for q in q_arr], dtype=object)
        q_lb = np.array([assign_len_bin(int(x)) for x in ql_arr], dtype=object)
        p_t1 = eval_by_stratum(bits_arr, q_tm, q_lb, models, "Track1_CrossRealm")
        p_t2 = eval_by_stratum(bits_arr, q_tm, q_lb, models, "Track2_WithinRealm_CrossFamily")
        p_p1 = np.maximum(p_fs, np.maximum(p_t1, p_t2))

        keep = p_p1 <= 0.05
        if np.any(keep):
            sub = chunk.loc[keep].copy()
            sub["cov_short"] = cov_arr[keep]
            sub["p_fs"] = p_fs[keep]
            sub["p_q_t1"] = p_t1[keep]
            sub["p_q_t2"] = p_t2[keep]
            sub["p_pass1"] = p_p1[keep]
            sub["is_xphylum"] = is_xp[keep].astype(int)
            kept_chunks.append(sub)
            n_ds_keep += int(keep.sum())
        if ci % 5 == 0:
            print(f"  Pass-1 chunk {ci}: scanned {n_ds_raw:,} | retained (p<=0.05) = {n_ds_keep:,}")

    ds_p1 = pd.concat(kept_chunks, ignore_index=True) if kept_chunks else pd.DataFrame()
    del kept_chunks
    ds_p1 = ds_p1.sort_values("bits", ascending=False).drop_duplicates(subset=["query", "target"], keep="first").reset_index(drop=True)
    ds_p1["q_pass1_all"] = bh_fdr_sparse(ds_p1["p_pass1"].to_numpy(), m_dsrna_all)
    print(f"  Pass-1 done: scanned={n_ds_raw:,} | unique (q,t) with p_pass1<=0.05: {len(ds_p1):,} | q_pass1<=0.05: {int((ds_p1['q_pass1_all']<=0.05).sum()):,}")
    print(f"  Community Baseline hits: ALL nr30={base_all_nr30:,} / v3_5.78M={base_all_v3:,} | X-Phylum nr30={base_xp_nr30:,} / v3_5.78M={base_xp_v3:,}")

    # Select candidate targets for GPU tmbed (Pass-1 q <= 0.01, or <= 0.05 if manageable)
    cand_t_05 = sorted(ds_p1[ds_p1["q_pass1_all"] <= 0.05]["target"].astype(str).unique())
    cand_t_01 = sorted(ds_p1[ds_p1["q_pass1_all"] <= 0.01]["target"].astype(str).unique())
    cand_targets = cand_t_05 if len(cand_t_05) <= MAX_CAND_TARGETS_TMBED else cand_t_01
    print(f"  Unique candidate targets: q<=0.05 -> {len(cand_t_05):,} | q<=0.01 -> {len(cand_t_01):,} (running tmbed on {len(cand_targets):,})")

    # Reuse query tmbed where overlapping
    need_t_tmbed = [a for a in cand_targets if a not in tb_queries]
    tb_targets = dict(tb_queries)
    if need_t_tmbed:
        if len(need_t_tmbed) > MAX_CAND_TARGETS_TMBED:
            print(f"  [CAP] Capping target tmbed to top {MAX_CAND_TARGETS_TMBED:,} lowest-p targets (rest conservatively assigned worst-case TM-class later).")
            ord_t = ds_p1[ds_p1["target"].isin(need_t_tmbed)].groupby("target")["p_pass1"].min().sort_values().index.tolist()[:MAX_CAND_TARGETS_TMBED]
            need_t_tmbed = ord_t
        tb_new = run_gpu_tmbed_for_accs(need_t_tmbed, RES_DIR / "cand_targets_full_tmbed.pred", acc_to_key, f"{len(need_t_tmbed):,} dsRNA cand targets")
        tb_targets.update(tb_new)

    # Pass 2: exact target-side conservative recalibration (R2 + Dual-Realm) on q_pass1<=0.01 (or <=0.05)
    t_eval_set = set(cand_targets)
    ds_p2 = ds_p1[ds_p1["target"].isin(t_eval_set)].copy().reset_index(drop=True)
    t_tm_arr = np.array([tb_targets.get(t, ("Polytopic_ge3TM", []))[0] for t in ds_p2["target"]], dtype=object)
    t_lb_arr = np.array([assign_len_bin(int(x)) for x in ds_p2["tlen"]], dtype=object)
    p_t_t1 = eval_by_stratum(ds_p2["bits"].to_numpy(), t_tm_arr, t_lb_arr, models, "Track1_CrossRealm")
    p_t_t2 = eval_by_stratum(ds_p2["bits"].to_numpy(), t_tm_arr, t_lb_arr, models, "Track2_WithinRealm_CrossFamily")
    ds_p2["t_tm_class"] = t_tm_arr
    ds_p2["q_tm_class"] = [q_tm_map.get(q, "0TM") for q in ds_p2["query"]]
    ds_p2["p_t_t1"] = p_t_t1
    ds_p2["p_t_t2"] = p_t_t2
    ds_p2["p_cons"] = np.maximum(ds_p2["p_pass1"].to_numpy(), np.maximum(p_t_t1, p_t_t2))

    # Exact BH q-values & real acceptance thresholds p*
    ds_p2["q_bh_all"] = bh_fdr_sparse(ds_p2["p_cons"].to_numpy(), m_dsrna_all)
    p_star_all_A = bh_p_star(ds_p2["p_cons"].to_numpy(), m_dsrna_all, TIER_A_Q)
    p_star_all_B = bh_p_star(ds_p2["p_cons"].to_numpy(), m_dsrna_all, TIER_B_Q)

    xp_mask = (ds_p2["is_xphylum"] == 1).to_numpy()
    p_xp = ds_p2.loc[xp_mask, "p_cons"].to_numpy()
    ds_p2["q_bh_xphylum"] = np.nan
    if np.any(xp_mask):
        ds_p2.loc[xp_mask, "q_bh_xphylum"] = bh_fdr_sparse(p_xp, m_dsrna_xphylum)
    p_star_xp_A = bh_p_star(p_xp, m_dsrna_xphylum, TIER_A_Q)
    p_star_xp_B = bh_p_star(p_xp, m_dsrna_xphylum, TIER_B_Q)

    # Full-length E8 tm_aln_frac_max on all candidates with q_bh_all <= 0.01
    pass_fdr_01 = ds_p2[ds_p2["q_bh_all"] <= TIER_A_Q].copy().reset_index(drop=True)
    tm_max_list = []
    for r in pass_fdr_01.itertuples(index=False):
        f1 = compute_tm_overlap_frac(int(r.qstart), int(r.qend), q_sp_map.get(str(r.query), []))
        f2 = compute_tm_overlap_frac(int(r.tstart), int(r.tend), tb_targets.get(str(r.target), ("0TM", []))[1])
        tm_max_list.append(max(f1, f2))
    pass_fdr_01["tm_aln_frac_max"] = tm_max_list
    pass_fdr_01["tier_050"] = np.where(pass_fdr_01["tm_aln_frac_max"] >= PRIMARY_TM_THR, "Tier-B", "Tier-A")
    pass_fdr_01["tier_070"] = np.where(pass_fdr_01["tm_aln_frac_max"] >= SENS_TM_THR, "Tier-B", "Tier-A")
    pass_fdr_01["pass_cov_060"] = (pass_fdr_01["cov_short"] >= COV_SHORT_THR).astype(int)
    pass_fdr_01["pass_gate_all"] = (
        (pass_fdr_01["pass_cov_060"] == 1)
        & (((pass_fdr_01["tier_050"] == "Tier-A") & (pass_fdr_01["q_bh_all"] <= TIER_A_Q))
           | ((pass_fdr_01["tier_050"] == "Tier-B") & (pass_fdr_01["q_bh_all"] <= TIER_B_Q)))
    ).astype(int)
    pass_fdr_01["pass_gate_xphylum"] = (
        (pass_fdr_01["is_xphylum"] == 1)
        & (pass_fdr_01["pass_cov_060"] == 1)
        & (((pass_fdr_01["tier_050"] == "Tier-A") & (pass_fdr_01["q_bh_xphylum"] <= TIER_A_Q))
           | ((pass_fdr_01["tier_050"] == "Tier-B") & (pass_fdr_01["q_bh_xphylum"] <= TIER_B_Q)))
    ).astype(int)

    # Enrich with metadata & taxonomy
    need_meta = set(pass_fdr_01["query"]).union(set(pass_fdr_01["target"]))
    meta_map = load_metadata_subset(need_meta)
    for pref in ("q", "t"):
        col_id = "query" if pref == "q" else "target"
        pass_fdr_01[f"{pref}_name"] = [meta_map.get(a, {}).get("protein_name", "") for a in pass_fdr_01[col_id]]
        pass_fdr_01[f"{pref}_plddt"] = [meta_map.get(a, {}).get("plddt", np.nan) for a in pass_fdr_01[col_id]]
        pass_fdr_01[f"{pref}_basemsa"] = [meta_map.get(a, {}).get("basemsa", "") for a in pass_fdr_01[col_id]]
        pass_fdr_01[f"{pref}_realm"] = [tax_map.get(key_to_taxid.get(acc_to_key.get(a, ""), ""), {}).get("realm", "") for a in pass_fdr_01[col_id]]
        pass_fdr_01[f"{pref}_phylum"] = [tax_map.get(key_to_taxid.get(acc_to_key.get(a, ""), ""), {}).get("phylum", "") for a in pass_fdr_01[col_id]]
        pass_fdr_01[f"{pref}_family"] = [tax_map.get(key_to_taxid.get(acc_to_key.get(a, ""), ""), {}).get("family", "") for a in pass_fdr_01[col_id]]
        pass_fdr_01[f"{pref}_host"] = [meta_map.get(a, {}).get("ictv_host_category", "") for a in pass_fdr_01[col_id]]

    ds_cand_csv = RES_DIR / "V2_04_05_dsrna_candidates_gate3_gate6.csv"
    ds_xp_csv = RES_DIR / "V2_04_05_dsrna_xphylum_candidates.csv"
    pass_fdr_01[pass_fdr_01["pass_gate_all"] == 1].sort_values("p_cons").to_csv(ds_cand_csv, index=False)
    xp_pass = pass_fdr_01[pass_fdr_01["pass_gate_xphylum"] == 1].sort_values("p_cons")
    xp_pass.to_csv(ds_xp_csv, index=False)

    print(f"  REAL BH acceptance thresholds:")
    print(f"    dsRNA ALL targets     : p*_TierA = {p_star_all_A:.3e} | p*_TierB = {p_star_all_B:.3e}")
    print(f"    dsRNA Cross-Phylum    : p*_TierA = {p_star_xp_A:.3e} | p*_TierB = {p_star_xp_B:.3e}")
    print(f"  Passing Gate 3 + Gate 6 (cov>=0.60, Tier-A q<=0.01 / Tier-B q<=0.001):")
    print(f"    ALL targets  : {int(pass_fdr_01['pass_gate_all'].sum()):,} directed hits (Tier-A={int(((pass_fdr_01['pass_gate_all']==1)&(pass_fdr_01['tier_050']=='Tier-A')).sum()):,}, Tier-B={int(((pass_fdr_01['pass_gate_all']==1)&(pass_fdr_01['tier_050']=='Tier-B')).sum()):,})")
    print(f"    Cross-Phylum : {len(xp_pass):,} directed hits (unique queries={xp_pass['query'].nunique() if len(xp_pass) else 0}, unique targets={xp_pass['target'].nunique() if len(xp_pass) else 0})")
    if len(xp_pass):
        print("\n--- Top 12 Cross-Phylum dsRNA Candidates (before Gate 4b/5/8) ---")
        tcols = ["query", "target", "q_family", "t_realm", "t_family", "bits", "evalue", "cov_short", "tm_aln_frac_max", "tier_050", "p_cons", "q_bh_xphylum", "t_name"]
        print(xp_pass[tcols].head(12).to_string(index=False))

    # [5/6] Gate 7 (E5) + Gate 10: Viral Spike-In Recall at REAL p* vs Community Baseline
    print("\n=== [5/6] GATE 7 (E5) & GATE 10: VIRAL SPIKE-IN RECALL AT REAL BH BOUNDARY p* ===")
    sp_pair_lookup = {}
    for r in sp_pairs_df.itertuples(index=False):
        a, b = str(r.acc_1), str(r.acc_2)
        sp_pair_lookup[(a, b)] = r.sfam_id
        sp_pair_lookup[(b, a)] = r.sfam_id

    sp_bg_p = []
    sp_pos_rows = {}
    for chunk in pd.read_csv(SPIKE_HITS_GZ, sep="\t", compression="gzip", chunksize=CHUNK_SIZE, header=0, names=COLS_12):
        q_arr = chunk["query"].astype(str).to_numpy()
        t_arr = chunk["target"].astype(str).to_numpy()
        ql_arr = chunk["qlen"].to_numpy(np.int64)
        tl_arr = chunk["tlen"].to_numpy(np.int64)
        bits_arr = chunk["bits"].to_numpy(np.float64)
        ev_arr = chunk["evalue"].to_numpy(np.float64)
        cov_arr = compute_span_cov_short(chunk["qstart"], chunk["qend"], ql_arr, chunk["tstart"], chunk["tend"], tl_arr)
        p_fs = np.clip(ev_arr / float(n_target), 1e-300, 1.0)
        q_tm = np.array([q_tm_map.get(q, "0TM") for q in q_arr], dtype=object)
        q_lb = np.array([assign_len_bin(int(x)) for x in ql_arr], dtype=object)
        p_p1 = np.maximum(p_fs, np.maximum(
            eval_by_stratum(bits_arr, q_tm, q_lb, models, "Track1_CrossRealm"),
            eval_by_stratum(bits_arr, q_tm, q_lb, models, "Track2_WithinRealm_CrossFamily"),
        ))
        keep_bg = p_p1 <= 0.05
        if np.any(keep_bg):
            sp_bg_p.append(p_p1[keep_bg])

        # Capture exact frozen spike-in x spike-in directed pairs
        for idx in range(len(chunk)):
            pair_key = (q_arr[idx], t_arr[idx])
            if pair_key in sp_pair_lookup:
                bval = float(bits_arr[idx])
                prev = sp_pos_rows.get(pair_key)
                if prev is None or bval > prev["bits"]:
                    sp_pos_rows[pair_key] = {
                        "sfam_id": sp_pair_lookup[pair_key], "query": pair_key[0], "target": pair_key[1],
                        "qstart": int(chunk["qstart"].iat[idx]), "qend": int(chunk["qend"].iat[idx]),
                        "tstart": int(chunk["tstart"].iat[idx]), "tend": int(chunk["tend"].iat[idx]),
                        "qlen": int(ql_arr[idx]), "tlen": int(tl_arr[idx]),
                        "bits": bval, "evalue": float(ev_arr[idx]), "prob": float(chunk["prob"].iat[idx]),
                        "cov_short": float(cov_arr[idx]), "p_fs": float(p_fs[idx]),
                    }

    sp_bg_all = np.concatenate(sp_bg_p) if sp_bg_p else np.array([], dtype=np.float64)
    p_star_sp_A = bh_p_star(sp_bg_all, m_spike_all, TIER_A_Q)
    p_star_sp_B = bh_p_star(sp_bg_all, m_spike_all, TIER_B_Q)
    print(f"  REAL spike-in full-BFVD BH thresholds: p*_TierA = {p_star_sp_A:.3e} | p*_TierB = {p_star_sp_B:.3e}")

    # Build full 306-row directed viral spike-in evaluation table
    sp_eval_rows = []
    for r in sp_pairs_df.itertuples(index=False):
        a, b = str(r.acc_1), str(r.acc_2)
        for q, t in ((a, b), (b, a)):
            hit = sp_pos_rows.get((q, t))
            if hit is None:
                sp_eval_rows.append({
                    "sfam_id": r.sfam_id, "query": q, "target": t, "found_by_E6": 0,
                    "bits": 0.0, "evalue": 1e3, "prob": 0.0, "cov_short": 0.0,
                    "tm_aln_frac_max": 0.0, "tier_050": "Tier-A", "p_cons": 1.0,
                })
            else:
                qt, qlb = q_tm_map.get(q, "0TM"), assign_len_bin(hit["qlen"])
                tt, tlb = q_tm_map.get(t, "0TM"), assign_len_bin(hit["tlen"])
                p_vals = [hit["p_fs"]]
                for trk in TRACKS:
                    p_vals.append(float(eval_model_fast(np.array([hit["bits"]]), get_model(models, trk, qt, qlb))[0]))
                    p_vals.append(float(eval_model_fast(np.array([hit["bits"]]), get_model(models, trk, tt, tlb))[0]))
                p_c = max(p_vals)
                f1 = compute_tm_overlap_frac(hit["qstart"], hit["qend"], q_sp_map.get(q, []))
                f2 = compute_tm_overlap_frac(hit["tstart"], hit["tend"], q_sp_map.get(t, []))
                tm_m = max(f1, f2)
                sp_eval_rows.append({
                    "sfam_id": r.sfam_id, "query": q, "target": t, "found_by_E6": 1,
                    "bits": hit["bits"], "evalue": hit["evalue"], "prob": hit["prob"],
                    "cov_short": hit["cov_short"], "tm_aln_frac_max": tm_m,
                    "tier_050": "Tier-B" if tm_m >= PRIMARY_TM_THR else "Tier-A",
                    "p_cons": p_c,
                })
    sp_ev = pd.DataFrame(sp_eval_rows)
    n_sp_dir = len(sp_ev)

    # Holdout dual-realm p_cons vector for scaled 1% / 0.1% prevalence BH comparison
    dec_h = dec_df[dec_df["split"] == "Decoy_Holdout"].copy()
    n_hold_all = int(den_df[den_df["split"] == "Decoy_Holdout"]["n_total_directed_pairs"].sum())
    p_h_cal = np.maximum(
        eval_by_stratum(dec_h["bits"].to_numpy(), dec_h["q_tm"].to_numpy(), dec_h["q_lb"].to_numpy(), models, "Track1_CrossRealm"),
        eval_by_stratum(dec_h["bits"].to_numpy(), dec_h["t_tm"].to_numpy(), dec_h["t_lb"].to_numpy(), models, "Track2_WithinRealm_CrossFamily"),
    )
    dec_h_pcons = np.maximum(dec_h["p_fs"].to_numpy(), p_h_cal)
    p_star_1pct_A = bh_p_star_scaled_null(sp_ev["p_cons"].to_numpy(), dec_h_pcons, (n_sp_dir * 99.0) / max(n_hold_all, 1), n_hold_all, TIER_A_Q)
    p_star_01pct_A = bh_p_star_scaled_null(sp_ev["p_cons"].to_numpy(), dec_h_pcons, (n_sp_dir * 999.0) / max(n_hold_all, 1), n_hold_all, TIER_A_Q)
    p_star_1pct_B = bh_p_star_scaled_null(sp_ev["p_cons"].to_numpy(), dec_h_pcons, (n_sp_dir * 99.0) / max(n_hold_all, 1), n_hold_all, TIER_B_Q)
    p_star_01pct_B = bh_p_star_scaled_null(sp_ev["p_cons"].to_numpy(), dec_h_pcons, (n_sp_dir * 999.0) / max(n_hold_all, 1), n_hold_all, TIER_B_Q)

    def _eval_sp_mask(pA: float, pB: float) -> np.ndarray:
        return (
            (sp_ev["cov_short"] >= COV_SHORT_THR)
            & (((sp_ev["tier_050"] == "Tier-A") & (sp_ev["p_cons"] <= pA))
               | ((sp_ev["tier_050"] == "Tier-B") & (sp_ev["p_cons"] <= pB)))
        ).to_numpy()

    base_sp_nr30 = ((sp_ev["evalue"] < BASE_E_THR) & (sp_ev["cov_short"] >= BASE_COV_THR) & (sp_ev["prob"] >= BASE_PROB_THR)).to_numpy()
    base_sp_v3 = ((sp_ev["evalue"] * scale_v3 < BASE_E_THR) & (sp_ev["cov_short"] >= BASE_COV_THR) & (sp_ev["prob"] >= BASE_PROB_THR)).to_numpy()
    h_base_nr30_fpr = float(((dec_h["evalue"] < BASE_E_THR) & (dec_h["cov_short"] >= BASE_COV_THR) & (dec_h["prob"] >= BASE_PROB_THR)).sum()) / max(n_hold_all, 1)
    h_base_v3_fpr = float(((dec_h["evalue"] * scale_v3 < BASE_E_THR) & (dec_h["cov_short"] >= BASE_COV_THR) & (dec_h["prob"] >= BASE_PROB_THR)).sum()) / max(n_hold_all, 1)

    comp_rows = []
    for label, pA, pB, mask in [
        ("MemFoldCalib_Real_dsRNA_XPhylum_pStar", p_star_xp_A, p_star_xp_B, _eval_sp_mask(p_star_xp_A, p_star_xp_B)),
        ("MemFoldCalib_Real_dsRNA_All_pStar", p_star_all_A, p_star_all_B, _eval_sp_mask(p_star_all_A, p_star_all_B)),
        ("MemFoldCalib_Real_SpikeIn_BFVD_pStar", p_star_sp_A, p_star_sp_B, _eval_sp_mask(p_star_sp_A, p_star_sp_B)),
        ("MemFoldCalib_Prev_1.0pct_Scaled", p_star_1pct_A, p_star_1pct_B, _eval_sp_mask(p_star_1pct_A, p_star_1pct_B)),
        ("MemFoldCalib_Prev_0.1pct_Scaled", p_star_01pct_A, p_star_01pct_B, _eval_sp_mask(p_star_01pct_A, p_star_01pct_B)),
    ]:
        h_fp = int(np.sum((dec_h["cov_short"].to_numpy() >= COV_SHORT_THR) & (dec_h_pcons <= pA)))
        comp_rows.append({
            "method": label, "p_star_TierA": pA, "p_star_TierB": pB,
            "n_TP_of_306": int(mask.sum()),
            "TPR_end2end": float(mask.mean()),
            "TPR_given_E6": float(mask[sp_ev["found_by_E6"] == 1].mean()) if (sp_ev["found_by_E6"] == 1).any() else 0.0,
            "holdout_FP_of_8.2M": h_fp,
            "holdout_FPR": h_fp / max(n_hold_all, 1),
            "delta_vs_base_v3_pp": 100.0 * (float(mask.mean()) - float(base_sp_v3.mean())),
        })
    comp_rows.append({
        "method": "Community_Baseline_nr30_310k", "p_star_TierA": np.nan, "p_star_TierB": np.nan,
        "n_TP_of_306": int(base_sp_nr30.sum()), "TPR_end2end": float(base_sp_nr30.mean()),
        "TPR_given_E6": float(base_sp_nr30[sp_ev["found_by_E6"] == 1].mean()),
        "holdout_FP_of_8.2M": int(round(h_base_nr30_fpr * n_hold_all)), "holdout_FPR": h_base_nr30_fpr,
        "delta_vs_base_v3_pp": 100.0 * (float(base_sp_nr30.mean()) - float(base_sp_v3.mean())),
    })
    comp_rows.append({
        "method": "Community_Baseline_BFVDv3_5.78M", "p_star_TierA": np.nan, "p_star_TierB": np.nan,
        "n_TP_of_306": int(base_sp_v3.sum()), "TPR_end2end": float(base_sp_v3.mean()),
        "TPR_given_E6": float(base_sp_v3[sp_ev["found_by_E6"] == 1].mean()),
        "holdout_FP_of_8.2M": int(round(h_base_v3_fpr * n_hold_all)), "holdout_FPR": h_base_v3_fpr,
        "delta_vs_base_v3_pp": 0.0,
    })

    comp_df = pd.DataFrame(comp_rows)
    comp_df.to_csv(RES_DIR / "V2_04_05_E5_G10_spikein_vs_baseline.csv", index=False)
    print("\n--- [E5 / Gate 10] Frozen Viral Spike-In Recall (306 directed pairs) vs Holdout FPR (8.22M pairs) ---")
    print(comp_df.to_string(index=False))

    # Per-superfamily spike-in breakdown
    sp_ev["pass_real_xp"] = _eval_sp_mask(p_star_xp_A, p_star_xp_B).astype(int)
    sp_ev["pass_1pct"] = _eval_sp_mask(p_star_1pct_A, p_star_1pct_B).astype(int)
    sp_ev["pass_base_v3"] = base_sp_v3.astype(int)
    sf_df = sp_ev.groupby("sfam_id").agg(
        n_dir=("query", "size"),
        found_E6=("found_by_E6", "sum"),
        tp_real_xp=("pass_real_xp", "sum"),
        tp_1pct=("pass_1pct", "sum"),
        tp_base_v3=("pass_base_v3", "sum"),
        med_p_cons=("p_cons", "median"),
        med_tm_max=("tm_aln_frac_max", "median"),
    ).reset_index()
    sf_df.to_csv(RES_DIR / "V2_04_05_E5_spikein_by_sfam.csv", index=False)
    print("\n--- [E5] Viral Spike-In Breakdown by Superfamily ---")
    print(sf_df.to_string(index=False))

    # [6/6] SHA-256 Ledger
    print("\n=== [6/6] WRITING V2_04_05_SHA256.tsv ===")
    sha_tsv = RES_DIR / "V2_04_05_SHA256.tsv"
    with sha_tsv.open("w", encoding="utf-8") as fh:
        for p in sorted([Path(__file__).resolve(), *RES_DIR.glob("*.csv"), *RES_DIR.glob("*.json")]):
            rel = p.relative_to(NEW_ROOT) if NEW_ROOT in p.parents else p
            fh.write(f"{sha256_file(p)}\t{rel}\n")
    print(f"[DONE] Stage 2 complete! Results & SHA-256 -> {RES_DIR}")


if __name__ == "__main__":
    main()
