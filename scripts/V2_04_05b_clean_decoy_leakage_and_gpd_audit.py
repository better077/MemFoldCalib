#!/usr/bin/env python3
"""
V2_04_05b_clean_decoy_leakage_and_gpd_audit.py
SAP v3.1.3 Post-Hoc Bugfix & Large-N Tail Audit (keeps stage2_calibration_results/ untouched!).

Fixes the two verified issues exposed by V2_04_05:
  1. Missing Gate 3 homology/annotation leakage filter in V2_04_04 decoys:
     Diagnostic showed Top 15/15 Track1 & Track2 hits (bits 330-2,471) were true homologs
     (polyproteins, DNA Pol B EC 2.7.7.7, RdRp EC 2.7.7.48, helicases EC 3.6.4.13,
     2OG-Fe(II) oxygenases, Adenovirus/Herpesvirus ORF11/S30).
     -> Applies 4-layer offline leakage removal:
        (a) exclude 'polyprotein' entries from decoy pool
        (b) direct MMseqs2 self-similarity among decoys (E <= 1.0, either direction)
        (c) shared uniprot_sprot.fasta.gz hit (E <= 1e-3)
        (d) shared EC number (EC a.b.c.d) or hallmark functional keyword
  2. Large-N bulk threshold distortion (`u = p98` at N = 4.47M -> bits=11, 90k bulk hits):
     -> Uses adaptive extreme-tail threshold `k_target = 1000` (fallback 500/200/p95/p90)
        and checks holdout exceedance INSIDE the fitted tail (`alpha_check = min(0.01, tail_frac/5)`),
        while preserving 100% verbatim E1 (c_raw < 0 -> c=0 exp refit + p_floor, ZERO 1e-300!)
        and E2 (`is_untestable_stratum`).
"""

import csv
import hashlib
import json
import math
import re
import shutil
import subprocess
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import genpareto, kstest

from memfoldcalib.calibration import (
    is_untestable_stratum,
    node_cluster_fpr_ci,
    parse_tmbed_pred,
    pred_to_tm_spans,
)

# ----------------------------- PATHS & CONSTANTS -----------------------------
NEW_ROOT = Path("/data/em_bioinfo/duplornaviricota_cross_order")
META_TSV = Path("/data/em_bioinfo/databases/bfvd/unpacked/bfvd_v3_metadata.tsv")
SPROT_GZ = Path("/data/em_bioinfo/databases/sprot/uniprot_sprot.fasta.gz")
BFVD_DIR = Path("/data/em_bioinfo/databases/bfvd/unpacked/bfvd_foldseekdb")

OUT_ROOT = NEW_ROOT / "v2_04_bfvd_preregistered"
PREP_DIR = OUT_ROOT / "prep"
RUN_DIR = OUT_ROOT / "confirmatory_run"
OLD_RES_DIR = OUT_ROOT / "stage2_calibration_results"
RES_DIR = OUT_ROOT / "stage2b_clean_null_audit"

CONF_TSV = PREP_DIR / "V2_04_confirmatory_99pct_nr30.tsv"
QUERY_CSV = PREP_DIR / "V2_04_query_manifest.csv"
SPIKE_CSV = PREP_DIR / "V2_04_spikein_viral_manifest.csv"
SPIKE_PAIRS_CSV = PREP_DIR / "V2_04_spikein_viral_pairs.csv"

DECOY_MAN_CSV = RUN_DIR / "decoy_pool_manifest.csv"
DECOY_FASTA = RUN_DIR / "decoy_pool_full.fasta"
DECOY_HITS_GZ = RUN_DIR / "hits_decoys_dual_realm.tsv.gz"
SPIKE_HITS_GZ = RUN_DIR / "hits_spikein_viral.tsv.gz"
DSRNA_HITS_GZ = RUN_DIR / "hits_dsrna_queries.tsv.gz"
TAX_LIN_TSV = RUN_DIR / "taxid_lineages.tsv"
Q_TMBED_PRED = OLD_RES_DIR / "query_749_full_tmbed.pred"

COLS_12 = ["query", "target", "qstart", "qend", "qlen", "tstart", "tend", "tlen", "alnlen", "bits", "evalue", "prob"]
DECOY_COLS = COLS_12 + ["split", "track", "q_realm", "t_realm", "q_family", "t_family", "q_stratum", "t_stratum"]

N_BFVD_V3 = 5776417
COV_SHORT_THR = 0.60
PRIMARY_TM_THR = 0.50
TIER_A_Q = 0.01
TIER_B_Q = 0.001
BASE_E_THR = 1e-3
BASE_COV_THR = 0.50
BASE_PROB_THR = 0.50
CHUNK_SIZE = 1_000_000
THREADS = 32

TM_CLASSES = ("0TM", "1TM", "2TM", "Polytopic_ge3TM")
LEN_BINS = ("Bin1_le95", "Bin2_96_155", "Bin3_156_250", "Bin4_gt250")
TRACKS = ("Track1_CrossRealm", "Track2_WithinRealm_CrossFamily")
ALPHA_LEVELS = (1e-2, 1e-3, 1e-4, 1e-5)

EC_RE = re.compile(r"\bEC\s*(\d+\.\d+\.\d+\.\d+)\b", re.IGNORECASE)
HALLMARK_KW = (
    "dna polymerase", "rna-directed rna polymerase", "rna-dependent rna polymerase", "rdrp",
    "helicase", "methyltransferase", "guanylyltransferase", "protease", "proteinase", "peptidase",
    "integrase", "rnase h", "ribonuclease", "dutpase", "2og-fe", "oxygenase", "hydroxylase",
    "kinase", "reductase", "terminase", "primase", "ligase", "nuclease", "hydrolase",
    "capsid", "coat protein", "glycoprotein", "portal protein", "tail fiber", "lysin", "endolysin",
)

MMSEQS_BIN = shutil.which("mmseqs") or "mmseqs"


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


def compute_span_cov_short(qstart, qend, qlen, tstart, tend, tlen) -> np.ndarray:
    qs, qe, ql = np.asarray(qstart, np.float64), np.asarray(qend, np.float64), np.asarray(qlen, np.float64)
    ts, te, tl = np.asarray(tstart, np.float64), np.asarray(tend, np.float64), np.asarray(tlen, np.float64)
    qspan = np.maximum(0.0, qe - qs + 1.0)
    tspan = np.maximum(0.0, te - ts + 1.0)
    return np.where(ql <= tl, qspan / np.maximum(ql, 1.0), tspan / np.maximum(tl, 1.0))


def bh_fdr_sparse(p_obs: np.ndarray, m_total: int) -> np.ndarray:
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
    if len(p_obs) == 0:
        return 0.0
    q = bh_fdr_sparse(p_obs, m_total)
    ok = q <= q_thr
    return float(np.max(p_obs[ok])) if np.any(ok) else 0.0


def bh_p_star_scaled_null(p_pos: np.ndarray, p_neg_obs: np.ndarray, neg_scale: float, n_neg_total: int, q_thr: float) -> float:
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


def fit_gpd_large_n(
    pos_fit: np.ndarray,
    n_fit_total: int,
    pos_hold: np.ndarray,
    n_hold_total: int,
    k_targets: tuple[int, ...] = (1000, 500, 200),
    min_exc_fit: int = 30,
    n_ks_jitter: int = 200,
    ks_alpha: float = 0.05,
    ratio_bounds: tuple[float, float] = (0.33, 3.0),
    seed: int = 42,
) -> dict:
    """Large-N extreme-tail GPD fitting preserving verbatim E1 (c<0 -> exp refit + p_floor, no 1e-300) & E2."""
    pf = np.asarray(pos_fit, dtype=np.float64)
    ph = np.asarray(pos_hold, dtype=np.float64)
    pf = pf[np.isfinite(pf) & (pf > 0.0)]
    ph = ph[np.isfinite(ph) & (ph > 0.0)]
    pf_sorted = np.sort(pf)
    n_fit = int(n_fit_total)
    n_hold = int(n_hold_total)
    s_max_decoy = float(pf_sorted[-1]) if len(pf_sorted) > 0 else 0.0
    min_emp_p = 1.0 / (float(n_fit) + 1.0)

    # Adaptive extreme-tail quantile: aim for ~k_target exceedances (never falling below p98 for large N)
    cand_qs = []
    for k in k_targets:
        if n_fit > 0:
            q_k = max(0.98, 1.0 - float(k) / float(n_fit))
            if not cand_qs or abs(q_k - cand_qs[-1]) > 1e-5:
                cand_qs.append(q_k)
    cand_qs.extend([0.98, 0.95, 0.90])

    def _zero_padded_quantile(q_val: float) -> float:
        rank = int(math.floor(q_val * n_fit))
        nz = max(0, n_fit - len(pf_sorted))
        if rank < nz:
            return 0.0
        idx = min(len(pf_sorted) - 1, rank - nz)
        return float(pf_sorted[idx])

    tail_q_used, u, exc_fit = None, 0.0, np.array([], dtype=np.float64)
    for q_try in cand_qs:
        u_try = _zero_padded_quantile(q_try)
        ef = pf_sorted[pf_sorted > u_try] - u_try
        if len(ef) >= min_exc_fit:
            tail_q_used, u, exc_fit = q_try, u_try, ef
            break

    if tail_q_used is None or len(exc_fit) < 10:
        return {
            "n_fit_total": n_fit, "n_hold_total": n_hold, "n_hits_fit": len(pf_sorted), "n_hits_hold": len(ph),
            "tail_q": float("nan"), "u": float(u), "n_exc_fit": int(len(exc_fit)), "s_max_decoy": s_max_decoy,
            "tail_frac": len(exc_fit) / max(n_fit, 1), "c_raw": float("nan"), "c_used": float("nan"),
            "refit_exp_E1": False, "scale": float("nan"), "scale_exp": float("nan"),
            "ks_p_med": float("nan"), "alpha_check": float("nan"), "ratio_check": float("nan"),
            "gpd_pass": False, "use_ecdf_fallback": True, "p_floor": min_emp_p,
            "pos_fit_sorted": pf_sorted,
        }

    tail_frac = float(len(exc_fit)) / float(n_fit)
    c_raw, _, scale_raw = genpareto.fit(exc_fit, floc=0.0)
    scale_exp = max(float(np.mean(exc_fit)), 1e-6)
    if c_raw < 0.0:
        c_used, scale_used, refit_exp = 0.0, scale_exp, True
    else:
        c_used, scale_used, refit_exp = float(c_raw), float(scale_raw), False

    # Verbatim E1 p_floor
    exponent = -max(0.0, s_max_decoy - u) / scale_exp
    p_floor_gpd = float(max(tail_frac * math.exp(max(exponent, -700.0)) * 1e-3, 1e-300))

    # 200x jittered discrete-aware KS on holdout exceedances
    rng = np.random.default_rng(seed)
    exc_hold = ph[ph > u] - u
    ks_ps = []
    if len(exc_hold) >= 10:
        for _ in range(n_ks_jitter):
            jh = exc_hold + rng.uniform(-0.5, 0.5, size=len(exc_hold))
            jh = jh[jh > 0.0]
            if len(jh) >= 8:
                _, pv = kstest(jh, "genpareto", args=(c_used, 0.0, scale_used))
                ks_ps.append(float(pv))
    ks_p_med = float(np.median(ks_ps)) if ks_ps else float("nan")

    # Exceedance check strictly INSIDE the fitted tail
    alpha_check = min(0.01, tail_frac / 5.0)
    q_tail = 1.0 - alpha_check / max(tail_frac, 1e-12)
    thr_chk = float(u + genpareto.ppf(min(max(q_tail, 1e-9), 1.0 - 1e-12), c_used, loc=0.0, scale=scale_used))
    emp_chk = float(np.sum(ph >= thr_chk)) / float(max(n_hold, 1))
    ratio_chk = emp_chk / max(alpha_check, 1e-12)

    gpd_pass = bool(np.isfinite(ks_p_med) and ks_p_med >= ks_alpha and ratio_bounds[0] <= ratio_chk <= ratio_bounds[1])
    use_ecdf = not gpd_pass
    return {
        "n_fit_total": n_fit, "n_hold_total": n_hold, "n_hits_fit": len(pf_sorted), "n_hits_hold": len(ph),
        "tail_q": float(tail_q_used), "u": float(u), "n_exc_fit": int(len(exc_fit)), "s_max_decoy": s_max_decoy,
        "tail_frac": tail_frac, "c_raw": float(c_raw), "c_used": c_used,
        "refit_exp_E1": refit_exp, "scale": scale_used, "scale_exp": scale_exp,
        "ks_p_med": ks_p_med, "alpha_check": alpha_check, "ratio_check": ratio_chk,
        "gpd_pass": gpd_pass, "use_ecdf_fallback": use_ecdf,
        "p_floor": min_emp_p if use_ecdf else p_floor_gpd,
        "pos_fit_sorted": pf_sorted,
    }


def eval_model_fast(scores: np.ndarray, mdl: dict) -> np.ndarray:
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
    u, tail_frac, c_shape, scale, p_floor = float(mdl["u"]), float(mdl["tail_frac"]), float(mdl["c_used"]), float(mdl["scale"]), float(mdl["p_floor"])
    out = np.ones(len(s), dtype=np.float64)
    above = s > u
    if np.any(above):
        sf = genpareto.sf(s[above] - u, c_shape, loc=0.0, scale=scale)
        out[above] = np.clip(tail_frac * sf, p_floor, 1.0)
    if np.any(~above):
        out[~above] = np.maximum(_ecdf(s[~above]), p_floor)
    return out


def eval_by_tm_class(bits: np.ndarray, tm_arr: np.ndarray, models: dict, track: str) -> np.ndarray:
    out = np.ones(len(bits), dtype=np.float64)
    for tc in TM_CLASSES:
        mask = (tm_arr == tc)
        if np.any(mask):
            out[mask] = eval_model_fast(bits[mask], models[(track, tc)])
    return out


def extract_keywords_and_ec(name: str) -> tuple[set[str], set[str]]:
    nl = (name or "").lower()
    ecs = set(EC_RE.findall(nl))
    kws = {kw for kw in HALLMARK_KW if kw in nl}
    return ecs, kws


def step1_build_leakage_filters(decoy_accs: set[str]) -> tuple[set[str], dict[str, str], set[tuple[str, str]], dict[str, set[str]], dict[str, set[str]], dict[str, set[str]]]:
    print("\n=== [1/4] 4-LAYER DECOY HOMOLOGY & ANNOTATION LEAKAGE FILTER ===")
    mm_dir = RES_DIR / "mm_dbs"
    mm_dir.mkdir(parents=True, exist_ok=True)
    self_tsv = mm_dir / "decoy_self_mm.tsv"
    sp_tsv = mm_dir / "decoy_vs_sprot.tsv"

    # (a) Metadata names, polyproteins, ECs, hallmark keywords
    names, ecs_map, kw_map = {}, {}, {}
    poly_accs = set()
    with META_TSV.open("r", encoding="utf-8", errors="replace") as fh:
        for r in csv.DictReader(fh, delimiter="\t"):
            acc = (r.get("accession") or "").strip()
            if acc in decoy_accs:
                nm = (r.get("protein_name") or "").strip()
                names[acc] = nm
                if "polyprotein" in nm.lower():
                    poly_accs.add(acc)
                ec, kw = extract_keywords_and_ec(nm)
                if ec:
                    ecs_map[acc] = ec
                if kw:
                    kw_map[acc] = kw
    print(f"  [Layer a] Polyproteins excluded from decoy pool: {len(poly_accs):,} / {len(decoy_accs):,}")
    print(f"  [Layer d] Decoys with EC annotations: {len(ecs_map):,} | hallmark keywords: {len(kw_map):,}")

    # (b) Direct MMseqs2 self-search among decoys (E <= 1.0)
    if not (self_tsv.exists() and self_tsv.stat().st_size > 100):
        print("  [Layer b] Running MMseqs2 decoy self-search (-s 7.5 -e 1.0)...")
        tmp = mm_dir / "tmp_self"
        shutil.rmtree(tmp, ignore_errors=True)
        subprocess.run([
            MMSEQS_BIN, "easy-search", str(DECOY_FASTA), str(DECOY_FASTA), str(self_tsv), str(tmp),
            "-s", "7.5", "-e", "1.0", "--threads", str(THREADS), "-v", "0"
        ], check=True)
        shutil.rmtree(tmp, ignore_errors=True)
    self_pairs = set()
    with self_tsv.open("r", encoding="utf-8") as fh:
        for line in fh:
            ps = line.split("\t")
            if len(ps) >= 11 and ps[0] != ps[1]:
                a, b = (ps[0], ps[1]) if ps[0] < ps[1] else (ps[1], ps[0])
                self_pairs.add((a, b))
    print(f"  [Layer b] Direct MMseqs2 sequence-similar decoy pairs (E<=1.0): {len(self_pairs):,}")

    # (c) Decoys vs full 576k Swiss-Prot (E <= 1e-3)
    if not (sp_tsv.exists() and sp_tsv.stat().st_size > 100):
        print("  [Layer c] Running MMseqs2 decoys vs full 576k Swiss-Prot (-s 7.5 -e 1e-3)...")
        sprot_db = mm_dir / "sprot_db"
        if not Path(str(sprot_db) + ".index").exists():
            subprocess.run([MMSEQS_BIN, "createdb", str(SPROT_GZ), str(sprot_db), "-v", "0"], check=True)
        tmp = mm_dir / "tmp_sp"
        shutil.rmtree(tmp, ignore_errors=True)
        subprocess.run([
            MMSEQS_BIN, "easy-search", str(DECOY_FASTA), str(sprot_db), str(sp_tsv), str(tmp),
            "-s", "7.5", "-e", "1e-3", "--max-seqs", "50", "--threads", str(THREADS), "-v", "0"
        ], check=True)
        shutil.rmtree(tmp, ignore_errors=True)
    sprot_hits = defaultdict(set)
    with sp_tsv.open("r", encoding="utf-8") as fh:
        for line in fh:
            ps = line.split("\t")
            if len(ps) >= 2:
                sprot_hits[ps[0]].add(ps[1])
    print(f"  [Layer c] Decoys with Swiss-Prot homolog hits (E<=1e-3): {len(sprot_hits):,}")
    return poly_accs, names, self_pairs, sprot_hits, ecs_map, kw_map


def compute_clean_denominators(decoy_df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for split_name in ("Decoy_Fit", "Decoy_Holdout"):
        sub = decoy_df[decoy_df["split"] == split_name]
        realms = sorted(sub["realm"].unique())
        c_rt = sub.groupby(["realm", "tm_class"]).size().to_dict()
        c_rft = sub.groupby(["realm", "family", "tm_class"]).size().to_dict()
        r_fams = {r: sorted(sub[sub["realm"] == r]["family"].unique()) for r in realms}
        for tc in TM_CLASSES:
            t1 = sum(c_rt.get((r1, tc), 0) * sum(c_rt.get((r2, tc), 0) for r2 in realms if r2 != r1) for r1 in realms)
            t2 = 0
            for r in realms:
                s = c_rt.get((r, tc), 0)
                same = sum(c_rft.get((r, f, tc), 0) ** 2 for f in r_fams[r])
                t2 += (s * s - same)
            rows.append({"split": split_name, "track": "Track1_CrossRealm", "tm_class": tc, "n_total_pairs": int(t1)})
            rows.append({"split": split_name, "track": "Track2_WithinRealm_CrossFamily", "tm_class": tc, "n_total_pairs": int(t2)})
    return pd.DataFrame(rows)


def main():
    RES_DIR.mkdir(parents=True, exist_ok=True)
    print("=== [0/4] LOADING FROZEN V2.04 ASSETS (KEEPING stage2_calibration_results/ UNTOUCHED) ===")
    conf_df = pd.read_csv(CONF_TSV, sep="\t")
    n_target = int((conf_df["is_hc_af2"] == 1).sum())
    scale_v3 = float(N_BFVD_V3) / float(n_target)
    q_df = pd.read_csv(QUERY_CSV)
    dsrna_accs = set(q_df["accession"].astype(str))
    sp_df = pd.read_csv(SPIKE_CSV)
    spike_accs = set(sp_df["accession"].astype(str))
    sp_pairs_df = pd.read_csv(SPIKE_PAIRS_CSV)
    decoy_man = pd.read_csv(DECOY_MAN_CSV)
    decoy_accs = set(decoy_man["accession"].astype(str))
    m_dsrna_all = len(dsrna_accs) * (n_target - 1)

    poly_accs, names, self_pairs, sprot_hits, ecs_map, kw_map = step1_build_leakage_filters(decoy_accs)

    # Filter decoy hits
    dec_raw = pd.read_csv(DECOY_HITS_GZ, sep="\t", compression="gzip", header=0, names=DECOY_COLS)
    dec_raw["bits"] = pd.to_numeric(dec_raw["bits"], errors="coerce")
    dec_raw["evalue"] = pd.to_numeric(dec_raw["evalue"], errors="coerce")
    dec_raw["prob"] = pd.to_numeric(dec_raw["prob"], errors="coerce")
    dec_raw = dec_raw.sort_values("bits", ascending=False).drop_duplicates(["query", "target"], keep="first").reset_index(drop=True)
    dec_raw["q_tm"] = dec_raw["q_stratum"].str.split("__", n=1).str[0]
    dec_raw["t_tm"] = dec_raw["t_stratum"].str.split("__", n=1).str[0]
    dec_raw["cov_short"] = compute_span_cov_short(dec_raw["qstart"], dec_raw["qend"], dec_raw["qlen"], dec_raw["tstart"], dec_raw["tend"], dec_raw["tlen"])
    dec_raw["p_fs"] = np.clip(dec_raw["evalue"].to_numpy(np.float64) / float(n_target), 1e-300, 1.0)

    reason_cnt = Counter()
    keep_mask = np.ones(len(dec_raw), dtype=bool)
    for idx, (q, t) in enumerate(zip(dec_raw["query"].astype(str), dec_raw["target"].astype(str))):
        if q in poly_accs or t in poly_accs:
            keep_mask[idx] = False
            reason_cnt["polyprotein"] += 1
            continue
        pk = (q, t) if q < t else (t, q)
        if pk in self_pairs:
            keep_mask[idx] = False
            reason_cnt["mmseqs_self_E1"] += 1
            continue
        sq, st = sprot_hits.get(q), sprot_hits.get(t)
        if sq and st and not sq.isdisjoint(st):
            keep_mask[idx] = False
            reason_cnt["shared_sprot_E1e3"] += 1
            continue
        eq, et = ecs_map.get(q), ecs_map.get(t)
        if eq and et and not eq.isdisjoint(et):
            keep_mask[idx] = False
            reason_cnt["shared_EC"] += 1
            continue
        kq, kt = kw_map.get(q), kw_map.get(t)
        if kq and kt and not kq.isdisjoint(kt):
            keep_mask[idx] = False
            reason_cnt["shared_keyword"] += 1

    dec_clean = dec_raw[keep_mask].copy().reset_index(drop=True)
    clean_man = decoy_man[~decoy_man["accession"].isin(poly_accs)].copy().reset_index(drop=True)
    clean_den = compute_clean_denominators(clean_man)
    clean_den.to_csv(RES_DIR / "clean_denominators.csv", index=False)

    print(f"  Leakage filter removed {int((~keep_mask).sum()):,} / {len(dec_raw):,} directed decoy hits: {dict(reason_cnt)}")
    for trk in TRACKS:
        print(f"\n--- CLEAN TOP 10 {trk} (Fit) [visual homolog check] ---")
        for r in dec_clean[(dec_clean["track"] == trk) & (dec_clean["split"] == "Decoy_Fit")].head(10).itertuples(index=False):
            print(f"  bits={r.bits:6.1f} e={r.evalue:.2e} {r.q_tm:15s} {r.q_realm[:5]}:{r.q_family[:13]:13s} ({names.get(r.query,'')[:30]}) <-> {r.t_realm[:5]}:{r.t_family[:13]:13s} ({names.get(r.target,'')[:30]})")

    # [2/4] Large-N Extreme-Tail E1/E2 GPD Fit on Clean Dual-Realm Decoys
    print("\n=== [2/4] LARGE-N EXTREME-TAIL E1/E2 GPD AUDIT ON CLEAN DECOYS ===")
    models = {}
    audit_rows = []
    json_models = {}
    for trk in TRACKS:
        for tc in TM_CLASSES:
            dsub = clean_den[(clean_den["track"] == trk) & (clean_den["tm_class"] == tc)]
            nf = int(dsub[dsub["split"] == "Decoy_Fit"]["n_total_pairs"].sum())
            nh = int(dsub[dsub["split"] == "Decoy_Holdout"]["n_total_pairs"].sum())
            hsub = dec_clean[(dec_clean["track"] == trk) & (dec_clean["q_tm"] == tc) & (dec_clean["t_tm"] == tc)]
            hf = hsub[hsub["split"] == "Decoy_Fit"]
            hh = hsub[hsub["split"] == "Decoy_Holdout"]

            mdl = fit_gpd_large_n(hf["bits"].to_numpy(), nf, hh["bits"].to_numpy(), nh, seed=42)
            models[(trk, tc)] = mdl
            json_models[f"{trk}::{tc}"] = {k: v for k, v in mdl.items() if k != "pos_fit_sorted"}

            p_fs_h = hh["p_fs"].to_numpy(np.float64)
            p_cal_h = eval_model_fast(hh["bits"].to_numpy(np.float64), mdl)
            p_dual_h = np.maximum(p_fs_h, p_cal_h)
            base_v3 = int(((hh["evalue"] * scale_v3 < BASE_E_THR) & (hh["cov_short"] >= BASE_COV_THR) & (hh["prob"] >= BASE_PROB_THR)).sum())

            row = {
                "track": trk, "tm_class": tc, "n_fit": nf, "n_hits_fit": len(hf),
                "u_bits": round(mdl["u"], 2), "n_exc_fit": mdl["n_exc_fit"], "s_max": round(mdl["s_max_decoy"], 1),
                "c_raw": round(mdl["c_raw"], 3) if np.isfinite(mdl["c_raw"]) else np.nan,
                "c_used": round(mdl["c_used"], 3) if np.isfinite(mdl["c_used"]) else np.nan,
                "refit_E1": int(mdl["refit_exp_E1"]), "scale": round(mdl["scale"], 2) if np.isfinite(mdl["scale"]) else np.nan,
                "KS_p": round(mdl["ks_p_med"], 4) if np.isfinite(mdl["ks_p_med"]) else np.nan,
                "alpha_chk": round(mdl["alpha_check"], 6) if np.isfinite(mdl["alpha_check"]) else np.nan,
                "ratio_chk": round(mdl["ratio_check"], 3) if np.isfinite(mdl["ratio_check"]) else np.nan,
                "GPD_PASS": int(mdl["gpd_pass"]), "ECDF_fb": int(mdl["use_ecdf_fallback"]),
                "p_floor": mdl["p_floor"],
                "untest_dsRNA_A": int(is_untestable_stratum(m_dsrna_all, mdl["p_floor"], TIER_A_Q)),
                "base_v3_fpr": base_v3 / max(nh, 1),
            }
            for al in ALPHA_LEVELS:
                tag = f"{al:.0e}".replace("-0", "-")
                row[f"fs_infl_{tag}"] = (float(np.sum(p_fs_h <= al)) / max(nh, 1)) / al
                row[f"cal_ratio_{tag}"] = (float(np.sum(p_dual_h <= al)) / max(nh, 1)) / al
            audit_rows.append(row)

    aud_df = pd.DataFrame(audit_rows)
    aud_df.to_csv(RES_DIR / "V2_04_05b_clean_gpd_audit.csv", index=False)
    (RES_DIR / "V2_04_05b_clean_gpd_models.json").write_text(json.dumps(json_models, indent=2), encoding="utf-8")

    print(aud_df[["track", "tm_class", "n_fit", "u_bits", "n_exc_fit", "s_max", "c_raw", "c_used", "refit_E1", "KS_p", "alpha_chk", "ratio_chk", "GPD_PASS", "p_floor", "untest_dsRNA_A"]].to_string(index=False))
    print("\n--- Clean Holdout Inflation: Native Foldseek E/N_db vs Clean MemFoldCalib ---")
    print(aud_df[["track", "tm_class", "fs_infl_1e-2", "fs_infl_1e-3", "fs_infl_1e-4", "cal_ratio_1e-3", "cal_ratio_1e-4", "base_v3_fpr"]].to_string(index=False))

    # [3/4] Preview Frozen Viral Spike-In & Cross-Phylum dsRNA under Clean Dual-Realm Models
    print("\n=== [3/4] PREVIEW: VIRAL SPIKE-IN & CROSS-PHYLUM dsRNA UNDER CLEAN MODELS ===")
    tb_q = {acc: (assign_tm_class(len(pred_to_tm_spans(pred))), pred_to_tm_spans(pred)) for acc, (_, pred) in parse_tmbed_pred(Q_TMBED_PRED).items()}
    q_tm_map = {a: tb_q.get(a, ("0TM", []))[0] for a in dsrna_accs.union(spike_accs)}

    # Load taxonomy for x-phylum check
    acc_to_key, key_to_taxid = {}, {}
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
    n_non_duplo = sum(1 for a in conf_df[conf_df["is_hc_af2"] == 1]["rep_accession"].astype(str) if key_to_taxid.get(acc_to_key.get(a, ""), "") not in duplo_taxids)
    m_dsrna_xp = len(dsrna_accs) * n_non_duplo

    # Stream dsRNA Pass-1 preview (keep p_cons <= 1e-4 for fast BH + inspection)
    ds_kept = []
    for chunk in pd.read_csv(DSRNA_HITS_GZ, sep="\t", compression="gzip", chunksize=CHUNK_SIZE, header=0, names=COLS_12):
        q_arr = chunk["query"].astype(str).to_numpy()
        bits_arr = chunk["bits"].to_numpy(np.float64)
        ev_arr = chunk["evalue"].to_numpy(np.float64)
        p_fs = np.clip(ev_arr / float(n_target), 1e-300, 1.0)
        q_tm = np.array([q_tm_map.get(q, "0TM") for q in q_arr], dtype=object)
        p_c = np.maximum(p_fs, np.maximum(
            eval_by_tm_class(bits_arr, q_tm, models, "Track1_CrossRealm"),
            eval_by_tm_class(bits_arr, q_tm, models, "Track2_WithinRealm_CrossFamily"),
        ))
        m_k = p_c <= 1e-4
        if np.any(m_k):
            sub = chunk.loc[m_k].copy()
            sub["cov_short"] = compute_span_cov_short(sub["qstart"], sub["qend"], sub["qlen"], sub["tstart"], sub["tend"], sub["tlen"])
            sub["p_cons_qside"] = p_c[m_k]
            sub["is_xphylum"] = [int(key_to_taxid.get(acc_to_key.get(t, ""), "") not in duplo_taxids) for t in sub["target"].astype(str)]
            ds_kept.append(sub)
    ds_df = pd.concat(ds_kept, ignore_index=True) if ds_kept else pd.DataFrame()
    if len(ds_df):
        ds_df = ds_df.sort_values("bits", ascending=False).drop_duplicates(["query", "target"], keep="first").reset_index(drop=True)
        p_star_all = bh_p_star(ds_df["p_cons_qside"].to_numpy(), m_dsrna_all, TIER_A_Q)
        xp_sub = ds_df[ds_df["is_xphylum"] == 1].copy()
        p_star_xp = bh_p_star(xp_sub["p_cons_qside"].to_numpy(), m_dsrna_xp, TIER_A_Q)
        xp_pass = xp_sub[(xp_sub["p_cons_qside"] <= p_star_xp) & (xp_sub["cov_short"] >= COV_SHORT_THR)].sort_values("p_cons_qside")
        print(f"  Clean REAL dsRNA BH p* (q<=0.01): ALL = {p_star_all:.3e} | X-Phylum = {p_star_xp:.3e}")
        print(f"  Clean X-Phylum hits (q<=0.01, cov>=0.60, q-side preview): {len(xp_pass):,} (uniq queries={xp_pass['query'].nunique()}, uniq targets={xp_pass['target'].nunique()})")
        xp_pass.to_csv(RES_DIR / "V2_04_05b_preview_dsrna_xphylum_qside.csv", index=False)
    else:
        p_star_all, p_star_xp = 0.0, 0.0

    # Viral spike-in evaluation at clean p* & 1%/0.1% prevalence vs BFVD v3 baseline
    sp_pair_lookup = {}
    for r in sp_pairs_df.itertuples(index=False):
        sp_pair_lookup[(str(r.acc_1), str(r.acc_2))] = r.sfam_id
        sp_pair_lookup[(str(r.acc_2), str(r.acc_1))] = r.sfam_id
    sp_pos = {}
    for chunk in pd.read_csv(SPIKE_HITS_GZ, sep="\t", compression="gzip", chunksize=CHUNK_SIZE, header=0, names=COLS_12):
        qa = chunk["query"].astype(str).to_numpy()
        ta = chunk["target"].astype(str).to_numpy()
        for i in range(len(chunk)):
            pk = (qa[i], ta[i])
            if pk in sp_pair_lookup:
                bv = float(chunk["bits"].iat[i])
                if pk not in sp_pos or bv > sp_pos[pk]["bits"]:
                    sp_pos[pk] = {
                        "sfam": sp_pair_lookup[pk], "bits": bv, "evalue": float(chunk["evalue"].iat[i]),
                        "prob": float(chunk["prob"].iat[i]),
                        "cov_short": float(compute_span_cov_short(chunk["qstart"].iat[i], chunk["qend"].iat[i], chunk["qlen"].iat[i], chunk["tstart"].iat[i], chunk["tend"].iat[i], chunk["tlen"].iat[i])),
                    }
    sp_rows = []
    for r in sp_pairs_df.itertuples(index=False):
        for q, t in ((str(r.acc_1), str(r.acc_2)), (str(r.acc_2), str(r.acc_1))):
            h = sp_pos.get((q, t))
            if not h:
                sp_rows.append({"sfam_id": r.sfam_id, "query": q, "target": t, "found_E6": 0, "bits": 0.0, "evalue": 1e3, "prob": 0.0, "cov_short": 0.0, "p_cons": 1.0})
            else:
                qt, tt = q_tm_map.get(q, "0TM"), q_tm_map.get(t, "0TM")
                ps = [min(1.0, max(1e-300, h["evalue"] / float(n_target)))]
                for trk in TRACKS:
                    ps.append(float(eval_model_fast(np.array([h["bits"]]), models[(trk, qt)])[0]))
                    ps.append(float(eval_model_fast(np.array([h["bits"]]), models[(trk, tt)])[0]))
                sp_rows.append({"sfam_id": r.sfam_id, "query": q, "target": t, "found_E6": 1, "bits": h["bits"], "evalue": h["evalue"], "prob": h["prob"], "cov_short": h["cov_short"], "p_cons": max(ps)})
    sp_ev = pd.DataFrame(sp_rows)

    # Clean Holdout scaled prevalence (1% & 0.1%)
    dh = dec_clean[dec_clean["split"] == "Decoy_Holdout"].copy()
    nh_tot = int(clean_den[clean_den["split"] == "Decoy_Holdout"]["n_total_pairs"].sum())
    dh_p = np.maximum(dh["p_fs"].to_numpy(), np.maximum(
        eval_by_tm_class(dh["bits"].to_numpy(), dh["q_tm"].to_numpy(), models, "Track1_CrossRealm"),
        eval_by_tm_class(dh["bits"].to_numpy(), dh["t_tm"].to_numpy(), models, "Track2_WithinRealm_CrossFamily"),
    ))
    p1 = bh_p_star_scaled_null(sp_ev["p_cons"].to_numpy(), dh_p, (len(sp_ev) * 99.0) / max(nh_tot, 1), nh_tot, TIER_A_Q)
    p01 = bh_p_star_scaled_null(sp_ev["p_cons"].to_numpy(), dh_p, (len(sp_ev) * 999.0) / max(nh_tot, 1), nh_tot, TIER_A_Q)
    base_v3 = ((sp_ev["evalue"] * scale_v3 < BASE_E_THR) & (sp_ev["cov_short"] >= BASE_COV_THR) & (sp_ev["prob"] >= BASE_PROB_THR)).to_numpy()
    h_base_v3_fpr = float(((dh["evalue"] * scale_v3 < BASE_E_THR) & (dh["cov_short"] >= BASE_COV_THR) & (dh["prob"] >= BASE_PROB_THR)).sum()) / max(nh_tot, 1)

    comp = []
    for lbl, pth in [("Clean_Real_XPhylum_pStar", p_star_xp), ("Clean_Real_All_pStar", p_star_all), ("Clean_Prev_1.0pct", p1), ("Clean_Prev_0.1pct", p01)]:
        mk = ((sp_ev["p_cons"] <= pth) & (sp_ev["cov_short"] >= COV_SHORT_THR)).to_numpy()
        fp = int(np.sum((dh["cov_short"].to_numpy() >= COV_SHORT_THR) & (dh_p <= pth)))
        comp.append({"method": lbl, "p_star": pth, "TP_of_306": int(mk.sum()), "TPR_end2end": float(mk.mean()), "TPR_given_E6": float(mk[sp_ev["found_E6"] == 1].mean()), "clean_holdout_FP": fp, "clean_holdout_FPR": fp / max(nh_tot, 1), "delta_vs_base_v3_pp": 100.0 * (float(mk.mean()) - float(base_v3.mean()))})
    comp.append({"method": "Community_Baseline_BFVDv3_5.78M", "p_star": np.nan, "TP_of_306": int(base_v3.sum()), "TPR_end2end": float(base_v3.mean()), "TPR_given_E6": float(base_v3[sp_ev["found_E6"] == 1].mean()), "clean_holdout_FP": int(round(h_base_v3_fpr * nh_tot)), "clean_holdout_FPR": h_base_v3_fpr, "delta_vs_base_v3_pp": 0.0})
    comp_df = pd.DataFrame(comp)
    comp_df.to_csv(RES_DIR / "V2_04_05b_clean_spikein_vs_baseline.csv", index=False)
    print("\n--- Clean E5 / Gate 10 Preview (306 directed viral spike-in pairs vs Clean Holdout) ---")
    print(comp_df.to_string(index=False))

    # [4/4] SHA-256
    sha_tsv = RES_DIR / "V2_04_05b_SHA256.tsv"
    with sha_tsv.open("w", encoding="utf-8") as fh:
        for p in sorted([Path(__file__).resolve(), *RES_DIR.glob("*.csv"), *RES_DIR.glob("*.json")]):
            rel = p.relative_to(NEW_ROOT) if NEW_ROOT in p.parents else p
            fh.write(f"{sha256_file(p)}\t{rel}\n")
    print(f"\n[DONE] Clean leakage-audit & extreme-tail GPD check saved -> {RES_DIR}")


if __name__ == "__main__":
    main()
