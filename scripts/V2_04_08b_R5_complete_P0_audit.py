#!/usr/bin/env python3
"""
V2_04_08b_R5_complete_P0_audit.py
Complete Round-5 Option A P0 Raw Audit Suite (ZERO new Foldseek searches!).

Fixes the V2_04_08a zero-hit decoy node lookup (`tm_class` loaded from decoy manifest /
*tmbed*.pred / exact check vs clean_denominators.csv), then generates ALL raw auditable CSVs
needed for Option A manuscript reconstruction & Round-5 external re-review:
  1. R5_01_ndb_and_pair_flow_accounting.csv       (P0-4, P0-5)
  2. R5_02_pstar_and_length_domain_calibration.csv (P0-1, P0-2, P0-6)
  3. R5_03_joint_rules_and_spikein_audit.csv       (Q3, P0-3, P0-10)
  4. R5_04_recall_vs_fpr_curve.csv                 (Q3, P0-10)
  5. R5_05_same_standard_ks_D_and_quantiles.csv    (P0-7)
  6. R5_06_part1_CIs_fdr_and_baseline_infl.csv     (P0-11, S8, N6, N7)
  7. R5_06b_part1_table1_with_CIs.csv              (P0-11, S9)
  8. R5_07_discovery_overlap_summary.csv           (P0-8)
  9. R5_07b_panel200_full_audit.csv                (P0-8, N16, N17, S6)
 10. V2_04_08b_SHA256.tsv

Also copies all R5_*.csv + V2_04_08b_SHA256.tsv -> paperA_figures/r5_audit_csvs/
"""

from __future__ import annotations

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
from scipy.stats import binomtest, chi2, genpareto, kstest

from memfoldcalib.calibration import bh_fdr, evaluate_stratum_pvals, expand_fit_scores, fit_gpd_tail_model

# ----------------------------- PATHS & CONSTANTS -----------------------------
NEW_ROOT = Path("/data/em_bioinfo/duplornaviricota_cross_order")
P1_ROOT = NEW_ROOT / "v2_03_definitive_benchmark"
META_TSV = Path("/data/em_bioinfo/databases/bfvd/unpacked/bfvd_v3_metadata.tsv")
BFVD_DIR = Path("/data/em_bioinfo/databases/bfvd/unpacked/bfvd_foldseekdb")
BFVD_DB = BFVD_DIR / "bfvd"

OUT_ROOT = NEW_ROOT / "v2_04_bfvd_preregistered"
PREP_DIR = OUT_ROOT / "prep"
RUN_DIR = OUT_ROOT / "confirmatory_run"
S2_DIR = OUT_ROOT / "stage2_calibration_results"
S2B_DIR = OUT_ROOT / "stage2b_clean_null_audit"
S2C_DIR = OUT_ROOT / "stage2c_external_transfer"
S3_DIR = OUT_ROOT / "stage3_gate5_gate8_audit"
RES_DIR = OUT_ROOT / "stage4_r5_pstar_diagnostic"
SYNC_DIR = NEW_ROOT / "paperA_figures/r5_audit_csvs"

TARGET_IDX = RUN_DIR / "dbs/target_hc_nr30_conf_db.index"
ALN_ALL_TSV = RUN_DIR / "aln_all.tsv"
DECOY_MAN_CSV = RUN_DIR / "decoy_pool_manifest.csv"
DECOY_HITS_GZ = RUN_DIR / "hits_decoys_dual_realm.tsv.gz"
SPIKE_HITS_GZ = RUN_DIR / "hits_spikein_viral.tsv.gz"
DSRNA_HITS_GZ = RUN_DIR / "hits_dsrna_queries.tsv.gz"
TAX_LIN_TSV = RUN_DIR / "taxid_lineages.tsv"
Q_TMBED_PRED = S2_DIR / "query_749_full_tmbed.pred"

CLEAN_DEN_CSV = S2B_DIR / "clean_denominators.csv"
SELF_MM_TSV = S2B_DIR / "mm_dbs/decoy_self_mm.tsv"
SPROT_MM_TSV = S2B_DIR / "mm_dbs/decoy_vs_sprot.tsv"
SPROT_DB = S2B_DIR / "mm_dbs/sprot_db"
S2B_GPD_CSV = S2B_DIR / "V2_04_05b_clean_gpd_audit.csv"
CAND_CSV = S2C_DIR / "V2_04_06_dsrna_xphylum_transfer_candidates.csv"
PANEL_CSV = S3_DIR / "V2_04_07_verified_panel_gate5_gate8.csv"
PRETRAINED_JSON = NEW_ROOT / "memfoldcalib/memfoldcalib/data/afdb5layer_fs2_models.json"

CONF_TSV = PREP_DIR / "V2_04_confirmatory_99pct_nr30.tsv"
QUERY_CSV = PREP_DIR / "V2_04_query_manifest.csv"
SPIKE_CSV = PREP_DIR / "V2_04_spikein_viral_manifest.csv"
SPIKE_PAIRS_CSV = PREP_DIR / "V2_04_spikein_viral_pairs.csv"

# Part I frozen inputs
P1_MAN_R4 = P1_ROOT / "eval_r1_r7/V2_03e_manifest_r4_audited.csv"
P1_CAL_MAIN = P1_ROOT / "eval_r1_r7/V2_03e_R1_caliper_main_benchmark.csv"
P1_ORIG_TSV = P1_ROOT / "eval_r8_decoy_comparison/raw_tsv/fs2_orig_vs_orig.tsv"
P1_PAIRS = P1_ROOT / "eval_ablation/V2_03d_02_all_pairs_ablation.csv"
P1_5P_CSV = P1_ROOT / "eval_r8_reseek/V2_03f_04_5paradigm_benchmark.csv"
P1_RS_CAL = P1_ROOT / "eval_r8_reseek/V2_03f_04_reseek_pvalue_calibration_audit.csv"
P1_DECOY_CMP = P1_ROOT / "eval_r8_decoy_comparison/V2_03f_03_calibration_fpr_audit.csv"
P1_B3_CSV = OUT_ROOT / "part1_dryrun_v313/V2_04_00c_E1_E2_B3_gpd_exp_refit.csv"

COLS_12 = ["query", "target", "qstart", "qend", "qlen", "tstart", "tend", "tlen", "alnlen", "bits", "evalue", "prob"]
DECOY_COLS = COLS_12 + ["split", "track", "q_realm", "t_realm", "q_family", "t_family", "q_stratum", "t_stratum"]

N_BFVD_V3 = 5776417
P_STAR_REAL = 3.785e-6
ALPHA_GRID = (1e-3, 1e-4, 1e-5, P_STAR_REAL, 1e-6)
FPR_GRID = (1e-6, 3e-6, 1e-5, 3e-5, 1e-4, 1e-3)
TM_CLASSES = ("0TM", "1TM", "2TM", "Polytopic_ge3TM")
N_BOOT = 1000
CHUNK_SIZE = 1_000_000
THREADS = 32

BASE_E_THR = 1e-3
BASE_COV_THR = 0.50
BASE_PROB_THR = 0.50
COV_60_THR = 0.60
MMSEQS_BIN = shutil.which("mmseqs") or "mmseqs"

EC_RE = re.compile(r"\bEC\s*(\d+\.\d+\.\d+\.\d+)\b", re.IGNORECASE)
HALLMARK_KW = (
    "dna polymerase", "rna-directed rna polymerase", "rna-dependent rna polymerase", "rdrp",
    "helicase", "methyltransferase", "guanylyltransferase", "protease", "proteinase", "peptidase",
    "integrase", "rnase h", "ribonuclease", "dutpase", "2og-fe", "oxygenase", "hydroxylase",
    "kinase", "reductase", "terminase", "primase", "ligase", "nuclease", "hydrolase",
    "capsid", "coat protein", "glycoprotein", "portal protein", "tail fiber", "lysin", "endolysin",
)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 22), b""):
            h.update(chunk)
    return h.hexdigest()


def fast_count_lines(path: Path) -> int:
    n = 0
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 23), b""):
            n += chunk.count(b"\n")
    return n


def compute_span_cov_short(qstart, qend, qlen, tstart, tend, tlen) -> np.ndarray:
    qs, qe, ql = np.asarray(qstart, np.float64), np.asarray(qend, np.float64), np.asarray(qlen, np.float64)
    ts, te, tl = np.asarray(tstart, np.float64), np.asarray(tend, np.float64), np.asarray(tlen, np.float64)
    qspan = np.maximum(0.0, qe - qs + 1.0)
    tspan = np.maximum(0.0, te - ts + 1.0)
    return np.where(ql <= tl, qspan / np.maximum(ql, 1.0), tspan / np.maximum(tl, 1.0))


def exact_poisson_rate_ci(k: int, n: int) -> tuple[float, float, float]:
    if n <= 0:
        return float("nan"), float("nan"), float("nan")
    rate = k / float(n)
    if k == 0:
        return rate, 0.0, float(chi2.ppf(0.95, 2) / (2.0 * n))
    return rate, float(chi2.ppf(0.025, 2 * k) / (2.0 * n)), float(chi2.ppf(0.975, 2 * (k + 1)) / (2.0 * n))


def parse_tmbed_classes(pred_path: Path) -> dict[str, str]:
    out: dict[str, str] = {}
    lines = [ln.strip() for ln in pred_path.read_text(encoding="utf-8", errors="replace").splitlines() if ln.strip()]
    i = 0
    while i + 2 < len(lines):
        if lines[i].startswith(">"):
            rid = lines[i][1:].split()[0]
            pred = lines[i + 2]
            n_tm, in_sp = 0, False
            for ch in pred:
                if ch in ("H", "h", "B", "b") and not in_sp:
                    n_tm += 1
                    in_sp = True
                elif ch not in ("H", "h", "B", "b"):
                    in_sp = False
            out[rid] = "0TM" if n_tm <= 0 else ("1TM" if n_tm == 1 else ("2TM" if n_tm == 2 else "Polytopic_ge3TM"))
            i += 3
        else:
            i += 1
    return out


def eval_model_fast(bits: np.ndarray, mdl: dict, fit_sorted: np.ndarray, enforce_floor: bool = True) -> np.ndarray:
    s = np.asarray(bits, dtype=np.float64)
    if len(s) == 0:
        return np.array([], dtype=np.float64)
    n_fit = len(fit_sorted)

    def _ecdf(vals: np.ndarray) -> np.ndarray:
        idx = np.searchsorted(fit_sorted, vals, side="left")
        return np.clip((n_fit - idx + 1.0) / (float(n_fit) + 1.0), 1e-300, 1.0)

    if mdl.get("use_ecdf_fallback", True):
        return _ecdf(s)
    u, tail_frac, c_shape, scale = float(mdl["u"]), float(mdl["tail_frac"]), float(mdl["c_shape"]), float(mdl["scale"])
    p_floor = float(mdl["p_floor"]) if enforce_floor else 1e-300
    out = np.ones(len(s), dtype=np.float64)
    above = s > u
    if np.any(above):
        sf = genpareto.sf(s[above] - u, c_shape, loc=0.0, scale=scale)
        out[above] = np.clip(tail_frac * sf, p_floor, 1.0)
    if np.any(~above):
        out[~above] = np.maximum(_ecdf(s[~above]), p_floor)
    return out


def len_cat_idx(length: int) -> int:
    if length < 45:
        return 0
    if length <= 250:
        return 1
    return 2


def partition_den_from_rc(sr: np.ndarray, dom_key: str) -> float:
    """Compute exact directed cross-realm denominator from (n_realms, 3) weight table."""
    sc = sr.sum(axis=0)  # (3,)
    def _cross(c1: int, c2: int) -> float:
        return float(sc[c1] * sc[c2] - np.sum(sr[:, c1] * sr[:, c2]))
    if dom_key == "All_Lengths":
        s_r = sr.sum(axis=1)
        s_tot = float(s_r.sum())
        return float(s_tot * s_tot - np.sum(s_r * s_r))
    if dom_key == "InDomain_45_250aa":
        return _cross(1, 1)
    if dom_key == "OutOfDomain_Mixed_45_250_vs_gt250":
        return 2.0 * _cross(1, 2)
    if dom_key == "OutOfDomain_gt250aa":
        return _cross(2, 2)
    if dom_key == "OutOfDomain_Any_lt45aa":
        return _cross(0, 0) + 2.0 * _cross(0, 1) + 2.0 * _cross(0, 2)
    raise ValueError(f"Unknown dom_key: {dom_key}")


def exact_partition_den(node_list: list[str], node_realm: dict[str, str], node_len: dict[str, int], dom_key: str) -> int:
    realms = sorted(set(node_realm[a] for a in node_list))
    if len(realms) < 2:
        return 0
    rmap = {r: i for i, r in enumerate(realms)}
    sr = np.zeros((len(realms), 3), dtype=np.float64)
    for a in node_list:
        sr[rmap[node_realm[a]], len_cat_idx(node_len[a])] += 1.0
    return max(0, int(round(partition_den_from_rc(sr, dom_key))))


def sparse_partition_node_boot(
    node_list: list[str], node_realm: dict[str, str], node_len: dict[str, int],
    hit_q: np.ndarray, hit_t: np.ndarray, dom_key: str,
    n_boot: int = N_BOOT, seed: int = 2026,
) -> tuple[float, float]:
    n_nodes = len(node_list)
    if n_nodes < 2:
        return float("nan"), float("nan")
    nmap = {acc: i for i, acc in enumerate(node_list)}
    realms = sorted(set(node_realm[a] for a in node_list))
    if len(realms) < 2:
        return float("nan"), float("nan")
    rmap = {r: i for i, r in enumerate(realms)}
    n_r = len(realms)
    rc_idx = np.array([rmap[node_realm[a]] * 3 + len_cat_idx(node_len[a]) for a in node_list], dtype=np.int32)
    ok = [(q in nmap and t in nmap) for q, t in zip(hit_q, hit_t)]
    hq = np.array([nmap[q] for q, fl in zip(hit_q, ok) if fl], dtype=np.int32)
    ht = np.array([nmap[t] for t, fl in zip(hit_t, ok) if fl], dtype=np.int32)

    rng = np.random.default_rng(seed)
    boots = np.empty(n_boot, dtype=np.float64)
    for b in range(n_boot):
        w = np.bincount(rng.integers(0, n_nodes, size=n_nodes), minlength=n_nodes).astype(np.float64)
        sr = np.bincount(rc_idx, weights=w, minlength=n_r * 3).reshape(n_r, 3)
        den = partition_den_from_rc(sr, dom_key)
        if den <= 0.0:
            boots[b] = np.nan
        elif len(hq) == 0:
            boots[b] = 0.0
        else:
            boots[b] = float(np.sum(w[hq] * w[ht])) / den
    boots = boots[np.isfinite(boots)]
    return (float(np.quantile(boots, 0.025)), float(np.quantile(boots, 0.975))) if len(boots) else (float("nan"), float("nan"))


def exact_cross_realm_den(node_list: list[str], node_realm: dict[str, str], pair_excl: int = 0) -> int:
    rc = Counter(node_realm[a] for a in node_list)
    tot = sum(rc.values())
    raw = sum(v * (tot - v) for v in rc.values())
    return max(0, int(raw - pair_excl))


def sparse_cross_realm_node_boot(
    node_list: list[str], node_realm: dict[str, str],
    hit_q: np.ndarray, hit_t: np.ndarray,
    n_boot: int = N_BOOT, seed: int = 2026,
) -> tuple[float, float]:
    n_nodes = len(node_list)
    if n_nodes < 2:
        return float("nan"), float("nan")
    nmap = {acc: i for i, acc in enumerate(node_list)}
    realms = sorted(set(node_realm[a] for a in node_list))
    if len(realms) < 2:
        return float("nan"), float("nan")
    rmap = {r: i for i, r in enumerate(realms)}
    r_idx = np.array([rmap[node_realm[a]] for a in node_list], dtype=np.int32)
    ok = [(q in nmap and t in nmap) for q, t in zip(hit_q, hit_t)]
    hq = np.array([nmap[q] for q, fl in zip(hit_q, ok) if fl], dtype=np.int32)
    ht = np.array([nmap[t] for t, fl in zip(hit_t, ok) if fl], dtype=np.int32)

    rng = np.random.default_rng(seed)
    boots = np.empty(n_boot, dtype=np.float64)
    n_r = len(realms)
    for b in range(n_boot):
        w = np.bincount(rng.integers(0, n_nodes, size=n_nodes), minlength=n_nodes).astype(np.float64)
        sr = np.array([w[r_idx == ri].sum() for ri in range(n_r)], dtype=np.float64)
        s_tot = sr.sum()
        den = float(s_tot * s_tot - np.sum(sr * sr))
        if den <= 0.0:
            boots[b] = np.nan
        elif len(hq) == 0:
            boots[b] = 0.0
        else:
            boots[b] = float(np.sum(w[hq] * w[ht])) / den
    boots = boots[np.isfinite(boots)]
    return (float(np.quantile(boots, 0.025)), float(np.quantile(boots, 0.975))) if len(boots) else (float("nan"), float("nan"))


def load_decoy_tm_map(dec_man: pd.DataFrame, dec_all: pd.DataFrame) -> dict[str, str]:
    tm_map: dict[str, str] = {}
    if "tm_class" in dec_man.columns:
        for r in dec_man[["accession", "tm_class"]].dropna().itertuples(index=False):
            tm_map[str(r.accession)] = str(r.tm_class)
    elif "stratum" in dec_man.columns:
        for r in dec_man[["accession", "stratum"]].dropna().itertuples(index=False):
            tm_map[str(r.accession)] = str(r.stratum).split("__", 1)[0]
    # Supplement from any decoy *tmbed*.pred file in RUN_DIR or S2_DIR
    for d in (RUN_DIR, S2_DIR, S2B_DIR):
        if not d.exists():
            continue
        for fp in sorted(d.glob("*tmbed*.pred")):
            if "query_" in fp.name or "cand_targets" in fp.name:
                continue
            parsed = parse_tmbed_classes(fp)
            if len(parsed) >= 1000:
                print(f"  [TM map] Loaded {len(parsed):,} decoy tmbed classes from {fp.name}")
                for k, v in parsed.items():
                    tm_map.setdefault(k, v)
    # Fallback fill from hit strata
    for r in dec_all[["query", "q_stratum"]].drop_duplicates().itertuples(index=False):
        tm_map.setdefault(str(r.query), str(r.q_stratum).split("__", 1)[0])
    for r in dec_all[["target", "t_stratum"]].drop_duplicates().itertuples(index=False):
        tm_map.setdefault(str(r.target), str(r.t_stratum).split("__", 1)[0])
    return tm_map


def extract_bfvd_fastas(accs: list[str], acc_to_key: dict[str, str], out_fa: Path) -> int:
    keys = [acc_to_key[a] for a in sorted(set(accs)) if a in acc_to_key]
    want = set(keys)
    k2a = {acc_to_key[a]: a for a in set(accs) if a in acc_to_key}
    offsets = {}
    with Path(str(BFVD_DB) + ".index").open("r", encoding="utf-8") as fh:
        for line in fh:
            ps = line.rstrip("\r\n").split("\t")
            if len(ps) >= 3 and ps[0] in want:
                offsets[ps[0]] = (int(ps[1]), int(ps[2]))
    n_w = 0
    with BFVD_DB.open("rb") as fdat, out_fa.open("w", encoding="utf-8") as fout:
        for k in keys:
            if k not in offsets:
                continue
            off, ln = offsets[k]
            fdat.seek(off)
            raw = fdat.read(ln).rstrip(b"\x00\r\n ").decode("ascii", errors="ignore").upper()
            clean = re.sub(r"[^ACDEFGHIKLMNPQRSTVWYX]", "", raw)
            if clean:
                fout.write(f">{k2a[k]}\n{clean}\n")
                n_w += 1
    return n_w


def split_set(val: object) -> set[str]:
    if not isinstance(val, str) or val in ("", "nan", "None"):
        return set()
    return {x.strip() for x in re.split(r"[;,\s]+", val) if x.strip() and x.strip() != "nan"}


def shares_5layer(m1: dict[str, set[str]], m2: dict[str, set[str]]) -> bool:
    for k in ("pfam", "clan", "ipr", "g3d_h", "g3d_t", "ssf"):
        if m1[k] and m2[k] and not m1[k].isdisjoint(m2[k]):
            return True
    return False


def step_part1_audit() -> None:
    print("\n=== [PART I] P0-11: EXPORTING TABLE 1 CIs, EMPIRICAL FDR@BH, & 0-TM BASELINE INFLATION ===")
    # 1. Table 1 with full 95% node-cluster CIs
    df5 = pd.read_csv(P1_5P_CSV)
    df5.to_csv(RES_DIR / "R5_06b_part1_table1_with_CIs.csv", index=False)
    print(f"  [SAVED] R5_06b_part1_table1_with_CIs.csv ({len(df5)} rows)")

    # 2. Exact Real_Topo_Matched_Fit across ALL 4 topologies (incl. 0-TM 2.14% @ 1% / 1.57% @ 0.5%)
    dcmp = pd.read_csv(P1_DECOY_CMP)
    b3 = pd.read_csv(P1_B3_CSV)
    rscal = pd.read_csv(P1_RS_CAL)
    pairs = pd.read_csv(P1_PAIRS)
    rows = []
    exact_hold_counts: dict[str, int] = {}
    for idx_t, t in enumerate(("NEG_0TM", "NEG_1TM", "NEG_2TM", "NEG_4TM")):
        sub_p = pairs[pairs["pair_class"] == t]
        nodes_p = sorted(set(sub_p["id1"].astype(str)).union(set(sub_p["id2"].astype(str))))
        perm_p = np.random.default_rng(9400 + idx_t).permutation(nodes_p)
        hold_set_p = set(perm_p[len(perm_p) // 2:])
        n_hold_exact = int((sub_p["id1"].astype(str).isin(hold_set_p) & sub_p["id2"].astype(str).isin(hold_set_p)).sum())
        exact_hold_counts[t] = n_hold_exact
        d1 = dcmp[(dcmp["tier"] == t) & (dcmp["method"] == "Real_Topo_Matched_Fit") & (dcmp["nominal_FPR"] == 0.01)]
        d05 = dcmp[(dcmp["tier"] == t) & (dcmp["method"] == "Real_Topo_Matched_Fit") & (dcmp["nominal_FPR"] == 0.005)]
        b3r = b3[b3["tier"] == t].iloc[0]
        rsr = rscal[(rscal["mode"] == "fold") & (rscal["tier"] == t)].iloc[0]
        rows.append({
            "tier": t,
            "dryrun_n_hold_undir": n_hold_exact if n_hold_exact > 0 else int(b3r.get("n_hold", b3r.get("n_fit", -1))),
            "dryrun_fs_infl_1e3": float(b3r["fs_p_le_1e3"]) / 1e-3,
            "reseek_n_hold_dir": int(rsr.get("n_hold", rsr.get("n_hold_pairs", -1))),
            "reseek_fold_infl_1e3": float(rsr["rs_infl_1e-3"]),
            "topo_matched_holdout_FPR_at_1pct": float(d1["actual_FPR"].iat[0]) if len(d1) else float("nan"),
            "topo_matched_holdout_FPR_at_0p5pct": float(d05["actual_FPR"].iat[0]) if len(d05) else float("nan"),
            "metric_type": "reference_audit",
            "n_FP_BH01": -1, "n_TP_BH01": -1, "empirical_FDR_BH01": float("nan"), "holdout_FPR_BH01": float("nan"),
        })

    # 3. Recompute exact empirical FDR = FP / (FP + TP) at BH q <= 0.01 (20.4% dry-run prevalence)
    man = pd.read_csv(P1_MAN_R4)
    man = man[man["tm_intact"] == 1].copy()
    neg_man = man[man["role"] == "NEG_REF"].copy()
    ann = {
        str(r.record_id): {
            "pfam": split_set(getattr(r, "pfam_ids", "")),
            "clan": split_set(getattr(r, "pfam_clans", "")),
            "ipr": split_set(getattr(r, "interpro_ids", "")),
            "g3d_h": split_set(getattr(r, "gene3d_h", "")),
            "g3d_t": split_set(getattr(r, "gene3d_t", "")),
            "ssf": split_set(getattr(r, "supfam_ids", "")),
        }
        for r in neg_man.itertuples(index=False)
    }
    odf = pd.read_csv(P1_ORIG_TSV, sep="\t", names=["q", "t", "alnlen", "evalue", "bits"], dtype=str)
    odf["bits"] = pd.to_numeric(odf["bits"], errors="coerce")
    odf["evalue"] = pd.to_numeric(odf["evalue"], errors="coerce")
    odf["q"] = odf["q"].str.replace(r"\.pdb$", "", regex=True)
    odf["t"] = odf["t"].str.replace(r"\.pdb$", "", regex=True)
    emap, bmap = {}, {}
    for r in odf.itertuples(index=False):
        if r.q != r.t and np.isfinite(r.bits) and np.isfinite(r.evalue):
            pk = (r.q, r.t)
            if pk not in bmap or float(r.bits) > bmap[pk]:
                bmap[pk] = float(r.bits)
                emap[pk] = float(r.evalue)

    n_db_p1 = len(man)
    pos_rem = pairs[pairs["pair_class"].str.startswith("POS_REMOTE_")].copy()
    # Build pooled membrane test set matching V2_04_00/00c SEED_BASE=9400
    hold_rows = []
    fit_models = {}
    for idx_t, t in enumerate(("NEG_0TM", "NEG_1TM", "NEG_2TM", "NEG_4TM")):
        nodes = sorted(neg_man[neg_man["tier"] == t]["record_id"].astype(str).unique())
        rng = np.random.default_rng(9400 + idx_t)
        perm = rng.permutation(nodes)
        half = len(perm) // 2
        fn, hn = perm[:half].tolist(), perm[half:].tolist()
        sf = [max(bmap.get((a, b), 0.0), bmap.get((b, a), 0.0)) for i, a in enumerate(fn) for b in fn[i + 1:] if not shares_5layer(ann[a], ann[b])]
        sh = [(a, b, max(bmap.get((a, b), 0.0), bmap.get((b, a), 0.0)), min(emap.get((a, b), 1e3), emap.get((b, a), 1e3))) for i, a in enumerate(hn) for b in hn[i + 1:] if not shares_5layer(ann[a], ann[b])]
        mdl = fit_gpd_tail_model(np.asarray(sf, np.float64), np.asarray([x[2] for x in sh], np.float64), tail_quantiles=(0.98, 0.95, 0.90), seed=42)
        fit_models[t] = mdl
        if t != "NEG_0TM":
            for a, b, bv, ev in sh:
                hold_rows.append({"tier": t, "is_pos": 0, "bits": bv, "evalue": ev})
    # Add POS_REMOTE membrane pairs
    for r in pos_rem.itertuples(index=False):
        t = "NEG_1TM" if "1TM" in str(r.pair_class) else ("NEG_2TM" if "2TM" in str(r.pair_class) else "NEG_4TM")
        bv = max(bmap.get((str(r.id1), str(r.id2)), 0.0), bmap.get((str(r.id2), str(r.id1)), 0.0))
        ev = min(emap.get((str(r.id1), str(r.id2)), 1e3), emap.get((str(r.id2), str(r.id1)), 1e3))
        hold_rows.append({"tier": t, "is_pos": 1, "bits": bv, "evalue": ev})
    hdf = pd.DataFrame(hold_rows)
    hdf["p_fs"] = np.clip(hdf["evalue"].to_numpy(np.float64) / float(n_db_p1), 1e-300, 1.0)
    hdf["p_gpd"] = [float(evaluate_stratum_pvals(np.array([r.bits]), fit_models[r.tier])[0]) for r in hdf.itertuples(index=False)]
    hdf["p_cons"] = np.maximum(hdf["p_fs"].to_numpy(), hdf["p_gpd"].to_numpy())
    hdf["q_fs"] = bh_fdr(hdf["p_fs"].to_numpy())
    hdf["q_cons"] = bh_fdr(hdf["p_cons"].to_numpy())

    prev = float(hdf["is_pos"].mean())
    for m_lbl, qcol in (("Native_FS2_E_div_Ndb", "q_fs"), ("MemFoldCalib_p_cons", "q_cons")):
        tot_fp = int(((hdf["is_pos"] == 0) & (hdf[qcol] <= 0.01)).sum())
        tot_tp = int(((hdf["is_pos"] == 1) & (hdf[qcol] <= 0.01)).sum())
        rows.append({
            "tier": f"POOLED_MEMBRANE_prev{prev*100:.1f}pct",
            "dryrun_n_hold_undir": int((hdf["is_pos"] == 0).sum()),
            "dryrun_fs_infl_1e3": float("nan"), "reseek_n_hold_dir": -1, "reseek_fold_infl_1e3": float("nan"),
            "topo_matched_holdout_FPR_at_1pct": float("nan"), "topo_matched_holdout_FPR_at_0p5pct": float("nan"),
            "metric_type": m_lbl, "n_FP_BH01": tot_fp, "n_TP_BH01": tot_tp,
            "empirical_FDR_BH01": tot_fp / max(tot_fp + tot_tp, 1),
            "holdout_FPR_BH01": tot_fp / max(int((hdf["is_pos"] == 0).sum()), 1),
        })
        for t in ("NEG_1TM", "NEG_2TM", "NEG_4TM"):
            sub = hdf[hdf["tier"] == t]
            fp = int(((sub["is_pos"] == 0) & (sub[qcol] <= 0.01)).sum())
            tp = int(((sub["is_pos"] == 1) & (sub[qcol] <= 0.01)).sum())
            rows.append({
                "tier": t, "dryrun_n_hold_undir": int((sub["is_pos"] == 0).sum()),
                "dryrun_fs_infl_1e3": float("nan"), "reseek_n_hold_dir": -1, "reseek_fold_infl_1e3": float("nan"),
                "topo_matched_holdout_FPR_at_1pct": float("nan"), "topo_matched_holdout_FPR_at_0p5pct": float("nan"),
                "metric_type": m_lbl, "n_FP_BH01": fp, "n_TP_BH01": tp,
                "empirical_FDR_BH01": fp / max(fp + tp, 1),
                "holdout_FPR_BH01": fp / max(int((sub["is_pos"] == 0).sum()), 1),
            })

    out_df = pd.DataFrame(rows)
    out_df.to_csv(RES_DIR / "R5_06_part1_CIs_fdr_and_baseline_infl.csv", index=False)
    print(out_df[out_df["metric_type"] != "reference_audit"][["tier", "metric_type", "n_FP_BH01", "n_TP_BH01", "empirical_FDR_BH01", "holdout_FPR_BH01"]].to_string(index=False))
    print("\n  [N6 0-TM Real_Topo_Matched_Fit]:")
    print(out_df[out_df["metric_type"] == "reference_audit"][["tier", "dryrun_n_hold_undir", "topo_matched_holdout_FPR_at_1pct", "topo_matched_holdout_FPR_at_0p5pct"]].to_string(index=False))


def step_discovery_and_panel_audit(
    n_target: int, scale_v3: float, acc_to_key: dict[str, str], duplo_taxids: set[str], key_to_taxid: dict[str, str],
) -> None:
    print("\n=== [P0-8 / N16 / N17] DISCOVERY OVERLAP, TRUE NR30 CLUSTERS & SEQUENCE DETECTABILITY ===")
    cand_df = pd.read_csv(CAND_CSV)
    tr_pairs = set(zip(cand_df["query"].astype(str), cand_df["target"].astype(str)))

    # Stream hits_dsrna_queries.tsv.gz for exact Community_Baseline_BFVDv3 cross-phylum pairs
    base_pairs = set()
    for chunk in pd.read_csv(DSRNA_HITS_GZ, sep="\t", compression="gzip", chunksize=CHUNK_SIZE, header=0, names=COLS_12):
        ev3 = chunk["evalue"].to_numpy(np.float64) * scale_v3
        pr = chunk["prob"].to_numpy(np.float64)
        cov = compute_span_cov_short(chunk["qstart"], chunk["qend"], chunk["qlen"], chunk["tstart"], chunk["tend"], chunk["tlen"])
        mk = (ev3 < BASE_E_THR) & (cov >= BASE_COV_THR) & (pr >= BASE_PROB_THR)
        if np.any(mk):
            sub = chunk.loc[mk, ["query", "target"]]
            for q, t in zip(sub["query"].astype(str), sub["target"].astype(str)):
                if key_to_taxid.get(acc_to_key.get(t, ""), "") not in duplo_taxids:
                    base_pairs.add((q, t))

    only_tr = tr_pairs - base_pairs
    only_bs = base_pairs - tr_pairs
    both = tr_pairs & base_pairs
    cand_df["_pk"] = list(zip(cand_df["query"].astype(str), cand_df["target"].astype(str)))
    cand_df["_is_0tm"] = (cand_df["q_tm_class"].astype(str) == "0TM") & (cand_df["t_tm_class"].astype(str) == "0TM")
    cand_df["_any_gt250"] = (pd.to_numeric(cand_df["qlen"], errors="coerce") > 250) | (pd.to_numeric(cand_df["tlen"], errors="coerce") > 250)
    cand_df["_bits"] = pd.to_numeric(cand_df["bits"], errors="coerce")
    cand_df["_prob"] = pd.to_numeric(cand_df["prob"], errors="coerce")
    cand_df["_ev3"] = pd.to_numeric(cand_df["evalue"], errors="coerce") * scale_v3

    def _cand_stats(sub_df: pd.DataFrame) -> dict[str, float]:
        if len(sub_df) == 0:
            return {
                "frac_0TM": np.nan, "frac_any_gt250aa": np.nan,
                "median_bits": np.nan, "median_prob": np.nan, "median_evalue_v3": np.nan,
            }
        return {
            "frac_0TM": float(sub_df["_is_0tm"].mean()),
            "frac_any_gt250aa": float(sub_df["_any_gt250"].mean()),
            "median_bits": float(sub_df["_bits"].median()),
            "median_prob": float(sub_df["_prob"].median()),
            "median_evalue_v3": float(sub_df["_ev3"].median()),
        }

    nan_stats = {
        "frac_0TM": np.nan, "frac_any_gt250aa": np.nan,
        "median_bits": np.nan, "median_prob": np.nan, "median_evalue_v3": np.nan,
    }
    ov_df = pd.DataFrame([
        {"category": "Transfer_Candidates_Total", "n_directed_pairs": len(tr_pairs), **_cand_stats(cand_df)},
        {"category": "Community_Baseline_BFVDv3_Total", "n_directed_pairs": len(base_pairs), **nan_stats},
        {"category": "Both_Transfer_and_Baseline", "n_directed_pairs": len(both), **_cand_stats(cand_df[cand_df["_pk"].isin(both)])},
        {"category": "Transfer_Only_Not_In_Baseline", "n_directed_pairs": len(only_tr), **_cand_stats(cand_df[cand_df["_pk"].isin(only_tr)])},
        {"category": "Baseline_Only_Not_In_Transfer", "n_directed_pairs": len(only_bs), **nan_stats},
    ])
    ov_df.to_csv(RES_DIR / "R5_07_discovery_overlap_summary.csv", index=False)
    print(ov_df.to_string(index=False))

    # True query-specific independent nr30 target cluster count (fixes N17 UNASSIGNED bucket bug!)
    qfam_cnt = cand_df.groupby(["query", "t_realm", "t_family"])["target"].nunique().to_dict()
    panel = pd.read_csv(PANEL_CSV)
    panel["in_community_baseline"] = [int((str(q), str(t)) in base_pairs) for q, t in zip(panel["query"], panel["target"])]
    panel["true_query_indep_nr30_clusters"] = [
        int(qfam_cnt.get((str(q), str(tr), str(tf)), 0))
        for q, tr, tf in zip(panel["query"], panel["t_realm"], panel["t_family"])
    ]

    # Sequence detectability check on 200-pair panel via MMseqs2 (-s 7.5 -e 1e-3)
    tmp_dir = RES_DIR / "tmp_panel_mm"
    shutil.rmtree(tmp_dir, ignore_errors=True)
    tmp_dir.mkdir(parents=True, exist_ok=True)
    q_fa, t_fa = tmp_dir / "q.fa", tmp_dir / "t.fa"
    out_p_tsv = tmp_dir / "q_vs_t.tsv"
    extract_bfvd_fastas(panel["query"].astype(str).tolist(), acc_to_key, q_fa)
    extract_bfvd_fastas(panel["target"].astype(str).tolist(), acc_to_key, t_fa)
    subprocess.run([
        MMSEQS_BIN, "easy-search", str(q_fa), str(t_fa), str(out_p_tsv), str(tmp_dir / "w1"),
        "-s", "7.5", "-e", "1e-3", "--threads", str(THREADS), "-v", "0"
    ], check=True)
    seq_best: dict[tuple[str, str], tuple[float, float]] = {}
    if out_p_tsv.exists():
        for line in out_p_tsv.read_text(encoding="utf-8", errors="replace").splitlines():
            ps = line.split("\t")
            if len(ps) >= 11:
                pk = (ps[0], ps[1])
                pid, ev = float(ps[2]), float(ps[10])
                if pk not in seq_best or ev < seq_best[pk][0]:
                    seq_best[pk] = (ev, pid)

    panel["mmseqs_panel_evalue"] = [seq_best.get((str(q), str(t)), (np.nan, np.nan))[0] for q, t in zip(panel["query"], panel["target"])]
    panel["mmseqs_panel_pident"] = [seq_best.get((str(q), str(t)), (np.nan, np.nan))[1] for q, t in zip(panel["query"], panel["target"])]
    panel["seq_detectable_panel_E1e3"] = [int(np.isfinite(x) and x <= 1e-3) for x in panel["mmseqs_panel_evalue"]]
    shutil.rmtree(tmp_dir, ignore_errors=True)

    panel.to_csv(RES_DIR / "R5_07b_panel200_full_audit.csv", index=False)
    for grp, g in panel[panel["PASS_GATE5_GATE8"] == 1].groupby("panel_group"):
        print(
            f"  [PASS_GATE5_8] {grp:24s}: n={len(g):3d} | in_baseline={int(g['in_community_baseline'].sum()):3d} | "
            f"seq_det_E1e3={int(g['seq_detectable_panel_E1e3'].sum()):3d} | "
            f"med_true_clusters={float(g['true_query_indep_nr30_clusters'].median()):.1f}"
        )


def main() -> None:
    RES_DIR.mkdir(parents=True, exist_ok=True)
    SYNC_DIR.mkdir(parents=True, exist_ok=True)
    print("=== [0/6] LOADING FROZEN BFVD v3 CACHES & VERIFIED AFDB5LAYER JSON ===")
    payload = json.loads(PRETRAINED_JSON.read_text(encoding="utf-8"))
    models = payload["models"]
    fit_sorted_map = {tc: expand_fit_scores(models[tc]) for tc in TM_CLASSES}

    n_target_idx = fast_count_lines(TARGET_IDX) if TARGET_IDX.exists() else 0
    conf_df = pd.read_csv(CONF_TSV, sep="\t")
    n_conf_hc = int((conf_df["is_hc_af2"] == 1).sum())
    n_target = n_target_idx if n_target_idx > 0 else n_conf_hc
    scale_v3 = float(N_BFVD_V3) / float(n_target)

    q_df = pd.read_csv(QUERY_CSV)
    dsrna_accs = set(q_df["accession"].astype(str))
    sp_pairs_df = pd.read_csv(SPIKE_PAIRS_CSV)
    dec_man = pd.read_csv(DECOY_MAN_CSV)
    decoy_accs = set(dec_man["accession"].astype(str))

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
    duplo_taxids = set(tax_df[tax_df["lineage"].str.lower().str.contains("duplornaviricota", na=False)]["taxid"])
    conf_hc_accs = set(conf_df[conf_df["is_hc_af2"] == 1]["rep_accession"].astype(str))
    n_non_duplo = sum(1 for a in conf_hc_accs if key_to_taxid.get(acc_to_key.get(a, ""), "") not in duplo_taxids)
    m_dsrna_xp = len(dsrna_accs) * n_non_duplo

    poly_accs, ecs_map, kw_map = set(), {}, {}
    bfvd_len_bins = Counter()
    conf_len_bins = Counter()
    with META_TSV.open("r", encoding="utf-8", errors="replace") as fh:
        for r in csv.DictReader(fh, delimiter="\t"):
            acc = (r.get("accession") or "").strip()
            raw_len = (r.get("length") or "").strip()
            try:
                lv = int(float(raw_len))
            except ValueError:
                lv = -1
            if lv >= 0:
                bk = "lt45aa" if lv < 45 else ("45_250aa" if lv <= 250 else "gt250aa")
                bfvd_len_bins[bk] += 1
                bfvd_len_bins["total"] += 1
                if acc in conf_hc_accs:
                    conf_len_bins[bk] += 1
                    conf_len_bins["total"] += 1
            if acc in decoy_accs:
                nm = (r.get("protein_name") or "").strip().lower()
                if "polyprotein" in nm:
                    poly_accs.add(acc)
                ec = set(EC_RE.findall(nm))
                kw = {k for k in HALLMARK_KW if k in nm}
                if ec:
                    ecs_map[acc] = ec
                if kw:
                    kw_map[acc] = kw
    print(
        f"  [Length bins] BFVD v3 total={bfvd_len_bins['total']:,} "
        f"(<45={bfvd_len_bins['lt45aa']:,}, 45-250={bfvd_len_bins['45_250aa']:,}, "
        f">250={bfvd_len_bins['gt250aa']:,} [{100*bfvd_len_bins['gt250aa']/max(bfvd_len_bins['total'],1):.2f}%])"
    )
    print(
        f"  [Length bins] conf_hc_nr30 total={conf_len_bins['total']:,} "
        f"(<45={conf_len_bins['lt45aa']:,}, 45-250={conf_len_bins['45_250aa']:,}, "
        f">250={conf_len_bins['gt250aa']:,} [{100*conf_len_bins['gt250aa']/max(conf_len_bins['total'],1):.2f}%])"
    )

    self_pairs = set()
    with SELF_MM_TSV.open("r", encoding="utf-8") as fh:
        for line in fh:
            ps = line.split("\t")
            if len(ps) >= 11 and ps[0] != ps[1]:
                a, b = (ps[0], ps[1]) if ps[0] < ps[1] else (ps[1], ps[0])
                self_pairs.add((a, b))
    sprot_hits = defaultdict(set)
    with SPROT_MM_TSV.open("r", encoding="utf-8") as fh:
        for line in fh:
            ps = line.split("\t")
            if len(ps) >= 2:
                sprot_hits[ps[0]].add(ps[1])

    dec_all = pd.read_csv(DECOY_HITS_GZ, sep="\t", compression="gzip", header=0, names=DECOY_COLS)
    n_dec_raw_rows = len(dec_all)
    tm_map_dec = load_decoy_tm_map(dec_man, dec_all)
    dec_man["tm_class"] = [tm_map_dec.get(str(a), "UNKNOWN") for a in dec_man["accession"].astype(str)]
    dec_man["is_poly"] = [int(str(a) in poly_accs) for a in dec_man["accession"].astype(str)]
    dec_man_clean = dec_man[dec_man["is_poly"] == 0].copy()
    dh_hold_nodes = dec_man_clean[dec_man_clean["split"] == "Decoy_Holdout"].copy()
    node_realm = dict(zip(dh_hold_nodes["accession"].astype(str), dh_hold_nodes["realm"].astype(str)))
    node_len = dict(zip(dh_hold_nodes["accession"].astype(str), dh_hold_nodes["length"].astype(int)))
    node_tm = dict(zip(dh_hold_nodes["accession"].astype(str), dh_hold_nodes["tm_class"].astype(str)))

    # Assert exact match against frozen clean_denominators.csv
    clean_den = pd.read_csv(CLEAN_DEN_CSV)
    print("  [Denominator Check vs frozen clean_denominators.csv]:")
    for tc in TM_CLASSES:
        calc_n = exact_cross_realm_den([a for a in dh_hold_nodes["accession"].astype(str) if node_tm[a] == tc], node_realm, 0)
        frz_n = int(clean_den[(clean_den["split"] == "Decoy_Holdout") & (clean_den["track"] == "Track1_CrossRealm") & (clean_den["tm_class"] == tc)]["n_total_pairs"].sum())
        print(f"    - {tc:16s}: nodes={sum(1 for a in dh_hold_nodes['accession'].astype(str) if node_tm[a] == tc):4d} | calc={calc_n:,} | frozen={frz_n:,} | MATCH={calc_n == frz_n}")

    # Filter Track1 Holdout
    t1_all = dec_all[(dec_all["track"] == "Track1_CrossRealm") & (dec_all["split"] == "Decoy_Holdout")].copy()
    t1_all["bits"] = pd.to_numeric(t1_all["bits"], errors="coerce")
    t1_all["evalue"] = pd.to_numeric(t1_all["evalue"], errors="coerce")
    t1_all["prob"] = pd.to_numeric(t1_all["prob"], errors="coerce")
    t1_all = t1_all.sort_values("bits", ascending=False).drop_duplicates(["query", "target"], keep="first").reset_index(drop=True)
    t1_all["q_tm"] = t1_all["q_stratum"].str.split("__", n=1).str[0]
    t1_all["t_tm"] = t1_all["t_stratum"].str.split("__", n=1).str[0]
    t1_all["cov_short"] = compute_span_cov_short(t1_all["qstart"], t1_all["qend"], t1_all["qlen"], t1_all["tstart"], t1_all["tend"], t1_all["tlen"])
    rc = Counter()
    keep = np.ones(len(t1_all), dtype=bool)
    for i, (q, t) in enumerate(zip(t1_all["query"].astype(str), t1_all["target"].astype(str))):
        if q in poly_accs or t in poly_accs:
            keep[i] = False; rc["polyprotein"] += 1
        elif ((q, t) if q < t else (t, q)) in self_pairs:
            keep[i] = False; rc["mmseqs_self_E1"] += 1
        elif (q in sprot_hits and t in sprot_hits and not sprot_hits[q].isdisjoint(sprot_hits[t])):
            keep[i] = False; rc["shared_sprot_E1e3"] += 1
        elif (q in ecs_map and t in ecs_map and not ecs_map[q].isdisjoint(ecs_map[t])):
            keep[i] = False; rc["shared_EC"] += 1
        elif (q in kw_map and t in kw_map and not kw_map[q].isdisjoint(kw_map[t])):
            keep[i] = False; rc["shared_keyword"] += 1
    dh = t1_all[keep].copy().reset_index(drop=True)
    dh["p_fs_309k"] = np.clip(dh["evalue"].to_numpy(np.float64) / float(n_target), 1e-300, 1.0)
    dh["p_tr_q"], dh["p_tr_t"] = 1.0, 1.0
    bd = dh["bits"].to_numpy(np.float64)
    for tc in TM_CLASSES:
        mq, mt = (dh["q_tm"].to_numpy() == tc), (dh["t_tm"].to_numpy() == tc)
        if np.any(mq):
            dh.loc[mq, "p_tr_q"] = eval_model_fast(bd[mq], models[tc], fit_sorted_map[tc], True)
        if np.any(mt):
            dh.loc[mt, "p_tr_t"] = eval_model_fast(bd[mt], models[tc], fit_sorted_map[tc], True)
    dh["p_tr_floor"] = np.maximum(dh["p_fs_309k"].to_numpy(), np.maximum(dh["p_tr_q"].to_numpy(), dh["p_tr_t"].to_numpy()))

    # R5_01: Pair Flow & N_db
    n_aln_all = fast_count_lines(ALN_ALL_TSV) if ALN_ALL_TSV.exists() else -1
    n_spike_rows = sum(len(c) for c in pd.read_csv(SPIKE_HITS_GZ, sep="\t", compression="gzip", usecols=[0], chunksize=CHUNK_SIZE, header=0))
    n_dsrna_rows = sum(len(c) for c in pd.read_csv(DSRNA_HITS_GZ, sep="\t", compression="gzip", usecols=[0], chunksize=CHUNK_SIZE, header=0))
    pair_excl_by_tm = {}
    frz_dens = {}
    for tc in TM_CLASSES:
        frz_dens[tc] = int(clean_den[(clean_den["split"] == "Decoy_Holdout") & (clean_den["track"] == "Track1_CrossRealm") & (clean_den["tm_class"] == tc)]["n_total_pairs"].sum())
        st1 = t1_all[(t1_all["q_tm"] == tc) & (t1_all["t_tm"] == tc)]
        scl = dh[(dh["q_tm"] == tc) & (dh["t_tm"] == tc)]
        np_hit = int(sum((str(q) in poly_accs or str(t) in poly_accs) for q, t in zip(st1["query"], st1["target"])))
        pair_excl_by_tm[tc] = (len(st1) - np_hit) - len(scl)

    named_sum = n_dec_raw_rows + n_spike_rows + n_dsrna_rows
    log_aln_all_total = 205685651
    effective_aln_all = n_aln_all if n_aln_all >= 0 else log_aln_all_total
    residual_aln_all = effective_aln_all - named_sum
    aln_src_note = (
        "Exact line count from retained aln_all.tsv"
        if n_aln_all >= 0
        else "log_recorded_only (raw aln_all.tsv deleted post-split; V2_04_04 log recorded 205,685,651 alignments)"
    )
    bv_tot = max(bfvd_len_bins["total"], 1)
    cf_tot = max(conf_len_bins["total"], 1)

    flow_rows = [
        {"category": "N_db_Check", "item": "target_hc_nr30_conf_db_entries", "count": n_target, "note": f"index={n_target_idx:,}; conf_hc={n_conf_hc:,}; BFVDv3/N_db={scale_v3:.4f}x"},
        {"category": "N_db_Check", "item": "BFVD_v3_total_entries", "count": N_BFVD_V3, "note": "Used ONLY to scale E_v3 for Community Baseline"},
        {"category": "Pair_Flow", "item": "aln_all_tsv_raw_lines", "count": n_aln_all, "note": aln_src_note},
        {"category": "Pair_Flow", "item": "hits_decoys_dual_realm_rows", "count": n_dec_raw_rows, "note": "Track1 + Track2 directed hit rows before dedup/cleaning"},
        {"category": "Pair_Flow", "item": "hits_spikein_viral_rows", "count": n_spike_rows, "note": "63 viral spike-in queries vs 309,885 targets"},
        {"category": "Pair_Flow", "item": "hits_dsrna_queries_rows", "count": n_dsrna_rows, "note": "686 Duplornaviricota queries vs 309,885 targets"},
        {"category": "Pair_Flow", "item": "named_subset_hits_sum", "count": named_sum, "note": "Sum of retained decoy + spike-in + dsRNA gzipped tables"},
        {"category": "Pair_Flow", "item": "unretained_aln_all_residual", "count": residual_aln_all, "note": "log_recorded_only; residual = 5,781 decoy queries hitting 304,104 non-decoy targets + cross-split/same-family/self-hits discarded during streaming split, unused downstream"},
        {"category": "Length_Distribution_BFVDv3", "item": "lt45aa", "count": bfvd_len_bins["lt45aa"], "note": f"{100.0 * bfvd_len_bins['lt45aa'] / bv_tot:.2f}% of {bfvd_len_bins['total']:,} BFVD v3 entries"},
        {"category": "Length_Distribution_BFVDv3", "item": "45_250aa", "count": bfvd_len_bins["45_250aa"], "note": f"{100.0 * bfvd_len_bins['45_250aa'] / bv_tot:.2f}% of {bfvd_len_bins['total']:,} BFVD v3 entries"},
        {"category": "Length_Distribution_BFVDv3", "item": "gt250aa", "count": bfvd_len_bins["gt250aa"], "note": f"{100.0 * bfvd_len_bins['gt250aa'] / bv_tot:.2f}% of {bfvd_len_bins['total']:,} BFVD v3 entries"},
        {"category": "Length_Distribution_ConfHC_nr30", "item": "lt45aa", "count": conf_len_bins["lt45aa"], "note": f"{100.0 * conf_len_bins['lt45aa'] / cf_tot:.2f}% of {conf_len_bins['total']:,} conf_hc_nr30 entries"},
        {"category": "Length_Distribution_ConfHC_nr30", "item": "45_250aa", "count": conf_len_bins["45_250aa"], "note": f"{100.0 * conf_len_bins['45_250aa'] / cf_tot:.2f}% of {conf_len_bins['total']:,} conf_hc_nr30 entries"},
        {"category": "Length_Distribution_ConfHC_nr30", "item": "gt250aa", "count": conf_len_bins["gt250aa"], "note": f"{100.0 * conf_len_bins['gt250aa'] / cf_tot:.2f}% of {conf_len_bins['total']:,} conf_hc_nr30 entries"},
        {"category": "Track1_Holdout", "item": "dedup_raw_hit_pairs", "count": len(t1_all), "note": "Unique directed Track1 Holdout hit pairs"},
        {"category": "Track1_Holdout", "item": "removed_polyprotein_hit_pairs", "count": rc["polyprotein"], "note": "Layer (a)"},
        {"category": "Track1_Holdout", "item": "removed_mmseqs_self_E1", "count": rc["mmseqs_self_E1"], "note": "Layer (b)"},
        {"category": "Track1_Holdout", "item": "removed_shared_sprot_E1e3", "count": rc["shared_sprot_E1e3"], "note": "Layer (c)"},
        {"category": "Track1_Holdout", "item": "removed_shared_EC", "count": rc["shared_EC"], "note": "Layer (d-EC)"},
        {"category": "Track1_Holdout", "item": "removed_shared_keyword", "count": rc["shared_keyword"], "note": "Layer (d-keyword)"},
        {"category": "Track1_Holdout", "item": "clean_hit_pairs_evaluated", "count": len(dh), "note": "Zero-score non-hits remain in analytical denominator"},
        {"category": "Track1_Holdout", "item": "frozen_sameTM_total_pairs", "count": sum(frz_dens.values()), "note": "Matches Table 2 clean_denominators.csv exact sum (3,973,118)"},
        {"category": "Track1_Holdout", "item": "pair_filtered_hit_excl_sameTM", "count": sum(pair_excl_by_tm.values()), "note": "Non-polyprotein hit pairs removed by Layers (b)-(d)"},
    ]
    pd.DataFrame(flow_rows).to_csv(RES_DIR / "R5_01_ndb_and_pair_flow_accounting.csv", index=False)

    # R5_02: Exact p* & COMPLETE 4-way length-domain partition (assert sum == All_Lengths!)
    cand_cnt = len(pd.read_csv(CAND_CSV))
    PART_KEYS = (
        "InDomain_45_250aa",
        "OutOfDomain_Mixed_45_250_vs_gt250",
        "OutOfDomain_gt250aa",
        "OutOfDomain_Any_lt45aa",
    )
    cal_rows = []
    for tc in TM_CLASSES:
        nodes_tc_all = [a for a in dh_hold_nodes["accession"].astype(str) if node_tm[a] == tc]
        sub_tc = dh[(dh["q_tm"] == tc) & (dh["t_tm"] == tc)].copy()
        ql_a = sub_tc["qlen"].to_numpy(np.int64)
        tl_a = sub_tc["tlen"].to_numpy(np.int64)
        mk_in = (ql_a >= 45) & (ql_a <= 250) & (tl_a >= 45) & (tl_a <= 250)
        mk_mix = ((ql_a >= 45) & (ql_a <= 250) & (tl_a > 250)) | ((ql_a > 250) & (tl_a >= 45) & (tl_a <= 250))
        mk_gt = (ql_a > 250) & (tl_a > 250)
        mk_lt = (ql_a < 45) | (tl_a < 45)

        n_in_nodes = sum(1 for a in nodes_tc_all if 45 <= node_len[a] <= 250)
        n_ge45_nodes = sum(1 for a in nodes_tc_all if node_len[a] >= 45)
        n_gt_nodes = sum(1 for a in nodes_tc_all if node_len[a] > 250)
        n_lt_nodes = sum(1 for a in nodes_tc_all if node_len[a] < 45)

        part_specs = [
            ("All_Lengths", len(nodes_tc_all), sub_tc, True),
            ("InDomain_45_250aa", n_in_nodes, sub_tc[mk_in], False),
            ("OutOfDomain_Mixed_45_250_vs_gt250", n_ge45_nodes, sub_tc[mk_mix], False),
            ("OutOfDomain_gt250aa", n_gt_nodes, sub_tc[mk_gt], False),
            ("OutOfDomain_Any_lt45aa", n_lt_nodes, sub_tc[mk_lt], False),
        ]
        for dom_lbl, n_dom_nodes, sub_dom, use_frz in part_specs:
            calc_den = exact_partition_den(nodes_tc_all, node_realm, node_len, dom_lbl)
            n_den = frz_dens[tc] if (use_frz and calc_den != frz_dens[tc]) else calc_den
            den_src = "frozen_clean_den" if (use_frz and calc_den != frz_dens[tc]) else "exact_nodes"
            n_den_pf = max(0, n_den - (pair_excl_by_tm[tc] if dom_lbl == "All_Lengths" else 0))
            for al in ALPHA_GRID:
                mk_tr = (sub_dom["p_tr_floor"].to_numpy() <= al)
                mk_fs = (sub_dom["p_fs_309k"].to_numpy() <= al)
                k_tr, k_fs = int(mk_tr.sum()), int(mk_fs.sum())
                fpr_tr, p_lo, p_hi = exact_poisson_rate_ci(k_tr, n_den)
                fpr_fs, _, _ = exact_poisson_rate_ci(k_fs, n_den)
                if calc_den == n_den and n_den > 0:
                    nb_lo, nb_hi = sparse_partition_node_boot(
                        nodes_tc_all, node_realm, node_len,
                        sub_dom.loc[mk_tr, "query"].astype(str).to_numpy(),
                        sub_dom.loc[mk_tr, "target"].astype(str).to_numpy(),
                        dom_lbl,
                        n_boot=N_BOOT if dom_lbl not in ("OutOfDomain_gt250aa", "OutOfDomain_Any_lt45aa") else 400,
                        seed=2026 + hash((tc, dom_lbl, f"{al:.2e}")) % 10000,
                    )
                else:
                    nb_lo, nb_hi = float("nan"), float("nan")
                e_fp = fpr_tr * m_dsrna_xp if (tc == "0TM" and dom_lbl == "All_Lengths") else float("nan")
                cal_rows.append({
                    "tm_class": tc, "domain": dom_lbl, "den_source": den_src, "n_nodes": n_dom_nodes,
                    "alpha": al, "n_pairs_nonpoly": n_den, "n_pairs_pairfilt": n_den_pf,
                    "k_native_fs": k_fs, "fpr_native_fs": fpr_fs, "infl_native_fs": (fpr_fs / al) if n_den else float("nan"),
                    "k_transfer": k_tr, "fpr_transfer": fpr_tr, "infl_transfer": (fpr_tr / al) if n_den else float("nan"),
                    "poisson_95_lo_infl": (p_lo / al) if n_den else float("nan"),
                    "poisson_95_hi_or_1s_infl": (p_hi / al) if n_den else float("nan"),
                    "node_boot_95_lo_infl": (nb_lo / al) if n_den else float("nan"),
                    "node_boot_95_hi_infl": (nb_hi / al) if n_den else float("nan"),
                    "E_FP_on_M_dsRNA_xp": e_fp,
                    "E_FP_per_query": e_fp / max(len(dsrna_accs), 1) if np.isfinite(e_fp) else float("nan"),
                    "est_FDR_vs_46754_cands": min(1.0, e_fp / max(cand_cnt, 1)) if np.isfinite(e_fp) else float("nan"),
                })
    df_cal = pd.DataFrame(cal_rows)
    # Exact exhaustiveness assertion: sum of 4 partitions == All_Lengths for every (tm_class, alpha)
    for tc in TM_CLASSES:
        for al in ALPHA_GRID:
            sub_a = df_cal[(df_cal["tm_class"] == tc) & (np.isclose(df_cal["alpha"], al))]
            r_all = sub_a[sub_a["domain"] == "All_Lengths"].iloc[0]
            r_pts = sub_a[sub_a["domain"].isin(PART_KEYS)]
            assert int(r_pts["n_pairs_nonpoly"].sum()) == int(r_all["n_pairs_nonpoly"]), (
                f"Partition den mismatch {tc} alpha={al}: {int(r_pts['n_pairs_nonpoly'].sum())} != {int(r_all['n_pairs_nonpoly'])}"
            )
            assert int(r_pts["k_native_fs"].sum()) == int(r_all["k_native_fs"]), (
                f"Partition k_native_fs mismatch {tc} alpha={al}"
            )
            assert int(r_pts["k_transfer"].sum()) == int(r_all["k_transfer"]), (
                f"Partition k_transfer mismatch {tc} alpha={al}"
            )
    print("  [PASS] Exact 4-way length partition sum == All_Lengths verified for all (tm_class, alpha)!")
    df_cal.to_csv(RES_DIR / "R5_02_pstar_and_length_domain_calibration.csv", index=False)
    print("\n--- [R5_02] 0-TM Exact Denominator & 4-Way Partition Check ---")
    print(df_cal[df_cal["tm_class"] == "0TM"][["domain", "den_source", "n_nodes", "n_pairs_nonpoly", "alpha", "k_native_fs", "infl_native_fs", "k_transfer", "infl_transfer", "poisson_95_lo_infl", "poisson_95_hi_or_1s_infl", "node_boot_95_lo_infl", "node_boot_95_hi_infl"]].to_string(index=False))

    # R5_03 & R5_04: Joint rules + Spike-in audit + Recall-FPR curve
    tb_q = parse_tmbed_classes(Q_TMBED_PRED)
    sp_lookup = {}
    for r in sp_pairs_df.itertuples(index=False):
        sp_lookup[(str(r.acc_1), str(r.acc_2))] = str(r.sfam_id)
        sp_lookup[(str(r.acc_2), str(r.acc_1))] = str(r.sfam_id)
    sp_pos = {}
    for chunk in pd.read_csv(SPIKE_HITS_GZ, sep="\t", compression="gzip", chunksize=CHUNK_SIZE, header=0, names=COLS_12):
        qa, ta = chunk["query"].astype(str).to_numpy(), chunk["target"].astype(str).to_numpy()
        for i in range(len(chunk)):
            pk = (qa[i], ta[i])
            if pk in sp_lookup:
                bv = float(chunk["bits"].iat[i])
                if pk not in sp_pos or bv > sp_pos[pk]["bits"]:
                    sp_pos[pk] = {
                        "bits": bv, "evalue": float(chunk["evalue"].iat[i]), "prob": float(chunk["prob"].iat[i]),
                        "cov_short": float(compute_span_cov_short(chunk["qstart"].iat[i], chunk["qend"].iat[i], chunk["qlen"].iat[i], chunk["tstart"].iat[i], chunk["tend"].iat[i], chunk["tlen"].iat[i])),
                    }
    sp_rows = []
    for r in sp_pairs_df.itertuples(index=False):
        for q, t in ((str(r.acc_1), str(r.acc_2)), (str(r.acc_2), str(r.acc_1))):
            h = sp_pos.get((q, t))
            if not h:
                sp_rows.append({"sfam_id": str(r.sfam_id), "query": q, "target": t, "found_E6": 0, "bits": 0.0, "evalue": 1e3, "prob": 0.0, "cov_short": 0.0, "p_fs_309k": 1.0, "p_tr_floor": 1.0})
            else:
                qt, tt = tb_q.get(q, "0TM"), tb_q.get(t, "0TM")
                pfs = min(1.0, max(1e-300, h["evalue"] / float(n_target)))
                pq = float(eval_model_fast(np.array([h["bits"]]), models[qt], fit_sorted_map[qt], True)[0])
                pt = float(eval_model_fast(np.array([h["bits"]]), models[tt], fit_sorted_map[tt], True)[0])
                sp_rows.append({"sfam_id": str(r.sfam_id), "query": q, "target": t, "found_E6": 1, "bits": h["bits"], "evalue": h["evalue"], "prob": h["prob"], "cov_short": h["cov_short"], "p_fs_309k": pfs, "p_tr_floor": max(pfs, pq, pt)})
    sp_ev = pd.DataFrame(sp_rows)

    def _rule_mask(df_in: pd.DataFrame, rname: str) -> np.ndarray:
        cov, prob = df_in["cov_short"].to_numpy(np.float64), df_in["prob"].to_numpy(np.float64)
        ptr, ev3 = df_in["p_tr_floor"].to_numpy(np.float64), df_in["evalue"].to_numpy(np.float64) * scale_v3
        if rname == "Community_Baseline_BFVDv3":
            return (ev3 < BASE_E_THR) & (cov >= BASE_COV_THR) & (prob >= BASE_PROB_THR)
        if rname == "Transfer_Only":
            return (ptr <= P_STAR_REAL) & (cov >= COV_60_THR)
        if rname == "Joint_Rule_A":
            return (ptr <= P_STAR_REAL) & (cov >= BASE_COV_THR) & (prob >= BASE_PROB_THR)
        if rname == "Joint_Rule_B":
            return (ptr <= P_STAR_REAL) & (cov >= COV_60_THR) & (prob >= BASE_PROB_THR)
        raise ValueError(rname)

    def _paired(m_r: np.ndarray, m_b: np.ndarray, sp_sub: pd.DataFrame) -> tuple[int, int, float, float, float, float, float]:
        n10, n01 = int(np.sum(m_r & ~m_b)), int(np.sum(~m_r & m_b))
        mp = float(binomtest(n10, n10 + n01, 0.5).pvalue) if (n10 + n01) else 1.0
        diff = m_r.astype(np.float64) - m_b.astype(np.float64)
        rng = np.random.default_rng(77)
        sfg = [np.where(sp_sub["sfam_id"].to_numpy() == s)[0] for s in sorted(sp_sub["sfam_id"].unique())]
        sf_b = [float(np.mean(diff[np.concatenate([sfg[k] for k in rng.integers(0, len(sfg), len(sfg))])])) for _ in range(N_BOOT)]
        nodes = sorted(set(sp_sub["query"]).union(set(sp_sub["target"])))
        nmap = {a: i for i, a in enumerate(nodes)}
        qi = np.array([nmap[a] for a in sp_sub["query"]], dtype=np.int32)
        ti = np.array([nmap[a] for a in sp_sub["target"]], dtype=np.int32)
        nd_b = []
        for _ in range(N_BOOT):
            w = np.bincount(rng.integers(0, len(nodes), len(nodes)), minlength=len(nodes)).astype(np.float64)
            ew = w[qi] * w[ti]
            if ew.sum() > 0:
                nd_b.append(float(np.sum(ew * diff) / ew.sum()))
        return n10, n01, mp, float(np.quantile(nd_b, 0.025)), float(np.quantile(nd_b, 0.975)), float(np.quantile(sf_b, 0.025)), float(np.quantile(sf_b, 0.975))

    dh0 = dh[(dh["q_tm"] == "0TM") & (dh["t_tm"] == "0TM")]
    dh4 = dh[(dh["q_tm"] == "Polytopic_ge3TM") & (dh["t_tm"] == "Polytopic_ge3TM")]
    nh0, nh4 = frz_dens["0TM"], frz_dens["Polytopic_ge3TM"]

    jr_rows = []
    for sp_lbl, sp_sub in [("All_11_Sfams_306", sp_ev), ("No_SF11_10_Sfams", sp_ev[sp_ev["sfam_id"] != "SF11_ClassI_Fusion"].reset_index(drop=True))]:
        mb = _rule_mask(sp_sub, "Community_Baseline_BFVDv3")
        for rn in ("Community_Baseline_BFVDv3", "Transfer_Only", "Joint_Rule_A", "Joint_Rule_B"):
            mr = _rule_mask(sp_sub, rn)
            k0, k4 = int(_rule_mask(dh0, rn).sum()), int(_rule_mask(dh4, rn).sum())
            n10, n01, mp, ndl, ndh, sfl, sfh = _paired(mr, mb, sp_sub)
            jr_rows.append({
                "spikein_set": sp_lbl, "n_pairs": len(sp_sub), "rule": rn,
                "TP": int(mr.sum()), "TPR_end2end": float(mr.mean()),
                "TPR_given_E6": float(mr[sp_sub["found_E6"] == 1].mean()),
                "delta_vs_base_pp": 100.0 * (float(mr.mean()) - float(mb.mean())),
                "McNemar_n10": n10, "McNemar_n01": n01, "McNemar_p": mp,
                "node_CI95_lo_pp": 100.0 * ndl, "node_CI95_hi_pp": 100.0 * ndh,
                "sfam_CI95_lo_pp": 100.0 * sfl, "sfam_CI95_hi_pp": 100.0 * sfh,
                "k_0TM": k0, "n_0TM": nh0, "FPR_0TM": k0 / nh0,
                "k_Polytopic": k4, "n_Polytopic": nh4, "FPR_Polytopic": k4 / nh4,
            })
    pd.DataFrame(jr_rows).to_csv(RES_DIR / "R5_03_joint_rules_and_spikein_audit.csv", index=False)

    # Recall vs FPR curve using frozen nh0
    rf_rows = []
    sp_no11 = sp_ev[sp_ev["sfam_id"] != "SF11_ClassI_Fusion"]
    for mn, ds, sc in [
        ("Native_p_fs_cov60", dh0[dh0["cov_short"] >= COV_60_THR], "p_fs_309k"),
        ("Native_p_fs_cov50_prob05", dh0[(dh0["cov_short"] >= BASE_COV_THR) & (dh0["prob"] >= BASE_PROB_THR)], "p_fs_309k"),
        ("AFDB_Transfer_p_tr_cov60", dh0[dh0["cov_short"] >= COV_60_THR], "p_tr_floor"),
        ("AFDB_Transfer_p_tr_cov50_prob05", dh0[(dh0["cov_short"] >= BASE_COV_THR) & (dh0["prob"] >= BASE_PROB_THR)], "p_tr_floor"),
    ]:
        s_neg = np.sort(ds[sc].to_numpy(np.float64))
        for ft in FPR_GRID:
            ka = max(0, int(math.floor(ft * nh0)))
            thr = float(s_neg[min(ka - 1, len(s_neg) - 1)]) if (ka >= 1 and len(s_neg)) else 0.0
            if "cov60" in mn:
                ok1 = (sp_ev["cov_short"] >= COV_60_THR) & (sp_ev[sc] <= thr)
                ok2 = (sp_no11["cov_short"] >= COV_60_THR) & (sp_no11[sc] <= thr)
            else:
                ok1 = (sp_ev["cov_short"] >= BASE_COV_THR) & (sp_ev["prob"] >= BASE_PROB_THR) & (sp_ev[sc] <= thr)
                ok2 = (sp_no11["cov_short"] >= BASE_COV_THR) & (sp_no11["prob"] >= BASE_PROB_THR) & (sp_no11[sc] <= thr)
            rf_rows.append({"method": mn, "target_0TM_FPR": ft, "emp_0TM_FPR": float(np.sum(s_neg <= thr)) / nh0, "TP_306": int(ok1.sum()), "TPR_306": float(ok1.mean()), "TP_noSF11": int(ok2.sum()), "TPR_noSF11": float(ok2.mean())})
    pd.DataFrame(rf_rows).to_csv(RES_DIR / "R5_04_recall_vs_fpr_curve.csv", index=False)

    # R5_05: Same-standard KS D & quantiles (BOTH external AFDB & internal BFVD clean GPD!)
    s2b = pd.read_csv(S2B_GPD_CSV)
    ks_rows = []
    rng = np.random.default_rng(42)

    def _compute_ks_and_q(arr: np.ndarray, nden: int, u_v: float, c_v: float, sc_v: float) -> dict[str, float]:
        def _zq(qv: float) -> float:
            if nden <= 0:
                return float("nan")
            sa = np.sort(arr)
            rk = int(math.floor(qv * nden))
            nz = max(0, nden - len(sa))
            return 0.0 if rk < nz else (float(sa[min(len(sa) - 1, rk - nz)]) if len(sa) else 0.0)
        exc = arr[arr > u_v] - u_v if (np.isfinite(u_v) and np.isfinite(c_v) and np.isfinite(sc_v) and sc_v > 0) else np.array([], dtype=np.float64)
        ds, ps = [], []
        if len(exc) >= 10:
            for _ in range(200):
                jh = exc + rng.uniform(-0.5, 0.5, len(exc))
                jh = jh[jh > 0.0]
                if len(jh) >= 8:
                    st, pv = kstest(jh, "genpareto", args=(c_v, 0.0, sc_v))
                    ds.append(float(st))
                    ps.append(float(pv))
        return {
            "n_exc_hold": int(len(exc)),
            "KS_D_med": float(np.median(ds)) if ds else float("nan"),
            "KS_p_med": float(np.median(ps)) if ps else float("nan"),
            "q_p99": _zq(0.99),
            "q_p999": _zq(0.999),
            "q_p9999": _zq(0.9999),
            "max_bits": float(np.max(arr)) if len(arr) else 0.0,
        }

    for tc in TM_CLASSES:
        m_af = models[tc]
        u_af, c_af, sc_af = float(m_af["u"]), float(m_af["c_shape"]), float(m_af["scale"])
        sub_all = dh[(dh["q_tm"] == tc) & (dh["t_tm"] == tc)]["bits"].to_numpy(np.float64)
        sub_in = dh[(dh["q_tm"] == tc) & (dh["t_tm"] == tc) & (dh["qlen"] >= 45) & (dh["qlen"] <= 250) & (dh["tlen"] >= 45) & (dh["tlen"] <= 250)]["bits"].to_numpy(np.float64)
        n_in = exact_cross_realm_den([a for a in dh_hold_nodes["accession"].astype(str) if node_tm[a] == tc and 45 <= node_len[a] <= 250], node_realm, 0)
        for dl, arr, nden in [("All_Lengths", sub_all, frz_dens[tc]), ("InDomain_45_250aa", sub_in, n_in)]:
            stq = _compute_ks_and_q(arr, nden, u_af, c_af, sc_af)
            ks_rows.append({"model_source": "External_AFDB5Layer_GPD", "tm_class": tc, "domain": dl, "n_den": nden, "u_bits": u_af, "c_used": c_af, "scale": sc_af, **stq})
        rr = s2b[(s2b["track"] == "Track1_CrossRealm") & (s2b["tm_class"] == tc)]
        if len(rr):
            r0 = rr.iloc[0]
            u_int = float(r0.get("u_bits", np.nan))
            c_int = float(r0.get("c_used", np.nan))
            sc_int = float(r0.get("scale", np.nan))
            stq_int = _compute_ks_and_q(sub_all, frz_dens[tc], u_int, c_int, sc_int)
            ks_rows.append({"model_source": "Internal_BFVD_Clean_GPD_ref", "tm_class": tc, "domain": "All_Lengths", "n_den": int(frz_dens[tc]), "u_bits": u_int, "c_used": c_int, "scale": sc_int, **stq_int})
    pd.DataFrame(ks_rows).to_csv(RES_DIR / "R5_05_same_standard_ks_D_and_quantiles.csv", index=False)

    # R5_08: Traceability supplement (Fig3a native infl, afdb5layer p_floor/params, Part I FS2_alntm)
    tr_rows = []
    for trk in ("Track1_CrossRealm", "Track2_WithinRealm_CrossFamily"):
        for tc in TM_CLASSES:
            rr = s2b[(s2b["track"] == trk) & (s2b["tm_class"] == tc)]
            if len(rr):
                r0 = rr.iloc[0]
                for col_k in ("n_hold_pairs", "fs_infl_1e-3", "fs_infl_1e-4", "u_bits", "c_used", "scale", "KS_p_med"):
                    if col_k in r0.index:
                        tr_rows.append({
                            "section": "BFVD_Clean_Native_Inflation",
                            "group": trk, "item": tc, "metric": col_k,
                            "value": float(r0[col_k]) if pd.notna(r0[col_k]) else np.nan,
                            "source_file": S2B_GPD_CSV.name,
                        })
    for tc in TM_CLASSES:
        md = models[tc]
        for col_k in ("n_fit", "u", "c_shape", "scale", "use_ecdf_fallback", "p_floor"):
            if col_k in md:
                tr_rows.append({
                    "section": "AFDB5Layer_Pretrained_Model",
                    "group": "afdb5layer_fs2_models.json", "item": tc, "metric": col_k,
                    "value": float(md[col_k]),
                    "source_file": PRETRAINED_JSON.name,
                })
    if P1_CAL_MAIN.exists():
        c1_df = pd.read_csv(P1_CAL_MAIN)
        eng_col = next((c for c in ("engine", "method", "score_name") if c in c1_df.columns), None)
        val_col = next((c for c in ("TPR_FPR1", "tpr_fpr1", "TPR_at_1pct") if c in c1_df.columns), None)
        if eng_col and "stratum" in c1_df.columns and val_col:
            alntm_df = c1_df[c1_df[eng_col].astype(str) == "FS2_alntm"]
            for r in alntm_df.itertuples(index=False):
                tr_rows.append({
                    "section": "Part1_FS2_alntm_TPR_FPR1",
                    "group": "FS2_alntm", "item": str(getattr(r, "stratum")), "metric": val_col,
                    "value": float(getattr(r, val_col)),
                    "source_file": P1_CAL_MAIN.name,
                })
        else:
            print(f"  [WARN] Unexpected columns in {P1_CAL_MAIN.name}: {list(c1_df.columns)}")
    else:
        print(f"  [WARN] Missing Part I file for FS2_alntm traceability: {P1_CAL_MAIN}")
    pd.DataFrame(tr_rows).to_csv(RES_DIR / "R5_08_traceability_supplement.csv", index=False)
    print(f"  [SAVED] R5_08_traceability_supplement.csv ({len(tr_rows)} rows)")

    # Part I & Part II Discovery Audits
    step_part1_audit()
    step_discovery_and_panel_audit(n_target, scale_v3, acc_to_key, duplo_taxids, key_to_taxid)

    # SHA-256 + sync to paperA_figures/r5_audit_csvs/
    sha_tsv = RES_DIR / "V2_04_08b_SHA256.tsv"
    csvs = sorted(RES_DIR.glob("R5_*.csv"))
    with sha_tsv.open("w", encoding="utf-8") as fh:
        for p in [Path(__file__).resolve(), PRETRAINED_JSON, *csvs]:
            rel = p.relative_to(NEW_ROOT) if NEW_ROOT in p.parents else p
            fh.write(f"{sha256_file(p)}\t{rel}\n")
    for p in [*csvs, sha_tsv]:
        shutil.copy2(p, SYNC_DIR / p.name)
    print(f"\n[DONE] All R5 complete P0 raw audit CSVs ({len(csvs)} files) synced -> {SYNC_DIR}")


if __name__ == "__main__":
    main()
