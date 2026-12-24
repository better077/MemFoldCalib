#!/usr/bin/env python3
"""
V2_03d_02_run_ablation_and_stats.py
Stage B Step 2: Definitive Part I Multi-Engine Benchmark, Ablations & Statistical Audit
(closes expert P0-1, P0-2, P0-3, P0-4, P0-5, P0-7, B5, B6, B7, B10, B11, and Q5 RdRp sanity check)

Reads:
  /data/em_bioinfo/duplornaviricota_cross_order/v2_03_definitive_benchmark/V2_03d_master_manifest.csv
Writes:
  /data/em_bioinfo/duplornaviricota_cross_order/v2_03_definitive_benchmark/eval_ablation/
"""

import hashlib
import json
import math
import re
import shutil
import subprocess
import sys
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import pandas as pd
from Bio import SeqIO
from Bio.Seq import Seq
from Bio.SeqRecord import SeqRecord
from scipy.optimize import minimize
from scipy.stats import rankdata

# ----------------------------- PATHS & CONSTANTS -----------------------------
NEW_ROOT = Path("/data/em_bioinfo/duplornaviricota_cross_order")
BASE_DIR = NEW_ROOT / "v2_03_definitive_benchmark"
MAN_CSV = BASE_DIR / "V2_03d_master_manifest.csv"
RDRP_PDB_DIR = NEW_ROOT / "03_struct_evo/track0_rdrp_anchor/pdb"

OUT_DIR = BASE_DIR / "eval_ablation"
PDB_TRIM_SYM = OUT_DIR / "pdbs_trim"
PDB_FULL_SYM = OUT_DIR / "pdbs_full"

MMSEQS_BIN = shutil.which("mmseqs") or "/data/em_bioinfo/struct_evo_env/localcolabfold/colabfold-conda/bin/mmseqs"
FOLDSEEK_BIN = shutil.which("foldseek") or "foldseek"
USALIGN_BIN = shutil.which("USalign") or "USalign"

SEED_BASE = 7100
LENGTH_BINS = [("Bin1_45_95", 45, 95), ("Bin2_96_155", 96, 155), ("Bin3_156_250", 156, 250)]
BIN_NAMES = [b[0] for b in LENGTH_BINS]

MAX_NEG_PER_BINPAIR = 600
MAX_NEG_PER_TIER = 3600
MAX_CROSS_TOPO = 2400
MAX_SEQONLY_AUDIT = 500
MIN_PROTS_PER_WITHIN_FAM = 5

N_TIE_REPS = 50
N_NODE_SPLITS = 200
N_BOOT_NODE = 1000
N_BOOT_FAM = 1000

MISSING_BITS = -1.0e6
MISSING_NLOG10E = -6.0

AA3_TO_1 = {
    "ALA": "A", "ARG": "R", "ASN": "N", "ASP": "D", "CYS": "C",
    "GLN": "Q", "GLU": "E", "GLY": "G", "HIS": "H", "ILE": "I",
    "LEU": "L", "LYS": "K", "MET": "M", "PHE": "F", "PRO": "P",
    "SER": "S", "THR": "T", "TRP": "W", "TYR": "Y", "VAL": "V",
}


def step_rng(offset: int) -> np.random.Generator:
    return np.random.default_rng(SEED_BASE + offset)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def canon_pair(a: str, b: str) -> tuple[str, str]:
    return (a, b) if a < b else (b, a)


def canon_bin_pair(b1: str, b2: str) -> str:
    return f"{b1}__{b2}" if b1 <= b2 else f"{b2}__{b1}"


def split_set(val) -> set[str]:
    s = str(val or "").strip()
    if not s or s.lower() == "nan":
        return set()
    return {x.strip() for x in s.split(";") if x.strip()}


def extract_ca_seq(pdb_path: Path) -> str:
    seq = []
    with pdb_path.open("r", encoding="utf-8", errors="ignore") as fh:
        for line in fh:
            if line.startswith("ATOM") and line[12:16].strip() == "CA":
                seq.append(AA3_TO_1.get(line[17:20].strip(), "A"))
    return "".join(seq)


# ----------------------------- LEAKAGE FILTERS -----------------------------
def is_seq_leaked(m1: dict, m2: dict) -> bool:
    return bool(
        (m1["pfam"] & m2["pfam"])
        or (m1["clan"] & m2["clan"])
        or (m1["ipr"] & m2["ipr"])
    )


def is_struct_leaked(m1: dict, m2: dict) -> bool:
    return bool(
        is_seq_leaked(m1, m2)
        or (m1["g3d_h"] & m2["g3d_h"])
        or (m1["g3d_t"] & m2["g3d_t"])
        or (m1["ssf"] & m2["ssf"])
    )


# ----------------------------- US-ALIGN -----------------------------
def run_usalign_pair(task: tuple) -> dict:
    a, pa, b, pb, pcls, mode = task
    res = subprocess.run(
        [USALIGN_BIN, str(pa), str(pb), "-mol", "prot"],
        stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True
    )
    if res.returncode != 0:
        raise RuntimeError(f"US-align failed ({a} vs {b}, {mode}): {res.stderr[:200]}")
    out = res.stdout
    l1 = re.search(r"Length of Structure_1:\s+(\d+)", out)
    l2 = re.search(r"Length of Structure_2:\s+(\d+)", out)
    ali = re.search(r"Aligned length=\s*(\d+),\s*RMSD=\s*([\d.]+)", out)
    tm1 = re.search(r"TM-score=\s*([\d.]+)\s*\(normalized by length of Structure_1", out)
    tm2 = re.search(r"TM-score=\s*([\d.]+)\s*\(normalized by length of Structure_2", out)
    if not (l1 and l2 and ali and tm1 and tm2):
        raise RuntimeError(f"US-align parse failed ({a} vs {b}, {mode}):\n{out[:300]}")
    L1, L2, L_ali = int(l1.group(1)), int(l2.group(1)), int(ali.group(1))
    T1, T2 = float(tm1.group(1)), float(tm2.group(1))
    return {
        "id1": a, "id2": b, "pair_class": pcls, "mode": mode,
        "L1": L1, "L2": L2, "L_ali": L_ali, "rmsd": float(ali.group(2)),
        "TM_1": T1, "TM_2": T2, "TM_min": min(T1, T2), "TM_max": max(T1, T2),
        "Length_ratio": min(L1, L2) / max(L1, L2, 1),
    }


# ----------------------------- FOLDSEEK & MMSEQS2 -----------------------------
def run_foldseek_mode(pdb_dir: Path, atype: str, label: str, out_tsv: Path, tmp_dir: Path, has_prob_e: bool) -> tuple[dict, dict]:
    fmt = (
        "query,target,alntmscore,qtmscore,ttmscore,lddt,prob,rmsd,alnlen,evalue,bits"
        if has_prob_e else
        "query,target,alntmscore,qtmscore,ttmscore,lddt,rmsd,alnlen,bits"
    )
    shutil.rmtree(tmp_dir, ignore_errors=True)
    subprocess.run([
        FOLDSEEK_BIN, "easy-search", str(pdb_dir), str(pdb_dir), str(out_tsv), str(tmp_dir),
        "--alignment-type", atype, "--exhaustive-search", "1", "-e", "1000",
        "--threads", "32", "--format-output", fmt, "-v", "0"
    ], check=True)
    shutil.rmtree(tmp_dir, ignore_errors=True)

    cols = fmt.split(",")
    raw = pd.read_csv(out_tsv, sep="\t", names=cols, dtype=str, low_memory=False)
    n_total = len(raw)
    if n_total == 0:
        return {}, {"mode": label, "rows_total": 0, "dropped_degen": 0, "rows_kept": 0}

    for c in cols[2:]:
        raw[c] = pd.to_numeric(raw[c], errors="coerce")
    bad_mask = (
        raw["alntmscore"].isna()
        | ~np.isfinite(raw["alntmscore"])
        | raw["bits"].isna()
        | (raw["bits"] <= -1.0e8)
        | raw["alnlen"].isna()
        | (raw["alnlen"] < 5)
    )
    if has_prob_e:
        bad_mask = bad_mask | raw["evalue"].isna() | raw["prob"].isna()
    n_dropped = int(bad_mask.sum())
    clean = raw[~bad_mask].copy()
    clean["query"] = clean["query"].str.replace(r"\.pdb$", "", regex=True)
    clean["target"] = clean["target"].str.replace(r"\.pdb$", "", regex=True)
    clean = clean[clean["query"] != clean["target"]]
    assert int(clean["bits"].isna().sum()) == 0 and int(clean["alntmscore"].isna().sum()) == 0

    fmap = {}
    for row in clean.itertuples(index=False):
        cp = canon_pair(row.query, row.target)
        bval = float(row.bits)
        alntm = float(row.alntmscore)
        tm_min = min(float(row.qtmscore), float(row.ttmscore))
        lddt = float(row.lddt) if np.isfinite(row.lddt) else 0.0
        if has_prob_e:
            eval_v = max(float(row.evalue), 1.0e-300)
            nlog_e = -math.log10(eval_v)
            prob = float(row.prob)
            prev = fmap.get(cp)
            if prev is None or bval > prev[0]:
                fmap[cp] = (bval, alntm, tm_min, lddt, prob, nlog_e)
        else:
            prev = fmap.get(cp)
            if prev is None or alntm > prev[1]:
                fmap[cp] = (bval, alntm, tm_min, lddt, 0.0, MISSING_NLOG10E)

    info = {"mode": label, "rows_total": n_total, "dropped_degen": n_dropped, "rows_kept": len(clean)}
    print(f"  [FS] {label:<12}: raw={n_total:6d} | dropped_degen={n_dropped:4d} | kept_sym_pairs={len(fmap):6d}")
    return fmap, info


def run_mmseqs_mode(fa_path: Path, extra_args: list[str], label: str, out_tsv: Path, tmp_dir: Path) -> tuple[dict, dict]:
    shutil.rmtree(tmp_dir, ignore_errors=True)
    cmd = [
        MMSEQS_BIN, "easy-search", str(fa_path), str(fa_path), str(out_tsv), str(tmp_dir),
        "-s", "7.5", "-e", "1000", "--threads", "32",
        "--format-output", "query,target,pident,alnlen,evalue,bits", "-v", "0"
    ] + extra_args
    subprocess.run(cmd, check=True)
    shutil.rmtree(tmp_dir, ignore_errors=True)

    if (not out_tsv.exists()) or out_tsv.stat().st_size == 0:
        return {}, {"mode": label, "rows_total": 0, "rows_kept": 0}
    raw = pd.read_csv(out_tsv, sep="\t", names=["q", "t", "pident", "alnlen", "evalue", "bits"], dtype=str, low_memory=False)
    for c in ["pident", "alnlen", "evalue", "bits"]:
        raw[c] = pd.to_numeric(raw[c], errors="coerce")
    clean = raw[(~raw["bits"].isna()) & (raw["q"] != raw["t"])].copy()
    mmap = {}
    for row in clean.itertuples(index=False):
        cp = canon_pair(row.q, row.t)
        bval = float(row.bits)
        prev = mmap.get(cp)
        if prev is None or bval > prev[0]:
            mmap[cp] = (bval, float(row.pident), -math.log10(max(float(row.evalue), 1.0e-300)))
    print(f"  [MM] {label:<12}: raw={len(raw):6d} | kept_sym_pairs={len(mmap):6d}")
    return mmap, {"mode": label, "rows_total": len(raw), "rows_kept": len(mmap)}


# ----------------------------- METRICS (TIE-UNBIASED) -----------------------------
def roc_auc_tie_unbiased(y: np.ndarray, scores: np.ndarray) -> float:
    y = np.asarray(y, dtype=np.int32)
    s = np.asarray(scores, dtype=np.float64)
    n_pos = int(y.sum())
    n_neg = len(y) - n_pos
    if n_pos == 0 or n_neg == 0:
        return float("nan")
    ranks = rankdata(s, method="average")
    return float((ranks[y == 1].sum() - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg))


def pr_auc_tie_unbiased(y: np.ndarray, scores: np.ndarray) -> float:
    """Exact tie-group average precision (no optimistic positive-first sorting bias!)."""
    y = np.asarray(y, dtype=np.int32)
    s = np.asarray(scores, dtype=np.float64)
    n_pos = int(y.sum())
    if n_pos == 0 or len(y) == n_pos:
        return float("nan")
    # Process distinct score values in descending order
    df_tmp = pd.DataFrame({"s": s, "y": y})
    grp = df_tmp.groupby("s", sort=True).agg(n=("y", "count"), p=("y", "sum")).sort_index(ascending=False)
    cum_n = 0.0
    cum_p = 0.0
    ap = 0.0
    for n_g, p_g in zip(grp["n"].to_numpy(), grp["p"].to_numpy()):
        if p_g > 0:
            # Expected precision across random permutation within tied group
            prec_avg = 0.0
            for k in range(1, int(p_g) + 1):
                # Under uniform tie ordering, expected rank of k-th positive is cum_n + k*(n_g+1)/(p_g+1)
                exp_pos_at_k = cum_p + k
                exp_tot_at_k = cum_n + k * (n_g + 1.0) / (p_g + 1.0)
                prec_avg += exp_pos_at_k / exp_tot_at_k
            ap += prec_avg
        cum_n += n_g
        cum_p += p_g
    return float(ap / n_pos)


def tpr_at_exact_fpr(y: np.ndarray, scores: np.ndarray, target_fpr: float, rng: np.random.Generator) -> tuple[float, float]:
    """Tie-broken exact FPR matching averaged over N_TIE_REPS infinitesimal jitters."""
    pos_s = np.asarray(scores[y == 1], dtype=np.float64)
    neg_s = np.asarray(scores[y == 0], dtype=np.float64)
    if len(pos_s) == 0 or len(neg_s) == 0:
        return float("nan"), float("nan")
    tprs, fprs = [], []
    scale = max(float(np.std(scores[np.isfinite(scores)])), 1.0) * 1.0e-12
    # Add deterministic tie-breaking ranks instead of modifying missing sentinels wildly
    for _ in range(N_TIE_REPS):
        pj = pos_s + rng.uniform(-0.5, 0.5, size=len(pos_s)) * scale
        nj = neg_s + rng.uniform(-0.5, 0.5, size=len(neg_s)) * scale
        k_neg = max(1, int(math.floor(target_fpr * len(nj))))
        thr = np.sort(nj)[-k_neg]
        tprs.append(float(np.mean(pj >= thr)))
        fprs.append(float(np.mean(nj >= thr)))
    return float(np.mean(tprs)), float(np.mean(fprs))


def fit_cv_length_logreg(df_sub: pd.DataFrame, seed_offset: int) -> np.ndarray:
    """5-fold CV L2 logistic regression on length features [L1+L2, |L1-L2|, sqrt(L1*L2), Length_ratio]."""
    rng = step_rng(seed_offset)
    L1 = df_sub["L1"].to_numpy(dtype=np.float64)
    L2 = df_sub["L2"].to_numpy(dtype=np.float64)
    X = np.column_stack([L1 + L2, np.abs(L1 - L2), np.sqrt(L1 * L2), np.minimum(L1, L2) / np.maximum(np.maximum(L1, L2), 1.0)])
    y = df_sub["label"].to_numpy(dtype=np.float64)
    oof = np.zeros(len(y), dtype=np.float64)
    idx = rng.permutation(len(y))
    folds = np.array_split(idx, 5)
    for fi in range(5):
        te = folds[fi]
        tr = np.concatenate([folds[j] for j in range(5) if j != fi])
        mu, sd = X[tr].mean(axis=0), X[tr].std(axis=0)
        sd[sd == 0] = 1.0
        Xtr, Xte = (X[tr] - mu) / sd, (X[te] - mu) / sd
        ytr = y[tr]

        def loss(w):
            z = np.clip(Xtr @ w[:-1] + w[-1], -30.0, 30.0)
            p = 1.0 / (1.0 + np.exp(-z))
            nll = -np.mean(ytr * np.log(p + 1e-12) + (1.0 - ytr) * np.log(1.0 - p + 1e-12))
            return nll + 0.05 * np.sum(w[:-1] ** 2)

        res = minimize(loss, np.zeros(Xtr.shape[1] + 1), method="L-BFGS-B")
        w = res.x
        oof[te] = Xte @ w[:-1] + w[-1]
    return oof


# ----------------------------- LENGTH-MATCHED NEGATIVE SAMPLING -----------------------------
def sample_length_matched_neg(pos_df: pd.DataFrame, neg_df: pd.DataFrame, rng: np.random.Generator) -> pd.DataFrame:
    """
    Match exact joint (Bin(L1), Bin(L2)) distribution of positives by subsampling clean same-topology negatives.
    Maximizes total matched negative sample size while preserving exact bin-pair proportions.
    """
    p_cnt = pos_df["bin_pair"].value_counts()
    n_cnt = neg_df["bin_pair"].value_counts()
    ratios = []
    for bp, pc in p_cnt.items():
        nc = int(n_cnt.get(bp, 0))
        if nc == 0:
            continue
        ratios.append(nc / pc)
    if not ratios:
        return neg_df.iloc[0:0].copy()
    scale = min(ratios)
    parts = []
    for bp, pc in p_cnt.items():
        sub = neg_df[neg_df["bin_pair"] == bp]
        if len(sub) == 0:
            continue
        want = max(1, min(len(sub), int(round(pc * scale))))
        pick = rng.choice(len(sub), size=want, replace=False)
        parts.append(sub.iloc[pick])
    if not parts:
        return neg_df.iloc[0:0].copy()
    return pd.concat(parts, ignore_index=True)


# ----------------------------- BOOTSTRAP & HELD-OUT SPLITS -----------------------------
def dual_bootstrap_tpr(pos_df: pd.DataFrame, neg_df: pd.DataFrame, col: str, target_fpr: float, rng_node, rng_fam) -> dict:
    """Compute pair-weighted & family-weighted TPR at fixed FPR + protein-node & family cluster bootstrap CIs."""
    neg_s = neg_df[col].to_numpy(dtype=np.float64)
    # Use strict empirical quantile with random tie-break expectation
    k_neg = max(1, int(math.floor(target_fpr * len(neg_s))))
    thr = float(np.sort(neg_s)[-k_neg])
    # Exact tie probability at threshold
    def hit_vec(arr: np.ndarray, t: float, neg_arr: np.ndarray) -> np.ndarray:
        n_gt = int(np.sum(neg_arr > t))
        n_eq = int(np.sum(neg_arr == t))
        rem = max(0, k_neg - n_gt)
        tie_p = (rem / n_eq) if n_eq > 0 else 0.0
        return np.where(arr > t, 1.0, np.where(arr == t, tie_p, 0.0))

    pos_hits = hit_vec(pos_df[col].to_numpy(dtype=np.float64), thr, neg_s)
    pair_tpr = float(np.mean(pos_hits))
    fam_vals = pos_df.assign(_h=pos_hits).groupby("pos_group")["_h"].mean()
    fam_tpr = float(fam_vals.mean())

    # Protein-node cluster bootstrap on positive nodes & negative nodes
    p_nodes = sorted(set(pos_df["id1"]).union(set(pos_df["id2"])))
    n_nodes = sorted(set(neg_df["id1"]).union(set(neg_df["id2"])))
    pid1 = pos_df["id1"].to_numpy()
    pid2 = pos_df["id2"].to_numpy()
    ps = pos_df[col].to_numpy(dtype=np.float64)
    nid1 = neg_df["id1"].to_numpy()
    nid2 = neg_df["id2"].to_numpy()

    p_map = {n: i for i, n in enumerate(p_nodes)}
    n_map = {n: i for i, n in enumerate(n_nodes)}
    pi1 = np.array([p_map[x] for x in pid1])
    pi2 = np.array([p_map[x] for x in pid2])
    ni1 = np.array([n_map[x] for x in nid1])
    ni2 = np.array([n_map[x] for x in nid2])

    node_boots = []
    for _ in range(N_BOOT_NODE):
        pw = np.bincount(rng_node.integers(0, len(p_nodes), size=len(p_nodes)), minlength=len(p_nodes))
        nw = np.bincount(rng_node.integers(0, len(n_nodes), size=len(n_nodes)), minlength=len(n_nodes))
        ew_p = pw[pi1] * pw[pi2]
        ew_n = nw[ni1] * nw[ni2]
        if ew_p.sum() == 0 or ew_n.sum() == 0:
            continue
        # Weighted threshold on resampled negatives
        ord_n = np.argsort(neg_s)
        cs = np.cumsum(ew_n[ord_n])
        cutoff = (1.0 - target_fpr) * cs[-1]
        t_idx = int(np.searchsorted(cs, cutoff, side="left"))
        t_b = neg_s[ord_n[min(t_idx, len(ord_n) - 1)]]
        w_gt = float(np.sum(ew_n[neg_s > t_b]))
        w_eq = float(np.sum(ew_n[neg_s == t_b]))
        target_w = target_fpr * float(np.sum(ew_n))
        tie_p_b = float(np.clip((target_w - w_gt) / w_eq, 0.0, 1.0)) if w_eq > 0 else 0.0
        p_hit_b = np.where(ps > t_b, 1.0, np.where(ps == t_b, tie_p_b, 0.0))
        node_boots.append(float(np.sum(ew_p * p_hit_b) / np.sum(ew_p)))

    # Family-level cluster bootstrap (resampling positive families with replacement)
    f_arr = fam_vals.to_numpy(dtype=np.float64)
    fam_boots = [float(np.mean(rng_fam.choice(f_arr, size=len(f_arr), replace=True))) for _ in range(N_BOOT_FAM)]

    return {
        "pair_tpr": pair_tpr,
        "node_ci_lo": float(np.quantile(node_boots, 0.025)) if node_boots else float("nan"),
        "node_ci_hi": float(np.quantile(node_boots, 0.975)) if node_boots else float("nan"),
        "node_boot_valid": len(node_boots),
        "fam_macro_tpr": fam_tpr,
        "fam_ci_lo": float(np.quantile(fam_boots, 0.025)) if fam_boots else float("nan"),
        "fam_ci_hi": float(np.quantile(fam_boots, 0.975)) if fam_boots else float("nan"),
    }


def repeated_node_splits_fpr_tpr(pos_df: pd.DataFrame, neg_df: pd.DataFrame, col: str, target_fpr: float, rng: np.random.Generator) -> dict:
    """200x 50/50 negative-node splits to quantify threshold uncertainty & actual held-out FPR."""
    n_nodes = sorted(set(neg_df["id1"]).union(set(neg_df["id2"])))
    n_arr = np.array(n_nodes)
    half = len(n_arr) // 2
    ns = neg_df[col].to_numpy(dtype=np.float64)
    ps = pos_df[col].to_numpy(dtype=np.float64)
    id1 = neg_df["id1"].to_numpy()
    id2 = neg_df["id2"].to_numpy()
    fprs, tprs = [], []
    for _ in range(N_NODE_SPLITS):
        perm = rng.permutation(n_arr)
        tr_s = set(perm[:half])
        te_s = set(perm[half:])
        tr_m = np.array([(a in tr_s and b in tr_s) for a, b in zip(id1, id2)])
        te_m = np.array([(a in te_s and b in te_s) for a, b in zip(id1, id2)])
        if tr_m.sum() < 50 or te_m.sum() < 50:
            continue
        thr = float(np.quantile(ns[tr_m], 1.0 - target_fpr, method="higher"))
        fprs.append(float(np.mean(ns[te_m] > thr)))
        tprs.append(float(np.mean(ps > thr)))
    return {
        "ho_fpr_mean": float(np.mean(fprs)) if fprs else float("nan"),
        "ho_fpr_sd": float(np.std(fprs)) if fprs else float("nan"),
        "ho_tpr_mean": float(np.mean(tprs)) if tprs else float("nan"),
        "ho_tpr_iqr_lo": float(np.quantile(tprs, 0.25)) if tprs else float("nan"),
        "ho_tpr_iqr_hi": float(np.quantile(tprs, 0.75)) if tprs else float("nan"),
    }


# ----------------------------- RDRP PIPELINE SANITY CHECK (Q5) -----------------------------
def run_rdrp_sanity_check():
    print("\n================ [SANITY CHECK] TRACK 0 RdRp (>650 aa GLOBULAR — NOT MEMBRANE BENCHMARK) ================")
    rdrp_root = NEW_ROOT / "03_struct_evo/track0_rdrp_anchor"
    if not rdrp_root.exists():
        print("  [SKIP] RdRp root directory not found:", rdrp_root)
        return
    pdbs = sorted(p for p in rdrp_root.rglob("*.pdb") if "rdrp_sanity" not in str(p))
    if len(pdbs) < 2:
        print("  [SKIP] Fewer than 2 RdRp PDBs found under:", rdrp_root)
        return
    tmp_dir = OUT_DIR / "rdrp_sanity"
    sym_dir = tmp_dir / "pdbs"
    shutil.rmtree(tmp_dir, ignore_errors=True)
    sym_dir.mkdir(parents=True, exist_ok=True)
    sym_pdbs = []
    for p in pdbs:
        sp = sym_dir / p.name
        if not sp.exists():
            sp.symlink_to(p)
            sym_pdbs.append(sp)
    fa = tmp_dir / "rdrp.fasta"
    SeqIO.write([SeqRecord(Seq(extract_ca_seq(p)), id=p.stem, description="") for p in sym_pdbs], fa, "fasta")

    phi6 = [p for p in sym_pdbs if "Phi6" in p.stem or "1HHS" in p.stem]
    euks = [p for p in sym_pdbs if p not in phi6]
    if not phi6:
        print("  [SKIP] Phi6 RdRp PDB not identified.")
        return
    q = phi6[0]
    us_rows = [run_usalign_pair((q.stem, q, t.stem, t, "RdRp_Sanity", "trim")) for t in euks]
    fs0, _ = run_foldseek_mode(sym_dir, "0", "RdRp_FS0", tmp_dir / "fs0.tsv", tmp_dir / "t0", True)
    fs2, _ = run_foldseek_mode(sym_dir, "2", "RdRp_FS2", tmp_dir / "fs2.tsv", tmp_dir / "t2", True)
    fs1, _ = run_foldseek_mode(sym_dir, "1", "RdRp_FS1", tmp_dir / "fs1.tsv", tmp_dir / "t1", False)
    mm_nm, _ = run_mmseqs_mode(fa, ["--mask", "0"], "RdRp_MMnm", tmp_dir / "mm.tsv", tmp_dir / "tm")

    out_rows = []
    for r in us_rows:
        cp = canon_pair(r["id1"], r["id2"])
        f0 = fs0.get(cp, (MISSING_BITS, 0.0, 0.0, 0.0, 0.0, MISSING_NLOG10E))
        f2 = fs2.get(cp, (MISSING_BITS, 0.0, 0.0, 0.0, 0.0, MISSING_NLOG10E))
        f1 = fs1.get(cp, (MISSING_BITS, 0.0, 0.0, 0.0, 0.0, MISSING_NLOG10E))
        mm = mm_nm.get(cp, (MISSING_BITS, 0.0, MISSING_NLOG10E))
        out_rows.append({
            "query": r["id1"], "target": r["id2"], "L1": r["L1"], "L2": r["L2"], "L_ali": r["L_ali"],
            "TM_min": r["TM_min"], "FS_3Di_bits": f0[0], "FS_3DiAA_bits": f2[0],
            "FS_3DiAA_E": 10.0 ** (-f2[5]) if f2[5] > -5 else float("nan"),
            "FS_TMalign_alntm": f1[1], "MM_nomask_bits": mm[0],
        })
    rdf = pd.DataFrame(out_rows)
    rdf.to_csv(OUT_DIR / "V2_03d_02_rdrp_sanity_check.csv", index=False)
    print(rdf.to_string(index=False, float_format=lambda x: f"{x:.3g}"))


# ----------------------------- MAIN -----------------------------
def main():
    for d in [OUT_DIR, PDB_TRIM_SYM, PDB_FULL_SYM]:
        d.mkdir(parents=True, exist_ok=True)
    # Clean symlinks safely
    for sdir in (PDB_TRIM_SYM, PDB_FULL_SYM):
        for p in sdir.glob("*.pdb"):
            p.unlink()

    print("=== [0/6] ENVIRONMENT & INPUT HYGIENE ===")
    fs_ver = subprocess.check_output([FOLDSEEK_BIN, "version"], text=True).strip()
    mm_ver = subprocess.check_output([MMSEQS_BIN, "version"], text=True).strip()
    print(f"Python={sys.version.split()[0]} | Foldseek={fs_ver} | MMseqs2={mm_ver} | SEED_BASE={SEED_BASE}")

    mdf_raw = pd.read_csv(MAN_CSV)
    n_lost = int((mdf_raw["tm_intact"] == 0).sum())
    print(f"Loaded manifest: {len(mdf_raw)} unique structures | excluded tm_intact==0 for primary analysis: {n_lost}")
    mdf = mdf_raw[mdf_raw["tm_intact"] == 1].copy().reset_index(drop=True)
    assert int((mdf[mdf["role"] == "NEG_REF"]["has_annot"] == 1).all()) == 1, "Unannotated NEG_REF detected!"
    assert mdf["record_id"].nunique() == len(mdf) and mdf["uniprot_acc"].nunique() == len(mdf)

    meta = {}
    seq_recs = []
    for _, r in mdf.iterrows():
        rid = r["record_id"]
        pt, pf = Path(r["pdb_trim"]), Path(r["pdb_full"])
        (PDB_TRIM_SYM / f"{rid}.pdb").symlink_to(pt)
        if pf.exists():
            (PDB_FULL_SYM / f"{rid}.pdb").symlink_to(pf)
        seq_recs.append(SeqRecord(Seq(extract_ca_seq(pt)), id=rid, description=""))
        meta[rid] = {
            "role": r["role"], "tier": r["tier"], "topo_class": r["topo_class"],
            "pos_subarch": str(r["pos_subarch"]), "pos_family": str(r["pos_family"]),
            "remote_superfam": str(r["remote_superfam"]) if pd.notna(r["remote_superfam"]) else "",
            "primary_pfam": str(r["primary_pfam"]) if pd.notna(r["primary_pfam"]) else "",
            "len_bin": str(r["len_bin"]), "n_res_trim": int(r["n_res_trim"]),
            "pfam": split_set(r["pfam_ids"]), "clan": split_set(r["pfam_clans"]),
            "ipr": split_set(r["interpro_ids"]), "g3d_h": split_set(r["gene3d_h"]),
            "g3d_t": split_set(r["gene3d_t"]), "ssf": split_set(r["supfam_ids"]),
        }
    all_fa = OUT_DIR / "all_trim.fasta"
    SeqIO.write(seq_recs, all_fa, "fasta")
    print(f"Prepared {len(meta)} tm_intact structures for ablation benchmark.")

    # [1/6] 5-Layer Leakage Audit & Stratified Pair Generation
    print("\n=== [1/6] 5-LAYER LEAKAGE AUDIT & STRATIFIED PAIR GENERATION ===")
    us_tasks = []
    leak_rows = []
    seq_only_audit_tasks = []

    for idx_t, neg_tier in enumerate(["NEG_0TM", "NEG_1TM", "NEG_2TM", "NEG_4TM"]):
        rng = step_rng(100 + idx_t)
        ids = mdf[mdf["tier"] == neg_tier]["record_id"].tolist()
        raw_n, seq_lk, struct_lk = 0, 0, 0
        by_bp = defaultdict(list)
        seq_only_pairs = []
        for i in range(len(ids)):
            for j in range(i + 1, len(ids)):
                a, b = ids[i], ids[j]
                raw_n += 1
                sl = is_seq_leaked(meta[a], meta[b])
                tl = is_struct_leaked(meta[a], meta[b])
                if sl:
                    seq_lk += 1
                if tl:
                    struct_lk += 1
                    if (not sl) and neg_tier == "NEG_4TM":
                        seq_only_pairs.append((a, b))
                else:
                    bp = canon_bin_pair(meta[a]["len_bin"], meta[b]["len_bin"])
                    by_bp[bp].append((a, b))

        picked = []
        for bp in sorted(by_bp.keys()):
            cands = by_bp[bp]
            if len(cands) > MAX_NEG_PER_BINPAIR:
                sel_i = rng.choice(len(cands), size=MAX_NEG_PER_BINPAIR, replace=False)
                picked.extend([cands[k] for k in sel_i])
            else:
                picked.extend(cands)
        if len(picked) > MAX_NEG_PER_TIER:
            sel_i = rng.choice(len(picked), size=MAX_NEG_PER_TIER, replace=False)
            picked = [picked[k] for k in sel_i]
        for a, b in picked:
            us_tasks.append((a, PDB_TRIM_SYM / f"{a}.pdb", b, PDB_TRIM_SYM / f"{b}.pdb", neg_tier, "trim"))
        leak_rows.append({
            "pair_class": neg_tier, "raw_pairs": raw_n,
            "removed_seq3layer": seq_lk, "removed_struct5layer": struct_lk,
            "extra_removed_by_G3D_SSF": struct_lk - seq_lk,
            "clean_pool": raw_n - struct_lk, "sampled": len(picked),
        })
        if neg_tier == "NEG_4TM" and seq_only_pairs:
            rng_s = step_rng(199)
            n_pick = min(MAX_SEQONLY_AUDIT, len(seq_only_pairs))
            for k in rng_s.choice(len(seq_only_pairs), size=n_pick, replace=False):
                a, b = seq_only_pairs[k]
                seq_only_audit_tasks.append((a, PDB_TRIM_SYM / f"{a}.pdb", b, PDB_TRIM_SYM / f"{b}.pdb", "AUDIT_4TM_G3D_SSF_LEAK", "trim"))

    # Cross-topology mismatch NEG_1TM_vs_4TM
    rng_ct = step_rng(150)
    ids1 = mdf[mdf["tier"] == "NEG_1TM"]["record_id"].tolist()
    ids4 = mdf[mdf["tier"] == "NEG_4TM"]["record_id"].tolist()
    ct_cands = [(a, b) for a in ids1 for b in ids4 if not is_struct_leaked(meta[a], meta[b])]
    if len(ct_cands) > MAX_CROSS_TOPO:
        ct_cands = [ct_cands[k] for k in rng_ct.choice(len(ct_cands), size=MAX_CROSS_TOPO, replace=False)]
    for a, b in ct_cands:
        us_tasks.append((a, PDB_TRIM_SYM / f"{a}.pdb", b, PDB_TRIM_SYM / f"{b}.pdb", "NEG_1TM_vs_4TM", "trim"))
    leak_rows.append({
        "pair_class": "NEG_1TM_vs_4TM", "raw_pairs": len(ids1) * len(ids4),
        "removed_seq3layer": -1, "removed_struct5layer": len(ids1) * len(ids4) - len(ct_cands),
        "extra_removed_by_G3D_SSF": -1, "clean_pool": len(ct_cands), "sampled": len(ct_cands),
    })

    # Within-Pfam positives (require >=5 intact proteins / family -> >=10 pairs!)
    dropped_fams = []
    pos_within_full = []
    for (subarch, fam), g in mdf[mdf["role"] == "POS_WITHIN"].groupby(["pos_subarch", "pos_family"]):
        ids = g["record_id"].tolist()
        if len(ids) < MIN_PROTS_PER_WITHIN_FAM:
            dropped_fams.append((subarch, fam, len(ids)))
            continue
        pcls = f"POS_WITHIN_{subarch}__{fam}"
        for i in range(len(ids)):
            for j in range(i + 1, len(ids)):
                a, b = ids[i], ids[j]
                us_tasks.append((a, PDB_TRIM_SYM / f"{a}.pdb", b, PDB_TRIM_SYM / f"{b}.pdb", pcls, "trim"))
                if subarch == "1TM_Helical" and (PDB_FULL_SYM / f"{a}.pdb").exists() and (PDB_FULL_SYM / f"{b}.pdb").exists():
                    pos_within_full.append((a, PDB_FULL_SYM / f"{a}.pdb", b, PDB_FULL_SYM / f"{b}.pdb", pcls, "full"))

    # Remote Cross-Pfam Superfamily positives (strict primary_pfam_1 != primary_pfam_2!)
    pos_remote_full = []
    for (tc, sf), g in mdf[mdf["role"] == "POS_REMOTE"].groupby(["topo_class", "remote_superfam"]):
        ids = g["record_id"].tolist()
        pcls = f"POS_REMOTE_{tc}__{sf}"
        for i in range(len(ids)):
            for j in range(i + 1, len(ids)):
                a, b = ids[i], ids[j]
                if meta[a]["primary_pfam"] == meta[b]["primary_pfam"]:
                    continue
                us_tasks.append((a, PDB_TRIM_SYM / f"{a}.pdb", b, PDB_TRIM_SYM / f"{b}.pdb", pcls, "trim"))
                if tc == "1TM" and (PDB_FULL_SYM / f"{a}.pdb").exists() and (PDB_FULL_SYM / f"{b}.pdb").exists():
                    pos_remote_full.append((a, PDB_FULL_SYM / f"{a}.pdb", b, PDB_FULL_SYM / f"{b}.pdb", pcls, "full"))

    # Full vs Trim sensitivity tasks
    sens_tasks = list(pos_within_full) + list(pos_remote_full)
    for idx_s, nt in enumerate(["NEG_1TM", "NEG_4TM"]):
        rng_s = step_rng(250 + idx_s)
        pool_t = [t for t in us_tasks if t[4] == nt]
        pick_n = min(500, len(pool_t))
        for k in rng_s.choice(len(pool_t), size=pick_n, replace=False):
            a, _, b, _, pcls, _ = pool_t[k]
            if (PDB_FULL_SYM / f"{a}.pdb").exists() and (PDB_FULL_SYM / f"{b}.pdb").exists():
                sens_tasks.append((a, PDB_FULL_SYM / f"{a}.pdb", b, PDB_FULL_SYM / f"{b}.pdb", pcls, "full"))

    leak_df = pd.DataFrame(leak_rows)
    leak_df.to_csv(OUT_DIR / "V2_03d_02_leakage_audit.csv", index=False)
    print(leak_df.to_string(index=False))
    if dropped_fams:
        print(f"Dropped {len(dropped_fams)} POS_WITHIN families with <{MIN_PROTS_PER_WITHIN_FAM} intact proteins (logged):")
        print(" ", dropped_fams[:15])

    # [2/6 & 3/6] Auto-resume if pairs CSV + all 6 raw engine TSVs are already cached
    pairs_csv = OUT_DIR / "V2_03d_02_all_pairs_ablation.csv"
    full_cache_csv = OUT_DIR / "V2_03d_02_full_pairs_raw.csv"
    fs0_tsv, fs2_tsv, fs1_tsv = OUT_DIR / "raw_fs_atype0.tsv", OUT_DIR / "raw_fs_atype2.tsv", OUT_DIR / "raw_fs_atype1.tsv"
    mm0_tsv, mm1_tsv, mm2_tsv = OUT_DIR / "raw_mm_default.tsv", OUT_DIR / "raw_mm_nomask.tsv", OUT_DIR / "raw_mm_profile.tsv"
    raw_ready = (
        pairs_csv.exists() and pairs_csv.stat().st_size > 10000
        and all(p.exists() and p.stat().st_size > 0 for p in [fs0_tsv, fs2_tsv, fs1_tsv, mm0_tsv, mm1_tsv, mm2_tsv])
    )

    if raw_ready:
        print(f"\n=== [RESUME] Loading cached {pairs_csv.name} (skipping US-align trim + Foldseek + MMseqs2) ===")
        pairs_df = pd.read_csv(pairs_csv)
        us_trim = pairs_df
        fs_logs = [{"resumed_from_cache": True}]
        mm_logs = [{"resumed_from_cache": True}]
        if full_cache_csv.exists() and full_cache_csv.stat().st_size > 1000:
            us_full = pd.read_csv(full_cache_csv)
        else:
            print(f"  [RESUME] Running only {len(sens_tasks)} full sensitivity US-align pairs (32 workers)...")
            full_rows = []
            with ProcessPoolExecutor(max_workers=32) as ex:
                for f in as_completed([ex.submit(run_usalign_pair, t) for t in sens_tasks]):
                    full_rows.append(f.result())
            assert len(full_rows) == len(sens_tasks)
            us_full = pd.DataFrame(full_rows)
            us_full.to_csv(full_cache_csv, index=False)
    else:
        # [2/6] US-align (trim + audit + full sensitivity)
        all_us = us_tasks + seq_only_audit_tasks + sens_tasks
        print(f"\n=== [2/6] RUNNING US-ALIGN ON {len(us_tasks)} trim + {len(seq_only_audit_tasks)} G3D/SSF-leak-audit + {len(sens_tasks)} full pairs (32 workers) ===")
        us_rows = []
        with ProcessPoolExecutor(max_workers=32) as ex:
            for f in as_completed([ex.submit(run_usalign_pair, t) for t in all_us]):
                us_rows.append(f.result())
        assert len(us_rows) == len(all_us), f"US-align lost pairs: {len(us_rows)} != {len(all_us)}"
        us_df_all = pd.DataFrame(us_rows)
        us_trim = us_df_all[us_df_all["mode"] == "trim"].copy().reset_index(drop=True)
        us_full = us_df_all[us_df_all["mode"] == "full"].copy().reset_index(drop=True)
        us_full.to_csv(full_cache_csv, index=False)

        # [3/6] Foldseek (3-mode ablation) & MMseqs2 (3-mode ablation)
        print("\n=== [3/6] RUNNING FOLDSEEK (atype=0/2/1) & MMSEQS2 (default/nomask/profile) ABLATIONS ===")
        fs_logs, mm_logs = [], []
        fs0, lg = run_foldseek_mode(PDB_TRIM_SYM, "0", "FS_3Di_only", fs0_tsv, OUT_DIR / "tmp_fs0", True); fs_logs.append(lg)
        fs2, lg = run_foldseek_mode(PDB_TRIM_SYM, "2", "FS_3Di_AA",   fs2_tsv, OUT_DIR / "tmp_fs2", True); fs_logs.append(lg)
        fs1, lg = run_foldseek_mode(PDB_TRIM_SYM, "1", "FS_TMalign",  fs1_tsv, OUT_DIR / "tmp_fs1", False); fs_logs.append(lg)

        mm0, lg = run_mmseqs_mode(all_fa, [], "MM_default", mm0_tsv, OUT_DIR / "tmp_mm0"); mm_logs.append(lg)
        mm1, lg = run_mmseqs_mode(all_fa, ["--mask", "0"], "MM_nomask", mm1_tsv, OUT_DIR / "tmp_mm1"); mm_logs.append(lg)
        mm2, lg = run_mmseqs_mode(all_fa, ["--mask", "0", "--num-iterations", "2"], "MM_profile", mm2_tsv, OUT_DIR / "tmp_mm2"); mm_logs.append(lg)

        # Merge all scores cleanly (missing bits = -1e6, strictly below any real negative alignment bits!)
        def attach_scores(df_in: pd.DataFrame) -> pd.DataFrame:
            out = df_in.copy()
            cps = [canon_pair(a, b) for a, b in zip(out["id1"], out["id2"])]
            d0 = [fs0.get(cp, (MISSING_BITS, 0.0, 0.0, 0.0, 0.0, MISSING_NLOG10E)) for cp in cps]
            d2 = [fs2.get(cp, (MISSING_BITS, 0.0, 0.0, 0.0, 0.0, MISSING_NLOG10E)) for cp in cps]
            d1 = [fs1.get(cp, (MISSING_BITS, 0.0, 0.0, 0.0, 0.0, MISSING_NLOG10E)) for cp in cps]
            m0 = [mm0.get(cp, (MISSING_BITS, 0.0, MISSING_NLOG10E)) for cp in cps]
            m1 = [mm1.get(cp, (MISSING_BITS, 0.0, MISSING_NLOG10E)) for cp in cps]
            m2 = [mm2.get(cp, (MISSING_BITS, 0.0, MISSING_NLOG10E)) for cp in cps]

            out["FS0_3Di_bits"], out["FS0_alntm"], out["FS0_tm_min"], out["FS0_lddt"], out["FS0_prob"], out["FS0_nlog10E"] = zip(*d0)
            out["FS2_3DiAA_bits"], out["FS2_alntm"], out["FS2_tm_min"], out["FS2_lddt"], out["FS2_prob"], out["FS2_nlog10E"] = zip(*d2)
            out["FS1_TMalign_bits"], out["FS1_TMalign_alntm"], out["FS1_TMalign_tm_min"], out["FS1_TMalign_lddt"], _, _ = zip(*d1)
            out["MM_def_bits"], out["MM_def_pident"], out["MM_def_nlog10E"] = zip(*m0)
            out["MM_nomask_bits"], out["MM_nomask_pident"], out["MM_nomask_nlog10E"] = zip(*m1)
            out["MM_prof_bits"], out["MM_prof_pident"], out["MM_prof_nlog10E"] = zip(*m2)
            out["bin_pair"] = [canon_bin_pair(meta[a]["len_bin"], meta[b]["len_bin"]) for a, b in zip(out["id1"], out["id2"])]
            out["pos_group"] = out["pair_class"].map(lambda x: x.split("__", 1)[1] if "__" in x else x)
            return out

        pairs_df = attach_scores(us_trim)
        pairs_df.to_csv(pairs_csv, index=False)

    # [4/6] Structural-superfamily leakage check + Per-Length-Bin Null Table
    print("\n================ [A] EXTRA 4-TM PAIRS REMOVED ONLY BY GENE3D/SUPFAM vs CLEAN NEG_4TM ================")
    aud = pairs_df[pairs_df["pair_class"] == "AUDIT_4TM_G3D_SSF_LEAK"]
    c4 = pairs_df[pairs_df["pair_class"] == "NEG_4TM"]
    for nm, sub in [("G3D/SSF_Leaked_4TM", aud), ("Clean_5Layer_NEG_4TM", c4)]:
        if len(sub) > 0:
            v_fs2 = sub["FS2_3DiAA_bits"].replace(MISSING_BITS, np.nan).dropna()
            print(
                f"  {nm:<22} n={len(sub):4d} | TM_min med={sub['TM_min'].median():.3f} p99={sub['TM_min'].quantile(0.99):.3f} max={sub['TM_min'].max():.3f} | "
                f"FS2_bits p95={v_fs2.quantile(0.95) if len(v_fs2) else np.nan:.1f} p99={v_fs2.quantile(0.99) if len(v_fs2) else np.nan:.1f} max={v_fs2.max() if len(v_fs2) else np.nan:.1f}"
            )

    print("\n================ [B] PER-LENGTH-BIN CLEAN NULL QUANTILES (5-LAYER LEAK-FREE) ================")
    lb_rows = []
    for nt in ["NEG_0TM", "NEG_1TM", "NEG_2TM", "NEG_4TM"]:
        sub_t = pairs_df[pairs_df["pair_class"] == nt]
        for bp in sorted(sub_t["bin_pair"].unique()):
            s = sub_t[sub_t["bin_pair"] == bp]
            if len(s) < 30:
                continue
            lb_rows.append({
                "tier": nt, "bin_pair": bp, "n": len(s),
                "TM_min_p95": s["TM_min"].quantile(0.95), "TM_min_p99": s["TM_min"].quantile(0.99), "TM_min_max": s["TM_min"].max(),
                "TM_max_p99": s["TM_max"].quantile(0.99),
                "FS0_bits_p99": s["FS0_3Di_bits"].replace(MISSING_BITS, 0.0).quantile(0.99),
                "FS2_bits_p99": s["FS2_3DiAA_bits"].replace(MISSING_BITS, 0.0).quantile(0.99),
                "FS2_bits_max": s["FS2_3DiAA_bits"].replace(MISSING_BITS, 0.0).max(),
            })
    lb_df = pd.DataFrame(lb_rows)
    lb_df.to_csv(OUT_DIR / "V2_03d_02_nulls_by_length_bin.csv", index=False)
    print(lb_df.to_string(index=False, float_format=lambda x: f"{x:.3f}"))

    # P0-5 Top-20 Negative Tail Audit (saved) + Top-5 print for NEG_4TM & NEG_1TM
    print("\n================ [B2] NEGATIVE TAIL AUDIT (TOP 5 BY FS2_3DiAA_bits) ================")
    tail_parts = []
    for nt in ["NEG_0TM", "NEG_1TM", "NEG_2TM", "NEG_4TM"]:
        sub_t = pairs_df[pairs_df["pair_class"] == nt].sort_values("FS2_3DiAA_bits", ascending=False).head(20).copy()
        sub_t["primary_pfam1"] = sub_t["id1"].map(lambda x: meta.get(x, {}).get("primary_pfam", ""))
        sub_t["primary_pfam2"] = sub_t["id2"].map(lambda x: meta.get(x, {}).get("primary_pfam", ""))
        tail_parts.append(sub_t)
        if nt in {"NEG_1TM", "NEG_4TM"}:
            print(f"--- {nt} Top 5 ---")
            print(sub_t.head(5)[[
                "id1", "primary_pfam1", "id2", "primary_pfam2",
                "L1", "L2", "TM_min", "FS0_3Di_bits", "FS2_3DiAA_bits", "MM_nomask_bits"
            ]].to_string(index=False))
    pd.concat(tail_parts, ignore_index=True).to_csv(OUT_DIR / "V2_03d_02_neg_tail_top20.csv", index=False)

    # P0-5 Pfam-annotated-only negative tail sensitivity audit
    print("\n================ [B3] PFAM-ONLY NEGATIVE TAIL SENSITIVITY (All_Annotated vs Both_Have_Pfam) ================")
    pf_rows = []
    for nt in ["NEG_0TM", "NEG_1TM", "NEG_2TM", "NEG_4TM"]:
        sub_all = pairs_df[pairs_df["pair_class"] == nt]
        both_pf = sub_all[
            sub_all["id1"].map(lambda x: bool(meta.get(x, {}).get("primary_pfam", "")))
            & sub_all["id2"].map(lambda x: bool(meta.get(x, {}).get("primary_pfam", "")))
        ]
        for lbl, ss in [("All_Annotated", sub_all), ("Both_Have_Pfam", both_pf)]:
            if len(ss) == 0:
                continue
            fs2_clean = ss["FS2_3DiAA_bits"].replace(MISSING_BITS, 0.0)
            pf_rows.append({
                "tier": nt, "subset": lbl, "n": len(ss),
                "TM_min_p95": ss["TM_min"].quantile(0.95), "TM_min_p99": ss["TM_min"].quantile(0.99), "TM_min_max": ss["TM_min"].max(),
                "FS2_bits_p95": fs2_clean.quantile(0.95), "FS2_bits_p99": fs2_clean.quantile(0.99), "FS2_bits_max": fs2_clean.max(),
            })
    pf_df = pd.DataFrame(pf_rows)
    pf_df.to_csv(OUT_DIR / "V2_03d_02_pfam_only_sensitivity.csv", index=False)
    print(pf_df.to_string(index=False, float_format=lambda x: f"{x:.3f}"))

    # [5/6] Main Benchmark: Unmatched vs Length-Matched + Full Ablation + Dual Bootstrap CIs
    ENGINES = [
        ("USalign_TM_min",   "TM_min"),
        ("USalign_TM_max",   "TM_max"),
        ("FS0_3Di_bits",     "FS0_3Di_bits"),
        ("FS0_3Di_nlogE",    "FS0_nlog10E"),
        ("FS2_3DiAA_bits",   "FS2_3DiAA_bits"),
        ("FS2_3DiAA_nlogE",  "FS2_nlog10E"),
        ("FS2_alntm",        "FS2_alntm"),
        ("FS2_lddt",         "FS2_lddt"),
        ("FS2_prob",         "FS2_prob"),
        ("FS1_TMalign_alntm","FS1_TMalign_alntm"),
        ("MM_def_bits",      "MM_def_bits"),
        ("MM_nomask_bits",   "MM_nomask_bits"),
        ("MM_prof_bits",     "MM_prof_bits"),
        ("Length_ratio",     "Length_ratio"),
    ]

    STRATA = [
        ("WITHIN_1TM_Helical",    "NEG_1TM", "POS_WITHIN_1TM_Helical__"),
        ("WITHIN_1TM_ExtDomain",  "NEG_1TM", "POS_WITHIN_1TM_ExtDomain__"),
        ("WITHIN_2TM",            "NEG_2TM", "POS_WITHIN_2TM__"),
        ("WITHIN_Polytopic4TM",   "NEG_4TM", "POS_WITHIN_Polytopic4TM__"),
        ("REMOTE_1TM",            "NEG_1TM", "POS_REMOTE_1TM__"),
        ("REMOTE_2TM",            "NEG_2TM", "POS_REMOTE_2TM__"),
        ("REMOTE_Polytopic4TM",   "NEG_4TM", "POS_REMOTE_Polytopic4TM__"),
    ]

    bench_rows, conf_rows, twi_rows = [], [], []
    print("\n================ [C] LENGTH-MATCHING VERIFICATION (Length_ratio & Length_LogReg AUROC) ================")
    for idx_s, (st_name, neg_cls, pos_pref) in enumerate(STRATA):
        pos_all = pairs_df[pairs_df["pair_class"].str.startswith(pos_pref)].copy().reset_index(drop=True)
        neg_all = pairs_df[pairs_df["pair_class"] == neg_cls].copy().reset_index(drop=True)
        if len(pos_all) < 10 or len(neg_all) < 100:
            continue
        rng_lm = step_rng(300 + idx_s)
        neg_lm = sample_length_matched_neg(pos_all, neg_all, rng_lm)
        if len(neg_lm) < 50:
            continue

        # Check Length_ratio & Length_LogReg AUROC before vs after length matching
        df_unm = pd.concat([pos_all.assign(label=1), neg_all.assign(label=0)], ignore_index=True)
        df_lm = pd.concat([pos_all.assign(label=1), neg_lm.assign(label=0)], ignore_index=True)
        lr_unm = roc_auc_tie_unbiased(df_unm["label"], df_unm["Length_ratio"])
        lr_lm = roc_auc_tie_unbiased(df_lm["label"], df_lm["Length_ratio"])
        lreg_unm = roc_auc_tie_unbiased(df_unm["label"], fit_cv_length_logreg(df_unm, 400 + idx_s))
        lreg_lm = roc_auc_tie_unbiased(df_lm["label"], fit_cv_length_logreg(df_lm, 500 + idx_s))
        conf_rows.append({
            "stratum": st_name, "n_pos": len(pos_all), "n_fams": pos_all["pos_group"].nunique(),
            "n_neg_unm": len(neg_all), "n_neg_lm": len(neg_lm),
            "LenRatio_AUROC_unm": lr_unm, "LenRatio_AUROC_lm": lr_lm,
            "LenLogReg_AUROC_unm": lreg_unm, "LenLogReg_AUROC_lm": lreg_lm,
        })

        # Evaluate ALL engines on length-matched negative pool
        y_lm = df_lm["label"].to_numpy(dtype=np.int32)
        n_fams = int(pos_all["pos_group"].nunique())
        n_pprots = len(set(pos_all["id1"]).union(set(pos_all["id2"])))
        twi_mask = pos_all["MM_nomask_bits"].to_numpy(dtype=np.float64) < 30.0
        pos_twi = pos_all[twi_mask].copy().reset_index(drop=True)

        for ei, (elbl, col) in enumerate(ENGINES):
            sc_lm = df_lm[col].to_numpy(dtype=np.float64)
            auroc = roc_auc_tie_unbiased(y_lm, sc_lm)
            auprc = pr_auc_tie_unbiased(y_lm, sc_lm)
            tpr1_ex, fpr1_ex = tpr_at_exact_fpr(y_lm, sc_lm, 0.01, step_rng(1000 + idx_s * 50 + ei))
            tpr5_ex, fpr5_ex = tpr_at_exact_fpr(y_lm, sc_lm, 0.05, step_rng(2000 + idx_s * 50 + ei))
            bs1 = dual_bootstrap_tpr(pos_all, neg_lm, col, 0.01, step_rng(3000 + idx_s * 50 + ei), step_rng(4000 + idx_s * 50 + ei))
            ho1 = repeated_node_splits_fpr_tpr(pos_all, neg_lm, col, 0.01, step_rng(5000 + idx_s * 50 + ei))
            bench_rows.append({
                "stratum": st_name, "n_pos": len(pos_all), "n_fams": n_fams, "n_pos_prots": n_pprots,
                "n_neg_lm": len(neg_lm), "engine": elbl,
                "AUROC_lm": auroc, "AUPRC_lm": auprc,
                "TPR_FPR5_tiebrk": tpr5_ex, "actual_FPR5": fpr5_ex,
                "TPR_FPR1_tiebrk": tpr1_ex, "actual_FPR1": fpr1_ex,
                "NodeCI_lo": bs1["node_ci_lo"], "NodeCI_hi": bs1["node_ci_hi"],
                "FamMacro_TPR1": bs1["fam_macro_tpr"], "FamCI_lo": bs1["fam_ci_lo"], "FamCI_hi": bs1["fam_ci_hi"],
                "HO_FPR1_mean": ho1["ho_fpr_mean"], "HO_FPR1_sd": ho1["ho_fpr_sd"], "HO_TPR1_mean": ho1["ho_tpr_mean"],
            })
            if len(pos_twi) >= 5 and elbl in {"USalign_TM_min", "FS0_3Di_bits", "FS2_3DiAA_bits", "FS2_alntm", "FS2_lddt", "FS2_prob", "FS1_TMalign_alntm", "MM_prof_bits"}:
                df_tw = pd.concat([pos_twi.assign(label=1), neg_lm.assign(label=0)], ignore_index=True)
                yt = df_tw["label"].to_numpy(dtype=np.int32)
                st_tw = df_tw[col].to_numpy(dtype=np.float64)
                tw_t1, tw_f1 = tpr_at_exact_fpr(yt, st_tw, 0.01, step_rng(6000 + idx_s * 50 + ei))
                twi_rows.append({
                    "stratum": st_name, "n_twi_pos": len(pos_twi), "frac_twi": len(pos_twi) / len(pos_all),
                    "n_neg_lm": len(neg_lm), "engine": elbl,
                    "AUROC_twi": roc_auc_tie_unbiased(yt, st_tw),
                    "TPR_FPR1_twi": tw_t1, "actual_FPR1": tw_f1,
                })

    conf_df = pd.DataFrame(conf_rows)
    conf_df.to_csv(OUT_DIR / "V2_03d_02_length_match_check.csv", index=False)
    print(conf_df.to_string(index=False, float_format=lambda x: f"{x:.3f}"))

    bench_df = pd.DataFrame(bench_rows)
    bench_df.to_csv(OUT_DIR / "V2_03d_02_main_benchmark_lm.csv", index=False)
    twi_df = pd.DataFrame(twi_rows)
    twi_df.to_csv(OUT_DIR / "V2_03d_02_twilight_zone_recall.csv", index=False)

    print("\n================ [D] LENGTH-MATCHED MAIN BENCHMARK (EXACT FPR=1% TIE-BROKEN + DUAL CIs) ================")
    show_eng = ["USalign_TM_min", "USalign_TM_max", "FS0_3Di_bits", "FS2_3DiAA_bits", "FS2_alntm", "FS2_lddt", "FS1_TMalign_alntm", "MM_def_bits", "MM_nomask_bits", "MM_prof_bits", "Length_ratio"]
    print(bench_df[bench_df["engine"].isin(show_eng)][[
        "stratum", "n_pos", "n_fams", "n_neg_lm", "engine", "AUROC_lm",
        "TPR_FPR1_tiebrk", "NodeCI_lo", "NodeCI_hi", "FamMacro_TPR1", "FamCI_lo", "FamCI_hi", "HO_FPR1_mean"
    ]].to_string(index=False, float_format=lambda x: f"{x:.3f}"))

    print("\n================ [E] TRUE TWILIGHT-ZONE (MM_nomask_bits < 30) RECALL AT EXACT FPR=1% ================")
    print(twi_df.to_string(index=False, float_format=lambda x: f"{x:.3f}"))

    # [6/6] Full vs Trim Sensitivity (exact matched pairs — zero A6 ambiguity)
    print("\n================ [F] FULL vs TRIM SENSITIVITY (EXACT MATCHED PAIRS) ================")
    sens_rows = []
    for lbl, filt in [
        ("NEG_1TM", us_full["pair_class"] == "NEG_1TM"),
        ("NEG_4TM", us_full["pair_class"] == "NEG_4TM"),
        ("POS_WITHIN_1TM_Helical", us_full["pair_class"].str.startswith("POS_WITHIN_1TM_Helical__")),
        ("POS_REMOTE_1TM", us_full["pair_class"].str.startswith("POS_REMOTE_1TM__")),
    ]:
        sf = us_full[filt][["id1", "id2", "TM_min"]].rename(columns={"TM_min": "TM_min_full"})
        st = us_trim[["id1", "id2", "TM_min"]].rename(columns={"TM_min": "TM_min_trim"})
        mg = sf.merge(st, on=["id1", "id2"])
        if len(mg) > 0:
            ad = (mg["TM_min_trim"] - mg["TM_min_full"]).abs()
            sens_rows.append({
                "subset": lbl, "n_matched": len(mg),
                "med_full": mg["TM_min_full"].median(), "med_trim": mg["TM_min_trim"].median(),
                "med_signed_diff": (mg["TM_min_trim"] - mg["TM_min_full"]).median(),
                "med_abs_diff": ad.median(), "p95_abs_diff": ad.quantile(0.95), "max_abs_diff": ad.max(),
            })
    sens_df = pd.DataFrame(sens_rows)
    sens_df.to_csv(OUT_DIR / "V2_03d_02_full_vs_trim.csv", index=False)
    print(sens_df.to_string(index=False, float_format=lambda x: f"{x:.4f}"))

    # Downgraded Track 0 RdRp Pipeline Sanity Check
    run_rdrp_sanity_check()

    # Reproducibility metadata + FULL SHA-256 (incl. script, input manifest, raw engine outputs, all CSVs!)
    meta_json = OUT_DIR / "V2_03d_02_run_metadata.json"
    meta_json.write_text(json.dumps({
        "python": sys.version,
        "foldseek_version": fs_ver,
        "mmseqs_version": mm_ver,
        "seed_base": SEED_BASE,
        "n_structures_tm_intact": len(mdf),
        "n_excluded_tm_lost": n_lost,
        "dropped_within_fams_lt5": dropped_fams,
        "foldseek_logs": fs_logs,
        "mmseqs_logs": mm_logs,
    }, indent=2), encoding="utf-8")

    sha_tsv = OUT_DIR / "V2_03d_02_SHA256.tsv"
    to_hash = [
        Path(__file__).resolve(), MAN_CSV,
        fs0_tsv, fs2_tsv, fs1_tsv, mm0_tsv, mm1_tsv, mm2_tsv,
        pairs_csv, leak_df_p := (OUT_DIR / "V2_03d_02_leakage_audit.csv"),
        OUT_DIR / "V2_03d_02_nulls_by_length_bin.csv",
        OUT_DIR / "V2_03d_02_length_match_check.csv",
        OUT_DIR / "V2_03d_02_main_benchmark_lm.csv",
        OUT_DIR / "V2_03d_02_twilight_zone_recall.csv",
        OUT_DIR / "V2_03d_02_neg_tail_top20.csv",
        OUT_DIR / "V2_03d_02_pfam_only_sensitivity.csv",
        OUT_DIR / "V2_03d_02_rdrp_sanity_check.csv",
        OUT_DIR / "V2_03d_02_full_vs_trim.csv",
        meta_json,
    ]
    with sha_tsv.open("w", encoding="utf-8") as fh:
        for p in to_hash:
            if p.exists():
                rel = p.relative_to(NEW_ROOT) if NEW_ROOT in p.parents else p
                fh.write(f"{sha256_file(p)}\t{rel}\n")
    print(f"\n[DONE] All V2.03d_02 ablation outputs & FULL SHA-256 saved to: {OUT_DIR}")


if __name__ == "__main__":
    main()
