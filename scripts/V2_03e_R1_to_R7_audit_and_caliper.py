#!/usr/bin/env python3
"""
V2_03e_R1_to_R7_audit_and_caliper.py
Closes Part I Round-2 Red-Team Items R1 through R7 + N4/N5/N8/N9 using frozen V2.03d artifacts.

Reads:
  /data/em_bioinfo/duplornaviricota_cross_order/v2_03_definitive_benchmark/
Writes:
  /data/em_bioinfo/duplornaviricota_cross_order/v2_03_definitive_benchmark/eval_r1_r7/
"""

import csv
import hashlib
import json
import math
import re
import shutil
import subprocess
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.stats import rankdata

csv.field_size_limit(min(sys.maxsize, 10_000_000))

# ----------------------------- PATHS & CONSTANTS -----------------------------
NEW_ROOT = Path("/data/em_bioinfo/duplornaviricota_cross_order")
BASE_DIR = NEW_ROOT / "v2_03_definitive_benchmark"
SNAP_TM = BASE_DIR / "snapshots/uniprot_sp_tm_45_250.tsv"
SNAP_SOL = BASE_DIR / "snapshots/uniprot_sp_sol_45_250.tsv"
MAN_CSV = BASE_DIR / "V2_03d_master_manifest.csv"
EVAL_DIR = BASE_DIR / "eval_ablation"
PAIRS_CSV = EVAL_DIR / "V2_03d_02_all_pairs_ablation.csv"
PDB_TRIM_SYM = EVAL_DIR / "pdbs_trim"
PDB_FULL_SYM = EVAL_DIR / "pdbs_full"

OUT_DIR = BASE_DIR / "eval_r1_r7"
FOLDSEEK_BIN = shutil.which("foldseek") or "foldseek"

SEED_BASE = 8300
MISSING_BITS = -1.0e6
N_TIE_REPS = 50
N_NODE_SPLITS = 200
N_BOOT_NODE = 1000
N_BOOT_FAM = 1000
CALIPER_K = 4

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


def assign_len_bin(val: float) -> str:
    if val <= 95:
        return "Bin1_45_95"
    if val <= 155:
        return "Bin2_96_155"
    return "Bin3_156_250"


def parse_spans_str(spans_str: str) -> list[tuple[int, int]]:
    out = []
    for tok in str(spans_str or "").split(";"):
        if "-" in tok:
            a, b = tok.split("-", 1)
            out.append((int(a), int(b)))
    return out


def extract_ca_seq(pdb_path: Path) -> str:
    seq = []
    with pdb_path.open("r", encoding="utf-8", errors="ignore") as fh:
        for line in fh:
            if line.startswith("ATOM") and line[12:16].strip() == "CA":
                seq.append(AA3_TO_1.get(line[17:20].strip(), "A"))
    return "".join(seq)


def detect_cif_model_version(cif_path: Path, fetch_status: str) -> str:
    """Detect AFDB model version from CIF header metadata."""
    try:
        head = cif_path.read_text(encoding="utf-8", errors="ignore")[:25000]
    except Exception:
        return "missing"
    for v in ("v6", "v5", "v4", "v3", "v2"):
        if re.search(rf"model_{v}|version[\s'\"]*[:=]?[\s'\"]*{v[1:]}|_ma_model_list\.model_id\s+1\b", head, re.I):
            if re.search(rf"model_{v}", head, re.I):
                return v
    # Check _entry.id or AF-ACC-F1-model_vX
    m = re.search(r"AF-[A-Z0-9]+-F\d+-model_(v\d+)", head, re.I)
    if m:
        return m.group(1).lower()
    # Check _citation.year or _audit_revision_history.revision_date (v6 released 2025, v4 released 2022-11)
    m_date = re.search(r"^\s*1\s+(20\d{2}-\d{2}-\d{2})\b", head, re.M)
    m_rev = re.findall(r"(202[1-6]-\d{2}-\d{2})", head)
    if m_rev:
        latest = max(m_rev)
        if latest >= "2025-01-01":
            return "v6_by_date"
        if latest >= "2022-10-01":
            return "v4_by_date"
        if latest >= "2021-10-01":
            return "v2_v3_by_date"
    if fetch_status == "downloaded_v6":
        return "v6_by_status"
    return "unknown"


# ----------------------------- STATS HELPERS -----------------------------
def roc_auc_tie_avg(y: np.ndarray, scores: np.ndarray) -> float:
    y = np.asarray(y, dtype=np.int32)
    s = np.asarray(scores, dtype=np.float64)
    np_ = int(y.sum())
    nn_ = len(y) - np_
    if np_ == 0 or nn_ == 0:
        return float("nan")
    ranks = rankdata(s, method="average")
    return float((ranks[y == 1].sum() - np_ * (np_ + 1) / 2.0) / (np_ * nn_))


def tpr_at_exact_fpr(y: np.ndarray, scores: np.ndarray, target_fpr: float, rng: np.random.Generator) -> tuple[float, float]:
    pos_s = np.asarray(scores[y == 1], dtype=np.float64)
    neg_s = np.asarray(scores[y == 0], dtype=np.float64)
    if len(pos_s) == 0 or len(neg_s) == 0:
        return float("nan"), float("nan")
    scale = max(float(np.std(scores[scores > MISSING_BITS / 2])), 1.0) * 1.0e-12
    tprs, fprs = [], []
    for _ in range(N_TIE_REPS):
        pj = pos_s + rng.uniform(-0.5, 0.5, size=len(pos_s)) * scale
        nj = neg_s + rng.uniform(-0.5, 0.5, size=len(neg_s)) * scale
        k_neg = max(1, int(math.floor(target_fpr * len(nj))))
        thr = np.sort(nj)[-k_neg]
        tprs.append(float(np.mean(pj >= thr)))
        fprs.append(float(np.mean(nj >= thr)))
    return float(np.mean(tprs)), float(np.mean(fprs))


def fit_cv_length_logreg(df_sub: pd.DataFrame, seed_offset: int) -> np.ndarray:
    """5-fold pair-level CV L2 logistic regression on length features (conservative check)."""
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

        w = minimize(loss, np.zeros(Xtr.shape[1] + 1), method="L-BFGS-B").x
        oof[te] = Xte @ w[:-1] + w[-1]
    return oof


def caliper_match_post_trim(pos_df: pd.DataFrame, neg_df: pd.DataFrame, rng: np.random.Generator, k_per_pos: int = CALIPER_K):
    """
    Strict post-trim (smin, smax) +-10% caliper matching (fallback +-15% only if 0 matches at 10%).
    Excludes any unmatched positive explicitly (fixes N4 — never leaves unmatched positives in evaluation!).
    """
    p_smin = np.minimum(pos_df["L1"].to_numpy(np.float64), pos_df["L2"].to_numpy(np.float64))
    p_smax = np.maximum(pos_df["L1"].to_numpy(np.float64), pos_df["L2"].to_numpy(np.float64))
    n_smin = np.minimum(neg_df["L1"].to_numpy(np.float64), neg_df["L2"].to_numpy(np.float64))
    n_smax = np.maximum(neg_df["L1"].to_numpy(np.float64), neg_df["L2"].to_numpy(np.float64))

    matched_pos_idx = []
    chosen_neg_counts = Counter()
    n_10, n_15, n_unm = 0, 0, 0

    for i in range(len(pos_df)):
        sm, sx = p_smin[i], p_smax[i]
        m10 = np.where((np.abs(n_smin - sm) / sm <= 0.10) & (np.abs(n_smax - sx) / sx <= 0.10))[0]
        if len(m10) > 0:
            cands = m10
            n_10 += 1
        else:
            m15 = np.where((np.abs(n_smin - sm) / sm <= 0.15) & (np.abs(n_smax - sx) / sx <= 0.15))[0]
            if len(m15) > 0:
                cands = m15
                n_15 += 1
            else:
                n_unm += 1
                continue
        matched_pos_idx.append(i)
        # Prefer least-used negative pairs first to maximize unique negative diversity
        order = rng.permutation(cands)
        order = sorted(order, key=lambda idx_n: chosen_neg_counts[int(idx_n)])
        for idx_n in order[:k_per_pos]:
            chosen_neg_counts[int(idx_n)] += 1

    pos_m = pos_df.iloc[matched_pos_idx].copy().reset_index(drop=True)
    # Use unique selected negative pairs for honest unbiased unique-pair evaluation
    uniq_neg_idx = sorted(chosen_neg_counts.keys())
    neg_m = neg_df.iloc[uniq_neg_idx].copy().reset_index(drop=True)
    stats = {"n_pos_raw": len(pos_df), "n_pos_10pct": n_10, "n_pos_15pct": n_15, "n_pos_unmatched_dropped": n_unm,
             "n_pos_kept": len(pos_m), "n_neg_unique_matched": len(neg_m)}
    assert len(pos_m) + n_unm == len(pos_df)
    return pos_m, neg_m, stats


def eval_with_dual_ci_and_ho(pos_df: pd.DataFrame, neg_df: pd.DataFrame, col: str, target_fpr: float, rng_node, rng_fam, rng_ho) -> dict:
    neg_s = neg_df[col].to_numpy(dtype=np.float64)
    pos_s = pos_df[col].to_numpy(dtype=np.float64)
    k_neg = max(1, int(math.floor(target_fpr * len(neg_s))))
    thr = float(np.sort(neg_s)[-k_neg])
    n_gt = int(np.sum(neg_s > thr))
    n_eq = int(np.sum(neg_s == thr))
    tie_p = ((max(0, k_neg - n_gt)) / n_eq) if n_eq > 0 else 0.0
    pos_hits = np.where(pos_s > thr, 1.0, np.where(pos_s == thr, tie_p, 0.0))
    pair_tpr = float(np.mean(pos_hits))
    fam_vals = pos_df.assign(_h=pos_hits).groupby("pos_group")["_h"].mean()
    fam_tpr = float(fam_vals.mean())

    # Protein-node cluster bootstrap (with exact weighted tie-break!)
    p_nodes = sorted(set(pos_df["id1"]).union(set(pos_df["id2"])))
    n_nodes = sorted(set(neg_df["id1"]).union(set(neg_df["id2"])))
    p_map = {n: i for i, n in enumerate(p_nodes)}
    n_map = {n: i for i, n in enumerate(n_nodes)}
    pi1 = np.array([p_map[x] for x in pos_df["id1"]])
    pi2 = np.array([p_map[x] for x in pos_df["id2"]])
    ni1 = np.array([n_map[x] for x in neg_df["id1"]])
    ni2 = np.array([n_map[x] for x in neg_df["id2"]])
    ord_n = np.argsort(neg_s)
    neg_sorted = neg_s[ord_n]

    node_boots = []
    for _ in range(N_BOOT_NODE):
        pw = np.bincount(rng_node.integers(0, len(p_nodes), size=len(p_nodes)), minlength=len(p_nodes))
        nw = np.bincount(rng_node.integers(0, len(n_nodes), size=len(n_nodes)), minlength=len(n_nodes))
        ew_p = pw[pi1] * pw[pi2]
        ew_n = nw[ni1] * nw[ni2]
        if ew_p.sum() == 0 or ew_n.sum() == 0:
            continue
        cs = np.cumsum(ew_n[ord_n])
        t_idx = int(np.searchsorted(cs, (1.0 - target_fpr) * cs[-1], side="left"))
        t_b = neg_sorted[min(t_idx, len(neg_sorted) - 1)]
        w_gt = float(np.sum(ew_n[neg_s > t_b]))
        w_eq = float(np.sum(ew_n[neg_s == t_b]))
        tie_b = float(np.clip((target_fpr * float(np.sum(ew_n)) - w_gt) / w_eq, 0.0, 1.0)) if w_eq > 0 else 0.0
        p_hit_b = np.where(pos_s > t_b, 1.0, np.where(pos_s == t_b, tie_b, 0.0))
        node_boots.append(float(np.sum(ew_p * p_hit_b) / np.sum(ew_p)))

    # Fixed-threshold family cluster bootstrap (explicitly labeled!)
    f_arr = fam_vals.to_numpy(dtype=np.float64)
    fam_boots = [float(np.mean(rng_fam.choice(f_arr, size=len(f_arr), replace=True))) for _ in range(N_BOOT_FAM)]

    # 200x 50/50 negative-node held-out split
    n_arr = np.array(n_nodes)
    half = len(n_arr) // 2
    nid1 = neg_df["id1"].to_numpy()
    nid2 = neg_df["id2"].to_numpy()
    ho_fprs, ho_tprs = [], []
    for _ in range(N_NODE_SPLITS):
        perm = rng_ho.permutation(n_arr)
        tr_s, te_s = set(perm[:half]), set(perm[half:])
        tr_m = np.array([(a in tr_s and b in tr_s) for a, b in zip(nid1, nid2)])
        te_m = np.array([(a in te_s and b in te_s) for a, b in zip(nid1, nid2)])
        if tr_m.sum() < 30 or te_m.sum() < 30:
            continue
        t_ho = float(np.quantile(neg_s[tr_m], 1.0 - target_fpr, method="higher"))
        ho_fprs.append(float(np.mean(neg_s[te_m] > t_ho)))
        ho_tprs.append(float(np.mean(pos_s > t_ho)))

    return {
        "pair_tpr": pair_tpr,
        "node_ci_lo": float(np.quantile(node_boots, 0.025)) if node_boots else float("nan"),
        "node_ci_hi": float(np.quantile(node_boots, 0.975)) if node_boots else float("nan"),
        "fam_macro_fixedthr": fam_tpr,
        "fam_ci_lo_fixedthr": float(np.quantile(fam_boots, 0.025)) if fam_boots else float("nan"),
        "fam_ci_hi_fixedthr": float(np.quantile(fam_boots, 0.975)) if fam_boots else float("nan"),
        "ho_fpr_mean": float(np.mean(ho_fprs)) if ho_fprs else float("nan"),
        "ho_tpr_mean": float(np.mean(ho_tprs)) if ho_tprs else float("nan"),
        "ho_tpr_sd": float(np.std(ho_tprs)) if ho_tprs else float("nan"),
    }


def overlap_frac(start: int, end: int, spans: list[tuple[int, int]]) -> float:
    if end < start or not spans:
        return 0.0
    ov = 0
    for s, e in spans:
        lo, hi = max(start, s), min(end, e)
        if hi >= lo:
            ov += (hi - lo + 1)
    return ov / max(end - start + 1, 1)


# ----------------------------- MAIN -----------------------------
def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    print("=== [0/7] CHECKING FROZEN V2.03d INPUTS ===")
    for p in (SNAP_TM, SNAP_SOL, MAN_CSV, PAIRS_CSV):
        if not p.exists():
            raise FileNotFoundError(f"Missing required V2.03d input: {p}")
    print(f"Python={sys.version.split()[0]} | Foldseek={subprocess.check_output([FOLDSEEK_BIN, 'version'], text=True).strip()}")

    # [1/7] R6 (N8): Audit soluble 13,500 snapshot count
    print("\n================ [1/7] R6 (N8): SOLUBLE 0-TM SNAPSHOT AUDIT ================")
    sol_rows = []
    with SNAP_SOL.open("r", encoding="utf-8", errors="replace") as fh:
        for r in csv.DictReader(fh, delimiter="\t"):
            lin = set(re.findall(r"\d+", r.get("Taxonomic lineage (Ids)", "")))
            dom = "Eukaryota" if "2759" in lin else ("Bacteria" if "2" in lin else ("Archaea" if "2157" in lin else "Other"))
            seq_len = len((r.get("Sequence") or "").strip())
            pf = (r.get("Pfam") or "").split(";")[0].strip()
            sol_rows.append({"acc": r.get("Entry", ""), "dom": dom, "len_bin": assign_len_bin(seq_len),
                             "org": r.get("Organism", ""), "pfam0": pf})
    sol_aud = pd.DataFrame(sol_rows)
    sol_tbl = sol_aud.groupby(["dom", "len_bin"], as_index=False).agg(
        n_rows=("acc", "count"), n_uniq_acc=("acc", "nunique"),
        n_uniq_org=("org", "nunique"), n_uniq_pfam0=("pfam0", "nunique")
    )
    sol_tbl.to_csv(OUT_DIR / "V2_03e_R6_soluble_snapshot_audit.csv", index=False)
    print(sol_tbl.to_string(index=False))

    # [2/7] R4: AFDB model version + CIF-vs-UniProt exact seq match + Helical vs Beta-strand TM audit
    print("\n================ [2/7] R4: AFDB VERSION, SEQ IDENTITY & HELICAL/BETA AUDIT ================")
    snap_seq, snap_tm_type = {}, {}
    for sn_p, is_tm in [(SNAP_TM, True), (SNAP_SOL, False)]:
        with sn_p.open("r", encoding="utf-8", errors="replace") as fh:
            for r in csv.DictReader(fh, delimiter="\t"):
                acc = (r.get("Entry") or "").strip()
                snap_seq[acc] = (r.get("Sequence") or "").strip().upper()
                if not is_tm:
                    snap_tm_type[acc] = "Soluble_0TM"
                else:
                    ft = (r.get("Transmembrane") or "").lower()
                    has_beta = "beta" in ft
                    has_hel = "helical" in ft
                    if has_beta:
                        snap_tm_type[acc] = "Contains_BetaStrand"
                    elif has_hel:
                        snap_tm_type[acc] = "Helical_Only"
                    else:
                        snap_tm_type[acc] = "Other_TM"

    mdf = pd.read_csv(MAN_CSV)
    afdb_vers, seq_matches, len_diffs, tm_types = [], [], [], []
    for r in mdf.itertuples(index=False):
        afdb_vers.append(detect_cif_model_version(Path(r.cif_path), str(r.fetch_status)))
        cif_s = extract_ca_seq(Path(r.pdb_full))
        u_s = snap_seq.get(r.uniprot_acc, "")
        seq_matches.append(int(cif_s == u_s))
        len_diffs.append(len(cif_s) - len(u_s))
        tm_types.append(snap_tm_type.get(r.uniprot_acc, "Unknown"))

    mdf["afdb_model_version"] = afdb_vers
    mdf["cif_seq_exact_match"] = seq_matches
    mdf["cif_len_diff"] = len_diffs
    mdf["tm_type"] = tm_types
    mdf["helical_only"] = (mdf["tm_type"].isin(["Helical_Only", "Soluble_0TM"])).astype(int)
    mdf.to_csv(OUT_DIR / "V2_03e_manifest_r4_audited.csv", index=False)

    print("AFDB model version x role:")
    print(pd.crosstab(mdf["afdb_model_version"], mdf["role"]).to_string())
    print(f"\nCIF-vs-UniProt exact sequence match: {sum(seq_matches)}/{len(mdf)} ({100.0*sum(seq_matches)/len(mdf):.2f}%) | len_diff!=0: {sum(1 for d in len_diffs if d != 0)}")
    print("\nTM annotation type x tier:")
    print(pd.crosstab(mdf["tier"], mdf["tm_type"]).to_string())

    meta = mdf.set_index("record_id").to_dict("index")

    # [3/7] R2: Foldseek coordinate run on trim PDBs -> POS_REMOTE superfamily & tm_aln_frac audit
    print("\n================ [3/7] R2: POS_REMOTE SUPERFAMILY COMPOSITION & TM OVERLAP ================")
    fs_coord_tsv = OUT_DIR / "raw_fs2_coords.tsv"
    if not (fs_coord_tsv.exists() and fs_coord_tsv.stat().st_size > 10000):
        tmp_c = OUT_DIR / "tmp_fsc"
        shutil.rmtree(tmp_c, ignore_errors=True)
        subprocess.run([
            FOLDSEEK_BIN, "easy-search", str(PDB_TRIM_SYM), str(PDB_TRIM_SYM), str(fs_coord_tsv), str(tmp_c),
            "--alignment-type", "2", "--exhaustive-search", "1", "-e", "1000", "--threads", "32",
            "--format-output", "query,target,qstart,qend,tstart,tend,alnlen,bits", "-v", "0"
        ], check=True)
        shutil.rmtree(tmp_c, ignore_errors=True)
    fsc = pd.read_csv(fs_coord_tsv, sep="\t", names=["q", "t", "qs", "qe", "ts", "te", "alnlen", "bits"], dtype=str, low_memory=False)
    for c in ("qs", "qe", "ts", "te", "alnlen", "bits"):
        fsc[c] = pd.to_numeric(fsc[c], errors="coerce")
    fsc = fsc[(fsc["alnlen"] >= 5) & (fsc["bits"] > -1e8) & (~fsc["qs"].isna()) & (~fsc["qe"].isna())].copy()
    fsc["q"] = fsc["q"].str.replace(r"\.pdb$", "", regex=True)
    fsc["t"] = fsc["t"].str.replace(r"\.pdb$", "", regex=True)
    fsc = fsc[fsc["q"] != fsc["t"]]
    coord_map = {}
    for row in fsc.itertuples(index=False):
        cp = canon_pair(row.q, row.t)
        prev = coord_map.get(cp)
        if prev is None or float(row.bits) > prev[0]:
            # Map back to query/target canonical ordering
            if row.q < row.t:
                coord_map[cp] = (float(row.bits), int(row.qs), int(row.qe), int(row.ts), int(row.te))
            else:
                coord_map[cp] = (float(row.bits), int(row.ts), int(row.te), int(row.qs), int(row.qe))

    pairs_df = pd.read_csv(PAIRS_CSV)
    # Attach exact tm_aln_frac_mean for every pair
    tm_ov_mean = []
    for a, b in zip(pairs_df["id1"], pairs_df["id2"]):
        cp = canon_pair(a, b)
        cv = coord_map.get(cp)
        if cv is None or cp[0] not in meta or cp[1] not in meta:
            tm_ov_mean.append(float("nan"))
            continue
        _, qs, qe, ts, te = cv
        m1, m2 = meta[cp[0]], meta[cp[1]]
        u_qs, u_qe = int(m1["trim_start_res"]) + qs - 1, int(m1["trim_start_res"]) + qe - 1
        u_ts, u_te = int(m2["trim_start_res"]) + ts - 1, int(m2["trim_start_res"]) + te - 1
        f1 = overlap_frac(u_qs, u_qe, parse_spans_str(m1["tm_spans"]))
        f2 = overlap_frac(u_ts, u_te, parse_spans_str(m2["tm_spans"]))
        tm_ov_mean.append(0.5 * (f1 + f2))
    pairs_df["tm_aln_frac_mean"] = tm_ov_mean

    rem_rows = []
    for pcls, g in pairs_df[pairs_df["pair_class"].str.startswith("POS_REMOTE_")].groupby("pair_class"):
        tc, sf = pcls.replace("POS_REMOTE_", "").split("__", 1)
        nds = sorted(set(g["id1"]).union(set(g["id2"])))
        pfs = sorted({str(meta[n]["primary_pfam"]) for n in nds})
        ov = g["tm_aln_frac_mean"].dropna()
        rem_rows.append({
            "topo_class": tc, "remote_superfam": sf, "n_pfams": len(pfs), "pfams": ";".join(pfs),
            "n_prots": len(nds), "n_pairs": len(g),
            "med_len_trim": float(np.median([meta[n]["n_res_trim"] for n in nds])),
            "med_tm_aa_frac": float(np.median([meta[n]["tm_aa_frac"] for n in nds])),
            "med_tm_aln_frac": float(ov.median()) if len(ov) else float("nan"),
            "frac_pairs_tm_dom_ge70": float((ov >= 0.70).mean()) if len(ov) else float("nan"),
        })
    rem_df = pd.DataFrame(rem_rows).sort_values(["topo_class", "med_tm_aln_frac"], ascending=[True, False])
    rem_df.to_csv(OUT_DIR / "V2_03e_R2_remote_superfam_audit.csv", index=False)
    print(rem_df.to_string(index=False, float_format=lambda x: f"{x:.3f}"))

    # [4/7] R5 (N9): FS2_3DiAA_bits Full vs Trim sensitivity across ALL tiers & strata
    print("\n================ [4/7] R5 (N9): FS2_3DiAA_bits FULL vs TRIM SENSITIVITY ================")
    fs_full_tsv = OUT_DIR / "raw_fs2_full.tsv"
    if not (fs_full_tsv.exists() and fs_full_tsv.stat().st_size > 10000):
        tmp_f = OUT_DIR / "tmp_fsf"
        shutil.rmtree(tmp_f, ignore_errors=True)
        subprocess.run([
            FOLDSEEK_BIN, "easy-search", str(PDB_FULL_SYM), str(PDB_FULL_SYM), str(fs_full_tsv), str(tmp_f),
            "--alignment-type", "2", "--exhaustive-search", "1", "-e", "1000", "--threads", "32",
            "--format-output", "query,target,alntmscore,alnlen,bits", "-v", "0"
        ], check=True)
        shutil.rmtree(tmp_f, ignore_errors=True)
    fsf = pd.read_csv(fs_full_tsv, sep="\t", names=["q", "t", "alntm", "alnlen", "bits"], dtype=str, low_memory=False)
    for c in ("alntm", "alnlen", "bits"):
        fsf[c] = pd.to_numeric(fsf[c], errors="coerce")
    fsf = fsf[(fsf["alnlen"] >= 5) & (fsf["bits"] > -1e8) & (~fsf["alntm"].isna())].copy()
    fsf["q"] = fsf["q"].str.replace(r"\.pdb$", "", regex=True)
    fsf["t"] = fsf["t"].str.replace(r"\.pdb$", "", regex=True)
    fsf = fsf[fsf["q"] != fsf["t"]]
    full_map = {}
    for row in fsf.itertuples(index=False):
        cp = canon_pair(row.q, row.t)
        prev = full_map.get(cp)
        if prev is None or float(row.bits) > prev:
            full_map[cp] = float(row.bits)
    pairs_df["FS2_full_bits"] = [full_map.get(canon_pair(a, b), MISSING_BITS) for a, b in zip(pairs_df["id1"], pairs_df["id2"])]

    r5_rows = []
    for label, mask in [
        ("NEG_0TM", pairs_df["pair_class"] == "NEG_0TM"),
        ("NEG_1TM", pairs_df["pair_class"] == "NEG_1TM"),
        ("NEG_2TM", pairs_df["pair_class"] == "NEG_2TM"),
        ("NEG_4TM", pairs_df["pair_class"] == "NEG_4TM"),
        ("WITHIN_1TM_Helical", pairs_df["pair_class"].str.startswith("POS_WITHIN_1TM_Helical__")),
        ("WITHIN_1TM_ExtDomain", pairs_df["pair_class"].str.startswith("POS_WITHIN_1TM_ExtDomain__")),
        ("WITHIN_2TM", pairs_df["pair_class"].str.startswith("POS_WITHIN_2TM__")),
        ("WITHIN_Polytopic4TM", pairs_df["pair_class"].str.startswith("POS_WITHIN_Polytopic4TM__")),
        ("REMOTE_1TM", pairs_df["pair_class"].str.startswith("POS_REMOTE_1TM__")),
        ("REMOTE_2TM", pairs_df["pair_class"].str.startswith("POS_REMOTE_2TM__")),
        ("REMOTE_Polytopic4TM", pairs_df["pair_class"].str.startswith("POS_REMOTE_Polytopic4TM__")),
    ]:
        s = pairs_df[mask]
        both = s[(s["FS2_3DiAA_bits"] > MISSING_BITS / 2) & (s["FS2_full_bits"] > MISSING_BITS / 2)]
        if len(both) > 0:
            diff = both["FS2_3DiAA_bits"] - both["FS2_full_bits"]
            r5_rows.append({
                "subset": label, "n_total": len(s), "n_both_hit": len(both),
                "med_full_bits": both["FS2_full_bits"].median(), "med_trim_bits": both["FS2_3DiAA_bits"].median(),
                "med_signed_diff": diff.median(), "med_abs_diff": diff.abs().median(), "p95_abs_diff": diff.abs().quantile(0.95),
            })
    r5_df = pd.DataFrame(r5_rows)
    r5_df.to_csv(OUT_DIR / "V2_03e_R5_fs2_full_vs_trim.csv", index=False)
    print(r5_df.to_string(index=False, float_format=lambda x: f"{x:.2f}"))

    # [5/7] R1: Post-trim (+-10% caliper) length-matched main benchmark + per-bin conditional TPR + R7 HO_TPR1
    print("\n================ [5/7] R1 & R7: POST-TRIM +-10% CALIPER BENCHMARK ================")
    STRATA = [
        ("WITHIN_1TM_Helical",    "NEG_1TM", "POS_WITHIN_1TM_Helical__"),
        ("WITHIN_1TM_ExtDomain",  "NEG_1TM", "POS_WITHIN_1TM_ExtDomain__"),
        ("WITHIN_2TM",            "NEG_2TM", "POS_WITHIN_2TM__"),
        ("WITHIN_Polytopic4TM",   "NEG_4TM", "POS_WITHIN_Polytopic4TM__"),
        ("REMOTE_1TM",            "NEG_1TM", "POS_REMOTE_1TM__"),
        ("REMOTE_2TM",            "NEG_2TM", "POS_REMOTE_2TM__"),
        ("REMOTE_Polytopic4TM",   "NEG_4TM", "POS_REMOTE_Polytopic4TM__"),
    ]
    ENGINES = [
        ("USalign_TM_min", "TM_min"), ("FS0_3Di_bits", "FS0_3Di_bits"),
        ("FS2_3DiAA_bits", "FS2_3DiAA_bits"), ("FS2_alntm", "FS2_alntm"),
        ("FS1_TMalign_alntm", "FS1_TMalign_alntm"), ("MM_prof_bits", "MM_prof_bits"),
        ("Length_ratio", "Length_ratio"),
    ]

    cal_chk_rows, cal_bench_rows, bin_tpr_rows, miss_rows = [], [], [], []
    # Also prepare R3/R4 sensitivity masks
    maj_ver = mdf["afdb_model_version"].value_counts().index[0]

    for idx_s, (st_name, neg_cls, pos_pref) in enumerate(STRATA):
        pos_raw = pairs_df[pairs_df["pair_class"].str.startswith(pos_pref)].copy().reset_index(drop=True)
        neg_raw = pairs_df[pairs_df["pair_class"] == neg_cls].copy().reset_index(drop=True)
        pos_m, neg_m, mstats = caliper_match_post_trim(pos_raw, neg_raw, step_rng(100 + idx_s), k_per_pos=CALIPER_K)
        if len(pos_m) < 10 or len(neg_m) < 50:
            continue
        df_m = pd.concat([pos_m.assign(label=1), neg_m.assign(label=0)], ignore_index=True)
        lr_auc = roc_auc_tie_avg(df_m["label"], df_m["Length_ratio"])
        lreg_auc = roc_auc_tie_avg(df_m["label"], fit_cv_length_logreg(df_m, 200 + idx_s))
        cal_chk_rows.append({"stratum": st_name, **mstats, "LenRatio_AUROC_cal": lr_auc, "LenLogReg_AUROC_cal": lreg_auc})

        # R6 (N5): Missing/degenerate rate audit per engine
        for elbl, col in ENGINES:
            if "bits" in col:
                pm = float((pos_m[col] <= MISSING_BITS / 2).mean())
                nm = float((neg_m[col] <= MISSING_BITS / 2).mean())
                miss_rows.append({"stratum": st_name, "engine": elbl, "pos_missing_frac": pm, "neg_missing_frac": nm})

        # Main caliper evaluation (with HO_TPR1_mean side-by-side!)
        y_m = df_m["label"].to_numpy(np.int32)
        for ei, (elbl, col) in enumerate(ENGINES):
            res = eval_with_dual_ci_and_ho(
                pos_m, neg_m, col, 0.01,
                step_rng(1000 + idx_s * 20 + ei), step_rng(2000 + idx_s * 20 + ei), step_rng(3000 + idx_s * 20 + ei)
            )
            cal_bench_rows.append({
                "stratum": st_name, "n_pos": len(pos_m), "n_fams": int(pos_m["pos_group"].nunique()),
                "n_neg_cal": len(neg_m), "engine": elbl,
                "AUROC_cal": roc_auc_tie_avg(y_m, df_m[col].to_numpy(np.float64)),
                "TPR_FPR1": res["pair_tpr"], "NodeCI_lo": res["node_ci_lo"], "NodeCI_hi": res["node_ci_hi"],
                "HO_TPR1_mean": res["ho_tpr_mean"], "HO_FPR1_mean": res["ho_fpr_mean"],
                "FamMacro_fixedthr": res["fam_macro_fixedthr"], "FamCI_lo_fixed": res["fam_ci_lo_fixedthr"], "FamCI_hi_fixed": res["fam_ci_hi_fixedthr"],
            })

        # Per-post-trim-length-bin conditional TPR (top 3 engines)
        pos_m["_gm_bin"] = np.sqrt(pos_m["L1"] * pos_m["L2"]).map(assign_len_bin)
        neg_m["_gm_bin"] = np.sqrt(neg_m["L1"] * neg_m["L2"]).map(assign_len_bin)
        for bnm in ("Bin1_45_95", "Bin2_96_155", "Bin3_156_250"):
            pb, nb = pos_m[pos_m["_gm_bin"] == bnm], neg_m[neg_m["_gm_bin"] == bnm]
            if len(pb) < 10 or len(nb) < 50:
                continue
            for elbl, col in [("USalign_TM_min", "TM_min"), ("FS0_3Di_bits", "FS0_3Di_bits"), ("FS2_3DiAA_bits", "FS2_3DiAA_bits"), ("MM_prof_bits", "MM_prof_bits")]:
                yb = np.concatenate([np.ones(len(pb), np.int32), np.zeros(len(nb), np.int32)])
                sb = np.concatenate([pb[col].to_numpy(np.float64), nb[col].to_numpy(np.float64)])
                t1, f1 = tpr_at_exact_fpr(yb, sb, 0.01, step_rng(4000 + idx_s * 10))
                bin_tpr_rows.append({"stratum": st_name, "gm_len_bin": bnm, "n_pos": len(pb), "n_neg": len(nb),
                                     "engine": elbl, "TPR_FPR1_cond": t1, "actual_FPR1": f1})

    cal_chk_df = pd.DataFrame(cal_chk_rows)
    cal_chk_df.to_csv(OUT_DIR / "V2_03e_R1_caliper_length_check.csv", index=False)
    print("--- Caliper +-10% Length-Matching Check (post-trim L1, L2) ---")
    print(cal_chk_df.to_string(index=False, float_format=lambda x: f"{x:.3f}"))

    cal_bench_df = pd.DataFrame(cal_bench_rows)
    cal_bench_df.to_csv(OUT_DIR / "V2_03e_R1_caliper_main_benchmark.csv", index=False)
    print("\n--- Post-Trim Caliper Main Benchmark (with HO_TPR1_mean & HO_FPR1_mean) ---")
    print(cal_bench_df.to_string(index=False, float_format=lambda x: f"{x:.3f}"))

    pd.DataFrame(bin_tpr_rows).to_csv(OUT_DIR / "V2_03e_R1_conditional_tpr_by_lenbin.csv", index=False)
    miss_df = pd.DataFrame(miss_rows)
    miss_df.to_csv(OUT_DIR / "V2_03e_R6_missing_rates.csv", index=False)
    print("\n================ [6/7] R6 (N5): PER-ENGINE MISSING/DEGENERATE RATES ================")
    print(miss_df[miss_df["engine"].isin(["FS0_3Di_bits", "FS2_3DiAA_bits", "MM_prof_bits"])].to_string(index=False, float_format=lambda x: f"{x:.4f}"))

    # [7/7] R3 & R4 Sensitivity Suite (No_Q9BSN7_PfamOnly, Helical_Only, Same_AFDB_Ver) + R2 non-soluble remote
    print("\n================ [7/7] R2/R3/R4 SENSITIVITY SUITE (FS2_3DiAA_bits & USalign_TM_min @ FPR=1%) ================")
    sens_rows = []
    def add_sens(label, st_name, neg_cls, pos_pref, node_ok_fn, pair_ok_fn=None):
        p_sub = pairs_df[pairs_df["pair_class"].str.startswith(pos_pref)].copy()
        n_sub = pairs_df[pairs_df["pair_class"] == neg_cls].copy()
        p_sub = p_sub[p_sub["id1"].map(node_ok_fn) & p_sub["id2"].map(node_ok_fn)]
        n_sub = n_sub[n_sub["id1"].map(node_ok_fn) & n_sub["id2"].map(node_ok_fn)]
        if pair_ok_fn is not None:
            p_sub = p_sub[pair_ok_fn(p_sub)]
        if len(p_sub) < 15 or len(n_sub) < 100:
            return
        pm, nm, _ = caliper_match_post_trim(p_sub.reset_index(drop=True), n_sub.reset_index(drop=True), step_rng(5500), k_per_pos=CALIPER_K)
        if len(pm) < 15 or len(nm) < 50:
            return
        ym = np.concatenate([np.ones(len(pm), np.int32), np.zeros(len(nm), np.int32)])
        for elbl, col in [("FS2_3DiAA_bits", "FS2_3DiAA_bits"), ("USalign_TM_min", "TM_min")]:
            sm = np.concatenate([pm[col].to_numpy(np.float64), nm[col].to_numpy(np.float64)])
            t1, _ = tpr_at_exact_fpr(ym, sm, 0.01, step_rng(6000))
            sens_rows.append({"sensitivity": label, "stratum": st_name, "n_pos": len(pm), "n_neg": len(nm),
                              "engine": elbl, "AUROC": roc_auc_tie_avg(ym, sm), "TPR_FPR1": t1})

    ok_all = lambda x: True
    ok_pfam_no_q9 = lambda x: ("Q9BSN7" not in x) and bool(str(meta.get(x, {}).get("primary_pfam", "")).replace("nan", ""))
    ok_hel = lambda x: int(meta.get(x, {}).get("helical_only", 1)) == 1
    ok_maj_ver = lambda x: str(meta.get(x, {}).get("afdb_model_version", "")) == str(maj_ver)

    for st_name, neg_cls, pos_pref in [
        ("WITHIN_1TM_Helical", "NEG_1TM", "POS_WITHIN_1TM_Helical__"),
        ("WITHIN_Polytopic4TM", "NEG_4TM", "POS_WITHIN_Polytopic4TM__"),
        ("REMOTE_1TM", "NEG_1TM", "POS_REMOTE_1TM__"),
        ("REMOTE_Polytopic4TM", "NEG_4TM", "POS_REMOTE_Polytopic4TM__"),
    ]:
        add_sens("Primary_All", st_name, neg_cls, pos_pref, ok_all)
        add_sens("R3_NoQ9BSN7_PfamOnly", st_name, neg_cls, pos_pref, ok_pfam_no_q9)
        add_sens("R4_HelicalOnly", st_name, neg_cls, pos_pref, ok_hel)
        add_sens(f"R4_AFDB_{maj_ver}_Only", st_name, neg_cls, pos_pref, ok_maj_ver)
        if st_name.startswith("REMOTE_"):
            add_sens("R2_TM_Aln_ge20pct", st_name, neg_cls, pos_pref, ok_all, lambda d: d["tm_aln_frac_mean"].fillna(0.0) >= 0.20)

    sens_df = pd.DataFrame(sens_rows)
    sens_df.to_csv(OUT_DIR / "V2_03e_R2_R3_R4_sensitivity.csv", index=False)
    print(sens_df.to_string(index=False, float_format=lambda x: f"{x:.3f}"))

    # Full SHA-256 manifest
    sha_p = OUT_DIR / "V2_03e_SHA256.tsv"
    to_hash = [Path(__file__).resolve(), MAN_CSV, PAIRS_CSV] + sorted(OUT_DIR.glob("*.csv")) + [fs_coord_tsv, fs_full_tsv]
    with sha_p.open("w", encoding="utf-8") as fh:
        for p in to_hash:
            if p.exists():
                rel = p.relative_to(NEW_ROOT) if NEW_ROOT in p.parents else p
                fh.write(f"{sha256_file(p)}\t{rel}\n")
    print(f"\n[DONE] All R1-R7 audit & caliper results + SHA-256 saved to: {OUT_DIR}")


if __name__ == "__main__":
    main()
