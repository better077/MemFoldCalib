#!/usr/bin/env python3
"""
V2_03f_01_deep_profile_sprot570k.py
R8 Part A: Full 570k Reviewed Swiss-Prot 3-Iteration Deep Sequence Profile Baseline (MMseqs2)
           + True Deep-Profile Dark-Zone Recall Evaluation on Exact V2.03e Post-Trim Caliper Sets

Reads:
  /data/em_bioinfo/databases/sprot/uniprot_sprot.fasta.gz
  /data/em_bioinfo/duplornaviricota_cross_order/v2_03_definitive_benchmark/eval_ablation/all_trim.fasta
  /data/em_bioinfo/duplornaviricota_cross_order/v2_03_definitive_benchmark/eval_ablation/V2_03d_02_all_pairs_ablation.csv
  /data/em_bioinfo/duplornaviricota_cross_order/v2_03_definitive_benchmark/eval_r1_r7/V2_03e_manifest_r4_audited.csv
Writes:
  /data/em_bioinfo/duplornaviricota_cross_order/v2_03_definitive_benchmark/eval_r8_deep_prof/
"""

import gzip
import hashlib
import math
import shutil
import subprocess
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import rankdata

# ----------------------------- PATHS & CONSTANTS -----------------------------
NEW_ROOT = Path("/data/em_bioinfo/duplornaviricota_cross_order")
SPROT_GZ = Path("/data/em_bioinfo/databases/sprot/uniprot_sprot.fasta.gz")
BASE_DIR = NEW_ROOT / "v2_03_definitive_benchmark"
BENCH_FA = BASE_DIR / "eval_ablation/all_trim.fasta"
PAIRS_CSV = BASE_DIR / "eval_ablation/V2_03d_02_all_pairs_ablation.csv"
MAN_R4 = BASE_DIR / "eval_r1_r7/V2_03e_manifest_r4_audited.csv"

OUT_DIR = BASE_DIR / "eval_r8_deep_prof"
MMSEQS_BIN = shutil.which("mmseqs") or "/data/em_bioinfo/struct_evo_env/localcolabfold/colabfold-conda/bin/mmseqs"

# Exact same caliper seed & K as V2_03e for 1-to-1 apples-to-apples comparison
SEED_BASE = 8300
CALIPER_K = 4
MISSING_BITS = -1.0e6
MISSING_NLOG10E = -6.0
N_TIE_REPS = 50
N_NODE_SPLITS = 200
N_BOOT_NODE = 1000
N_BOOT_FAM = 1000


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
    finite = scores[scores > MISSING_BITS / 2]
    scale = max(float(np.std(finite)) if len(finite) else 1.0, 1.0) * 1.0e-12
    tprs, fprs = [], []
    for _ in range(N_TIE_REPS):
        pj = pos_s + rng.uniform(-0.5, 0.5, size=len(pos_s)) * scale
        nj = neg_s + rng.uniform(-0.5, 0.5, size=len(neg_s)) * scale
        k_neg = max(1, int(math.floor(target_fpr * len(nj))))
        thr = np.sort(nj)[-k_neg]
        tprs.append(float(np.mean(pj >= thr)))
        fprs.append(float(np.mean(nj >= thr)))
    return float(np.mean(tprs)), float(np.mean(fprs))


def caliper_match_post_trim(pos_df: pd.DataFrame, neg_df: pd.DataFrame, rng: np.random.Generator, k_per_pos: int = CALIPER_K):
    p_smin = np.minimum(pos_df["L1"].to_numpy(np.float64), pos_df["L2"].to_numpy(np.float64))
    p_smax = np.maximum(pos_df["L1"].to_numpy(np.float64), pos_df["L2"].to_numpy(np.float64))
    n_smin = np.minimum(neg_df["L1"].to_numpy(np.float64), neg_df["L2"].to_numpy(np.float64))
    n_smax = np.maximum(neg_df["L1"].to_numpy(np.float64), neg_df["L2"].to_numpy(np.float64))

    matched_pos_idx = []
    chosen_neg_counts = Counter()
    for i in range(len(pos_df)):
        sm, sx = p_smin[i], p_smax[i]
        m10 = np.where((np.abs(n_smin - sm) / sm <= 0.10) & (np.abs(n_smax - sx) / sx <= 0.10))[0]
        if len(m10) > 0:
            cands = m10
        else:
            m15 = np.where((np.abs(n_smin - sm) / sm <= 0.15) & (np.abs(n_smax - sx) / sx <= 0.15))[0]
            if len(m15) > 0:
                cands = m15
            else:
                continue
        matched_pos_idx.append(i)
        order = sorted(rng.permutation(cands), key=lambda idx_n: chosen_neg_counts[int(idx_n)])
        for idx_n in order[:k_per_pos]:
            chosen_neg_counts[int(idx_n)] += 1

    pos_m = pos_df.iloc[matched_pos_idx].copy().reset_index(drop=True)
    neg_m = neg_df.iloc[sorted(chosen_neg_counts.keys())].copy().reset_index(drop=True)
    return pos_m, neg_m


def eval_dual_ci_and_ho(pos_df: pd.DataFrame, neg_df: pd.DataFrame, col: str, target_fpr: float, rng_node, rng_fam, rng_ho) -> dict:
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

    n_arr = np.array(n_nodes)
    half = len(n_arr) // 2
    nid1, nid2 = neg_df["id1"].to_numpy(), neg_df["id2"].to_numpy()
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
        "ho_fpr_mean": float(np.mean(ho_fprs)) if ho_fprs else float("nan"),
        "ho_tpr_mean": float(np.mean(ho_tprs)) if ho_tprs else float("nan"),
    }


def build_deep_sprot_profiles() -> tuple[Path, Path, int]:
    """Run 3-iteration MMseqs2 search against full ~570k Swiss-Prot to build deep profiles."""
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    raw_prof_tsv = OUT_DIR / "raw_mm_deepprof570k.tsv"
    raw_msa_tsv = OUT_DIR / "raw_sprot_msa_hits.tsv"

    if raw_prof_tsv.exists() and raw_prof_tsv.stat().st_size > 1000 and raw_msa_tsv.exists() and raw_msa_tsv.stat().st_size > 1000:
        print(f"[CACHE] Reusing cached deep profile outputs: {raw_prof_tsv.name}")
        return raw_prof_tsv, raw_msa_tsv, -1

    combined_fa = OUT_DIR / "sprot_plus_bench.fasta"
    n_sprot = 0
    print(f"[1/4] Decompressing {SPROT_GZ.name} (prefixing SPROT__ IDs) + appending benchmark FASTA...")
    with combined_fa.open("w", encoding="utf-8") as out_fh:
        with gzip.open(SPROT_GZ, "rt", encoding="utf-8", errors="ignore") as in_fh:
            for line in in_fh:
                if line.startswith(">"):
                    n_sprot += 1
                    tok = line[1:].strip().split()[0]
                    out_fh.write(f">SPROT__{tok}\n")
                else:
                    out_fh.write(line)
        out_fh.write(BENCH_FA.read_text(encoding="utf-8"))
    print(f"  Swiss-Prot sequences loaded: {n_sprot}")

    db_dir = OUT_DIR / "mm_dbs"
    shutil.rmtree(db_dir, ignore_errors=True)
    db_dir.mkdir(parents=True, exist_ok=True)
    bench_db = db_dir / "bench_db"
    sprot_db = db_dir / "sprot_db"
    res_it3 = db_dir / "res_iter3"
    prof_db = db_dir / "bench_prof_db"
    res_pvb = db_dir / "res_prof_vs_bench"
    tmp_it3 = db_dir / "tmp_it3"
    tmp_pvb = db_dir / "tmp_pvb"

    print("[2/4] Building MMseqs2 databases...")
    subprocess.run([MMSEQS_BIN, "createdb", str(BENCH_FA), str(bench_db), "-v", "0"], check=True)
    subprocess.run([MMSEQS_BIN, "createdb", str(combined_fa), str(sprot_db), "-v", "0"], check=True)

    print("[3/4] Running 3-iteration MMseqs2 profile build vs full 570k Swiss-Prot (32 threads)...")
    subprocess.run([
        MMSEQS_BIN, "search", str(bench_db), str(sprot_db), str(res_it3), str(tmp_it3),
        "--num-iterations", "3", "-s", "7.5", "--mask", "0", "-e", "1e-3",
        "--max-seqs", "1000", "--threads", "32", "-v", "0"
    ], check=True)
    shutil.rmtree(tmp_it3, ignore_errors=True)
    subprocess.run([
        MMSEQS_BIN, "convertalis", str(bench_db), str(sprot_db), str(res_it3), str(raw_msa_tsv),
        "--format-output", "query,target", "-v", "0"
    ], check=True)
    subprocess.run([
        MMSEQS_BIN, "result2profile", str(bench_db), str(sprot_db), str(res_it3), str(prof_db),
        "--threads", "32", "-v", "0"
    ], check=True)

    print("[4/4] Searching deep 570k profiles vs 1,175 benchmark sequences...")
    subprocess.run([
        MMSEQS_BIN, "search", str(prof_db), str(bench_db), str(res_pvb), str(tmp_pvb),
        "-s", "7.5", "--mask", "0", "-e", "1000", "--max-seqs", "1200",
        "--threads", "32", "-v", "0"
    ], check=True)
    shutil.rmtree(tmp_pvb, ignore_errors=True)
    subprocess.run([
        MMSEQS_BIN, "convertalis", str(prof_db), str(bench_db), str(res_pvb), str(raw_prof_tsv),
        "--format-output", "query,target,pident,alnlen,evalue,bits", "-v", "0"
    ], check=True)

    # Clean large intermediate DBs & combined FASTA to keep /data tidy
    shutil.rmtree(db_dir, ignore_errors=True)
    combined_fa.unlink(missing_ok=True)
    return raw_prof_tsv, raw_msa_tsv, n_sprot


def main():
    for p in (SPROT_GZ, BENCH_FA, PAIRS_CSV, MAN_R4):
        if not p.exists():
            raise FileNotFoundError(f"Missing required input: {p}")

    mm_ver = subprocess.check_output([MMSEQS_BIN, "version"], text=True).strip()
    print(f"Python={sys.version.split()[0]} | MMseqs2={mm_ver}")

    raw_prof_tsv, raw_msa_tsv, n_sprot = build_deep_sprot_profiles()

    # Profile depth summary per tier
    msa_df = pd.read_csv(raw_msa_tsv, sep="\t", names=["q", "t"], dtype=str, low_memory=False)
    depth_map = msa_df.groupby("q")["t"].nunique().to_dict()
    mdf = pd.read_csv(MAN_R4)
    mdf["sprot_msa_depth"] = mdf["record_id"].map(lambda x: depth_map.get(x, 0))
    print("\n================ [1] 570k SWISS-PROT PROFILE DEPTH BY TIER ================")
    print(mdf.groupby("tier", as_index=False)["sprot_msa_depth"].agg(
        n="count", med_depth="median", p25=lambda s: s.quantile(0.25), p75=lambda s: s.quantile(0.75), max_depth="max"
    ).to_string(index=False))

    # Load symmetric max deep-profile scores
    dp_raw = pd.read_csv(raw_prof_tsv, sep="\t", names=["q", "t", "pident", "alnlen", "evalue", "bits"], dtype=str, low_memory=False)
    for c in ("pident", "alnlen", "evalue", "bits"):
        dp_raw[c] = pd.to_numeric(dp_raw[c], errors="coerce")
    dp_raw = dp_raw[(~dp_raw["bits"].isna()) & (dp_raw["q"] != dp_raw["t"])].copy()
    dp_map = {}
    for row in dp_raw.itertuples(index=False):
        cp = canon_pair(row.q, row.t)
        bv = float(row.bits)
        prev = dp_map.get(cp)
        if prev is None or bv > prev[0]:
            dp_map[cp] = (bv, -math.log10(max(float(row.evalue), 1.0e-300)))
    print(f"\nDeep-profile TSV rows={len(dp_raw)} | symmetric pairs hit={len(dp_map)}")

    pairs_df = pd.read_csv(PAIRS_CSV)
    dp_vals = [dp_map.get(canon_pair(a, b), (MISSING_BITS, MISSING_NLOG10E)) for a, b in zip(pairs_df["id1"], pairs_df["id2"])]
    pairs_df["MM_DeepProf570k_bits"], pairs_df["MM_DeepProf570k_nlog10E"] = zip(*dp_vals)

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
        ("USalign_TM_min",     "TM_min"),
        ("FS0_3Di_bits",       "FS0_3Di_bits"),
        ("FS2_3DiAA_bits",     "FS2_3DiAA_bits"),
        ("MM_nomask_bits",     "MM_nomask_bits"),
        ("MM_prof_mini1175",   "MM_prof_bits"),
        ("MM_DeepProf570k",    "MM_DeepProf570k_bits"),
    ]

    main_rows, dark_rows = [], []
    for idx_s, (st_name, neg_cls, pos_pref) in enumerate(STRATA):
        pos_raw = pairs_df[pairs_df["pair_class"].str.startswith(pos_pref)].copy().reset_index(drop=True)
        neg_raw = pairs_df[pairs_df["pair_class"] == neg_cls].copy().reset_index(drop=True)
        pos_m, neg_m = caliper_match_post_trim(pos_raw, neg_raw, step_rng(100 + idx_s), k_per_pos=CALIPER_K)
        if len(pos_m) < 10 or len(neg_m) < 50:
            continue
        df_m = pd.concat([pos_m.assign(label=1), neg_m.assign(label=0)], ignore_index=True)
        y_m = df_m["label"].to_numpy(np.int32)

        for ei, (elbl, col) in enumerate(ENGINES):
            res = eval_dual_ci_and_ho(
                pos_m, neg_m, col, 0.01,
                step_rng(9100 + idx_s * 20 + ei), step_rng(9200 + idx_s * 20 + ei), step_rng(9300 + idx_s * 20 + ei)
            )
            pm = float((pos_m[col] <= MISSING_BITS / 2).mean()) if "bits" in col else 0.0
            nm = float((neg_m[col] <= MISSING_BITS / 2).mean()) if "bits" in col else 0.0
            main_rows.append({
                "stratum": st_name, "n_pos": len(pos_m), "n_neg_cal": len(neg_m), "engine": elbl,
                "AUROC_cal": roc_auc_tie_avg(y_m, df_m[col].to_numpy(np.float64)),
                "TPR_FPR1": res["pair_tpr"], "NodeCI_lo": res["node_ci_lo"], "NodeCI_hi": res["node_ci_hi"],
                "HO_TPR1_mean": res["ho_tpr_mean"], "HO_FPR1_mean": res["ho_fpr_mean"],
                "FamMacro_fixed": res["fam_macro_fixedthr"], "pos_miss": pm, "neg_miss": nm,
            })

        # TRUE Deep-Profile Dark Zone: MM_DeepProf570k_bits < 30
        dk_mask = pos_m["MM_DeepProf570k_bits"].to_numpy(np.float64) < 30.0
        pos_dk = pos_m[dk_mask].copy().reset_index(drop=True)
        if len(pos_dk) >= 10:
            df_dk = pd.concat([pos_dk.assign(label=1), neg_m.assign(label=0)], ignore_index=True)
            yd = df_dk["label"].to_numpy(np.int32)
            for ei, (elbl, col) in enumerate([("USalign_TM_min", "TM_min"), ("FS0_3Di_bits", "FS0_3Di_bits"),
                                              ("FS2_3DiAA_bits", "FS2_3DiAA_bits"), ("FS2_prob", "FS2_prob")]):
                sd = df_dk[col].to_numpy(np.float64)
                t1, f1 = tpr_at_exact_fpr(yd, sd, 0.01, step_rng(9500 + idx_s * 10 + ei))
                dark_rows.append({
                    "stratum": st_name, "n_dark": len(pos_dk), "frac_dark": len(pos_dk) / len(pos_m),
                    "n_neg_cal": len(neg_m), "engine": elbl, "AUROC_dark": roc_auc_tie_avg(yd, sd),
                    "TPR_FPR1_dark": t1, "actual_FPR1": f1,
                })

    main_df = pd.DataFrame(main_rows)
    dark_df = pd.DataFrame(dark_rows)
    main_csv = OUT_DIR / "V2_03f_01_deepprof570k_benchmark.csv"
    dark_csv = OUT_DIR / "V2_03f_01_deepprof_darkzone_recall.csv"
    main_df.to_csv(main_csv, index=False)
    dark_df.to_csv(dark_csv, index=False)

    print("\n================ [2] 570k DEEP PROFILE vs STRUCTURE (EXACT V2.03e CALIPER SETS) ================")
    print(main_df.to_string(index=False, float_format=lambda x: f"{x:.3f}"))

    print("\n================ [3] TRUE DEEP-PROFILE DARK ZONE (MM_DeepProf570k < 30 bits) ================")
    print(dark_df.to_string(index=False, float_format=lambda x: f"{x:.3f}"))

    sha_p = OUT_DIR / "V2_03f_01_SHA256.tsv"
    with sha_p.open("w", encoding="utf-8") as fh:
        for p in [Path(__file__).resolve(), SPROT_GZ, BENCH_FA, PAIRS_CSV, raw_prof_tsv, raw_msa_tsv, main_csv, dark_csv]:
            if p.exists():
                rel = p.relative_to(NEW_ROOT) if NEW_ROOT in p.parents else p
                fh.write(f"{sha256_file(p)}\t{rel}\n")
    print(f"\n[DONE] Deep 570k profile baseline & SHA-256 saved to: {OUT_DIR}")


if __name__ == "__main__":
    main()
