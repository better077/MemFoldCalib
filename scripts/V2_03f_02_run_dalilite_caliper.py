#!/usr/bin/env python3
"""
V2_03f_02_run_dalilite_caliper.py
R8 Part B: Official DaliLite.v5 32-Core Parallel Benchmark on Exact V2.03e / V2.03f_01 Caliper Sets
           (using short /tmp/dl5/ paths strictly under Fortran 77's 80-char limit)

Reads:
  /data/em_bioinfo/duplornaviricota_cross_order/v2_03_definitive_benchmark/eval_ablation/V2_03d_02_all_pairs_ablation.csv
  /data/em_bioinfo/duplornaviricota_cross_order/v2_03_definitive_benchmark/eval_r1_r7/V2_03e_manifest_r4_audited.csv
  /data/em_bioinfo/duplornaviricota_cross_order/v2_03_definitive_benchmark/eval_r8_deep_prof/raw_mm_deepprof570k.tsv
Writes:
  /data/em_bioinfo/duplornaviricota_cross_order/v2_03_definitive_benchmark/eval_r8_dali/
"""

import hashlib
import math
import os
import re
import shutil
import subprocess
import sys
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import rankdata

# ----------------------------- PATHS & CONSTANTS -----------------------------
NEW_ROOT = Path("/data/em_bioinfo/duplornaviricota_cross_order")
BASE_DIR = NEW_ROOT / "v2_03_definitive_benchmark"
PAIRS_CSV = BASE_DIR / "eval_ablation/V2_03d_02_all_pairs_ablation.csv"
MAN_R4 = BASE_DIR / "eval_r1_r7/V2_03e_manifest_r4_audited.csv"
DP_TSV = BASE_DIR / "eval_r8_deep_prof/raw_mm_deepprof570k.tsv"
OUT_DIR = BASE_DIR / "eval_r8_dali"

DALI_ENV_BIN = "/data/em_bioinfo/tools/dali_env/bin"
DALI_BIN = "/data/em_bioinfo/tools/dalilite/DaliLite.v5/bin"
os.environ["PATH"] = f"{DALI_ENV_BIN}:{DALI_BIN}:{os.environ.get('PATH', '')}"

# Ultra-short scratch paths for Fortran 77 <=80 char filename limit
SCR = Path("/tmp/dl5")
SCR_P = SCR / "p"
SCR_D = SCR / "d"
SCR_WI = SCR / "wi"
SCR_WQ = SCR / "wq"

SEED_BASE = 8300
CALIPER_K = 4
MISSING_BITS = -1.0e6
N_TIE_REPS = 50
N_NODE_SPLITS = 200
N_BOOT_NODE = 1000
N_WORKERS = 32

DALI_LINE_RE = re.compile(r"^\s*\d+:\s+([a-z0-9]{4})-([A-Za-z0-9])\s+([\d.]+)\s+([\d.]+)\s+(\d+)\s+(\d+)\s+(\d+)")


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


def make_short_id(idx: int) -> str:
    """Deterministic 4-char lowercase alphanumeric ID (< 80 char path safe)."""
    chars = "abcdefghijklmnopqrstuvwxyz0123456789"
    # Base 36 in 3 chars preceded by 'a'..'z' (supports 26 * 36^3 > 1.2M unique IDs)
    p0 = chars[(idx // (36 ** 3)) % 26]
    rem = idx % (36 ** 3)
    p1 = chars[(rem // (36 ** 2)) % 36]
    rem %= (36 ** 2)
    p2 = chars[(rem // 36) % 36]
    p3 = chars[rem % 36]
    return f"{p0}{p1}{p2}{p3}"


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


def eval_dual_ci_and_ho(pos_df: pd.DataFrame, neg_df: pd.DataFrame, col: str, target_fpr: float, rng_node, rng_ho) -> dict:
    neg_s = neg_df[col].to_numpy(dtype=np.float64)
    pos_s = pos_df[col].to_numpy(dtype=np.float64)
    k_neg = max(1, int(math.floor(target_fpr * len(neg_s))))
    thr = float(np.sort(neg_s)[-k_neg])
    n_gt = int(np.sum(neg_s > thr))
    n_eq = int(np.sum(neg_s == thr))
    tie_p = ((max(0, k_neg - n_gt)) / n_eq) if n_eq > 0 else 0.0
    pos_hits = np.where(pos_s > thr, 1.0, np.where(pos_s == thr, tie_p, 0.0))
    pair_tpr = float(np.mean(pos_hits))
    fam_tpr = float(pos_df.assign(_h=pos_hits).groupby("pos_group")["_h"].mean().mean())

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
        "fam_macro_fixed": fam_tpr,
        "ho_fpr_mean": float(np.mean(ho_fprs)) if ho_fprs else float("nan"),
        "ho_tpr_mean": float(np.mean(ho_tprs)) if ho_tprs else float("nan"),
    }


# ----------------------------- DALILITE WORKERS -----------------------------
def import_one(args: tuple) -> tuple[str, str, str]:
    rid, id4, pdb_src = args
    lp = SCR_P / f"{id4}.pdb"
    if not lp.exists():
        lp.symlink_to(pdb_src)
    wd = SCR_WI / id4
    shutil.rmtree(wd, ignore_errors=True)
    wd.mkdir(parents=True, exist_ok=True)
    env = os.environ.copy()
    env["PATH"] = f"{DALI_ENV_BIN}:{DALI_BIN}:{env.get('PATH', '')}"
    try:
        subprocess.run(
            ["import.pl", "--pdbfile", str(lp), "--pdbid", id4, "--dat", str(SCR_D), "--clean"],
            cwd=str(wd), env=env, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, text=True, timeout=60
        )
    except Exception as exc:
        shutil.rmtree(wd, ignore_errors=True)
        return rid, "", f"timeout_or_err:{exc}"
    shutil.rmtree(wd, ignore_errors=True)
    dats = sorted(SCR_D.glob(f"{id4}*.dat"))
    if dats:
        return rid, dats[0].stem, "ok"
    return rid, "", "no_dat_generated"


def run_dali_query(args: tuple) -> tuple[str, list[tuple]]:
    q_cd, t_cds = args
    wd = SCR_WQ / q_cd
    shutil.rmtree(wd, ignore_errors=True)
    wd.mkdir(parents=True, exist_ok=True)
    db_list = wd / "db.list"
    db_list.write_text("\n".join(t_cds) + "\n", encoding="utf-8")
    env = os.environ.copy()
    env["PATH"] = f"{DALI_ENV_BIN}:{DALI_BIN}:{env.get('PATH', '')}"
    try:
        subprocess.run(
            ["dali.pl", "--cd1", q_cd, "--db", str(db_list), "--dat1", str(SCR_D), "--dat2", str(SCR_D), "--clean"],
            cwd=str(wd), env=env, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=300
        )
    except Exception:
        shutil.rmtree(wd, ignore_errors=True)
        return q_cd, []
    txt_p = wd / f"{q_cd}.txt"
    hits = []
    if txt_p.exists():
        for line in txt_p.read_text(encoding="utf-8", errors="ignore").splitlines():
            if line.startswith("# Structural equivalences"):
                break
            m = DALI_LINE_RE.match(line)
            if m:
                t_cd = f"{m.group(1)}{m.group(2)}"
                if t_cd != q_cd:
                    hits.append((t_cd, float(m.group(3)), float(m.group(4)), int(m.group(5))))
    shutil.rmtree(wd, ignore_errors=True)
    return q_cd, hits


# ----------------------------- MAIN -----------------------------
def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    pairs_df = pd.read_csv(PAIRS_CSV)
    mdf = pd.read_csv(MAN_R4)
    pdb_map = dict(zip(mdf["record_id"], mdf["pdb_trim"]))

    # Attach cached 570k deep profile scores
    dp_raw = pd.read_csv(DP_TSV, sep="\t", names=["q", "t", "pident", "alnlen", "evalue", "bits"], dtype=str, low_memory=False)
    for c in ("bits",):
        dp_raw[c] = pd.to_numeric(dp_raw[c], errors="coerce")
    dp_raw = dp_raw[(~dp_raw["bits"].isna()) & (dp_raw["q"] != dp_raw["t"])]
    dp_map = {}
    for row in dp_raw.itertuples(index=False):
        cp = canon_pair(row.q, row.t)
        bv = float(row.bits)
        if cp not in dp_map or bv > dp_map[cp]:
            dp_map[cp] = bv
    pairs_df["MM_DeepProf570k_bits"] = [dp_map.get(canon_pair(a, b), MISSING_BITS) for a, b in zip(pairs_df["id1"], pairs_df["id2"])]

    STRATA = [
        ("WITHIN_1TM_Helical",    "NEG_1TM", "POS_WITHIN_1TM_Helical__"),
        ("WITHIN_1TM_ExtDomain",  "NEG_1TM", "POS_WITHIN_1TM_ExtDomain__"),
        ("WITHIN_2TM",            "NEG_2TM", "POS_WITHIN_2TM__"),
        ("WITHIN_Polytopic4TM",   "NEG_4TM", "POS_WITHIN_Polytopic4TM__"),
        ("REMOTE_1TM",            "NEG_1TM", "POS_REMOTE_1TM__"),
        ("REMOTE_2TM",            "NEG_2TM", "POS_REMOTE_2TM__"),
        ("REMOTE_Polytopic4TM",   "NEG_4TM", "POS_REMOTE_Polytopic4TM__"),
    ]

    # Exact reproduction of V2.03e caliper sets
    cal_sets = {}
    uniq_pairs = set()
    uniq_ids = set()
    for idx_s, (st_name, neg_cls, pos_pref) in enumerate(STRATA):
        pos_raw = pairs_df[pairs_df["pair_class"].str.startswith(pos_pref)].copy().reset_index(drop=True)
        neg_raw = pairs_df[pairs_df["pair_class"] == neg_cls].copy().reset_index(drop=True)
        pos_m, neg_m = caliper_match_post_trim(pos_raw, neg_raw, step_rng(100 + idx_s), k_per_pos=CALIPER_K)
        cal_sets[st_name] = (pos_m, neg_m)
        for df_x in (pos_m, neg_m):
            for a, b in zip(df_x["id1"], df_x["id2"]):
                uniq_pairs.add(canon_pair(a, b))
                uniq_ids.add(a)
                uniq_ids.add(b)
    print(f"[0/4] Exact V2.03e caliper union: {len(uniq_ids)} unique structures | {len(uniq_pairs)} unique unordered pairs")

    dali_pairs_csv = OUT_DIR / "V2_03f_02_dali_pairs.csv"
    if dali_pairs_csv.exists() and dali_pairs_csv.stat().st_size > 1000:
        print(f"[CACHE] Reusing {dali_pairs_csv.name}")
        dali_df = pd.read_csv(dali_pairs_csv)
    else:
        shutil.rmtree(SCR, ignore_errors=True)
        for d in (SCR_P, SCR_D, SCR_WI, SCR_WQ):
            d.mkdir(parents=True, exist_ok=True)

        sorted_ids = sorted(uniq_ids)
        rid_to_id4 = {rid: make_short_id(i) for i, rid in enumerate(sorted_ids)}

        print(f"[1/4] Importing {len(sorted_ids)} trimmed PDBs into DaliLite.v5 (32 workers, /tmp/dl5)...")
        imp_tasks = [(rid, rid_to_id4[rid], pdb_map[rid]) for rid in sorted_ids]
        rid_to_cd = {}
        imp_fail = Counter()
        with ProcessPoolExecutor(max_workers=N_WORKERS) as ex:
            for k, fut in enumerate(as_completed([ex.submit(import_one, t) for t in imp_tasks]), 1):
                rid, cd, st = fut.result()
                if cd:
                    rid_to_cd[rid] = cd
                else:
                    imp_fail[st] += 1
                if k % 250 == 0 or k == len(imp_tasks):
                    print(f"  Import progress: {k}/{len(imp_tasks)} | ok={len(rid_to_cd)} | fail={sum(imp_fail.values())}")
        print(f"  Import finished: ok={len(rid_to_cd)}/{len(sorted_ids)} | failures={dict(imp_fail)}")
        cd_to_rid = {cd: rid for rid, cd in rid_to_cd.items()}

        # Build symmetric adjacency list for BOTH directions (a->b and b->a)
        adj = defaultdict(set)
        for a, b in uniq_pairs:
            if a in rid_to_cd and b in rid_to_cd:
                ca, cb = rid_to_cd[a], rid_to_cd[b]
                adj[ca].add(cb)
                adj[cb].add(ca)
        q_tasks = [(q, sorted(ts)) for q, ts in sorted(adj.items())]
        print(f"[2/4] Running symmetric DaliLite.v5 across {len(q_tasks)} queries covering {len(uniq_pairs)} pairs (32 workers)...")

        pair_best = {}
        with ProcessPoolExecutor(max_workers=N_WORKERS) as ex:
            for k, fut in enumerate(as_completed([ex.submit(run_dali_query, t) for t in q_tasks]), 1):
                q_cd, hits = fut.result()
                qr = cd_to_rid[q_cd]
                for t_cd, zval, rmsd, lali in hits:
                    tr = cd_to_rid.get(t_cd)
                    if tr is None:
                        continue
                    cp = canon_pair(qr, tr)
                    if cp not in uniq_pairs:
                        continue
                    prev = pair_best.get(cp)
                    if prev is None or zval > prev[0]:
                        pair_best[cp] = (zval, rmsd, lali)
                if k % 150 == 0 or k == len(q_tasks):
                    print(f"  DALI progress: {k}/{len(q_tasks)} queries | defined_pairs={len(pair_best)}")

        rows = []
        for a, b in sorted(uniq_pairs):
            both_imp = int((a in rid_to_cd) and (b in rid_to_cd))
            if (a, b) in pair_best:
                zv, rv, lv = pair_best[(a, b)]
                rows.append({"id1": a, "id2": b, "both_imported": both_imp, "dali_Z": zv, "dali_rmsd": rv, "dali_lali": lv, "dali_defined": 1})
            else:
                rows.append({"id1": a, "id2": b, "both_imported": both_imp, "dali_Z": 0.0, "dali_rmsd": float("nan"), "dali_lali": 0, "dali_defined": 0})
        dali_df = pd.DataFrame(rows)
        dali_df.to_csv(dali_pairs_csv, index=False)
        shutil.rmtree(SCR, ignore_errors=True)
        print(f"  Saved {len(dali_df)} DALI pairs ({int(dali_df['dali_defined'].sum())} defined Z>=2.0) -> {dali_pairs_csv.name}")

    # Merge DALI onto caliper sets
    d_map = {canon_pair(r.id1, r.id2): (float(r.dali_Z), int(r.dali_defined), int(r.both_imported)) for r in dali_df.itertuples(index=False)}

    print("\n================ [1] DALI DEFINED RATE (Z>=2.0) BY LENGTH & STRATUM ================")
    all_cal_pairs = []
    for st_name, (pos_m, neg_m) in cal_sets.items():
        for lbl, dfx in (("POS", pos_m), ("NEG", neg_m)):
            vals = [d_map.get(canon_pair(a, b), (0.0, 0, 0)) for a, b in zip(dfx["id1"], dfx["id2"])]
            d_def = [v[1] for v in vals]
            d_imp = [v[2] for v in vals]
            lmin = np.minimum(dfx["L1"].to_numpy(), dfx["L2"].to_numpy())
            for i in range(len(dfx)):
                all_cal_pairs.append({"stratum": st_name, "role": lbl, "min_len": int(lmin[i]), "defined": d_def[i], "imported": d_imp[i]})
    acd = pd.DataFrame(all_cal_pairs)
    acd["len_grp"] = np.where(acd["min_len"] <= 60, "<=60aa", ">60aa")
    print(acd.groupby(["len_grp", "role"], as_index=False).agg(n=("defined", "count"), imp_frac=("imported", "mean"), def_frac=("defined", "mean")).to_string(index=False, float_format=lambda x: f"{x:.3f}"))

    ENGINES = [
        ("DALI_Z",            "dali_Z"),
        ("USalign_TM_min",    "TM_min"),
        ("FS0_3Di_bits",      "FS0_3Di_bits"),
        ("FS2_3DiAA_bits",    "FS2_3DiAA_bits"),
        ("MM_DeepProf570k",   "MM_DeepProf570k_bits"),
    ]
    main_rows, dark_rows = [], []
    for idx_s, (st_name, (pos_m, neg_m)) in enumerate(cal_sets.items()):
        for dfx in (pos_m, neg_m):
            vals = [d_map.get(canon_pair(a, b), (0.0, 0, 0)) for a, b in zip(dfx["id1"], dfx["id2"])]
            dfx["dali_Z"] = [v[0] for v in vals]
            dfx["dali_defined"] = [v[1] for v in vals]
        df_m = pd.concat([pos_m.assign(label=1), neg_m.assign(label=0)], ignore_index=True)
        y_m = df_m["label"].to_numpy(np.int32)
        p_def = float(pos_m["dali_defined"].mean())
        n_def = float(neg_m["dali_defined"].mean())

        for ei, (elbl, col) in enumerate(ENGINES):
            res = eval_dual_ci_and_ho(pos_m, neg_m, col, 0.01, step_rng(7100 + idx_s * 10 + ei), step_rng(7200 + idx_s * 10 + ei))
            main_rows.append({
                "stratum": st_name, "n_pos": len(pos_m), "n_neg_cal": len(neg_m), "engine": elbl,
                "AUROC_cal": roc_auc_tie_avg(y_m, df_m[col].to_numpy(np.float64)),
                "TPR_FPR1": res["pair_tpr"], "NodeCI_lo": res["node_ci_lo"], "NodeCI_hi": res["node_ci_hi"],
                "HO_TPR1_mean": res["ho_tpr_mean"], "HO_FPR1_mean": res["ho_fpr_mean"],
                "FamMacro_fixed": res["fam_macro_fixed"],
                "pos_def_frac": p_def if elbl == "DALI_Z" else float("nan"),
                "neg_def_frac": n_def if elbl == "DALI_Z" else float("nan"),
            })

        pos_dk = pos_m[pos_m["MM_DeepProf570k_bits"] < 30.0].copy().reset_index(drop=True)
        if len(pos_dk) >= 10:
            df_dk = pd.concat([pos_dk.assign(label=1), neg_m.assign(label=0)], ignore_index=True)
            yd = df_dk["label"].to_numpy(np.int32)
            for ei, (elbl, col) in enumerate(ENGINES[:4]):
                sd = df_dk[col].to_numpy(np.float64)
                t1, f1 = tpr_at_exact_fpr(yd, sd, 0.01, step_rng(7500 + idx_s * 10 + ei))
                dark_rows.append({
                    "stratum": st_name, "n_dark": len(pos_dk), "frac_dark": len(pos_dk) / len(pos_m),
                    "n_neg_cal": len(neg_m), "engine": elbl, "AUROC_dark": roc_auc_tie_avg(yd, sd),
                    "TPR_FPR1_dark": t1, "actual_FPR1": f1,
                })

    main_df = pd.DataFrame(main_rows)
    dark_df = pd.DataFrame(dark_rows)
    main_csv = OUT_DIR / "V2_03f_02_dali_vs_all_benchmark.csv"
    dark_csv = OUT_DIR / "V2_03f_02_dali_darkzone_recall.csv"
    main_df.to_csv(main_csv, index=False)
    dark_df.to_csv(dark_csv, index=False)

    print("\n================ [2] DALI_Z HEAD-TO-HEAD vs US-align / FOLDSEEK / 570k DEEP PROFILE ================")
    print(main_df.to_string(index=False, float_format=lambda x: f"{x:.3f}"))

    print("\n================ [3] TRUE DEEP-PROFILE DARK ZONE (MM_DeepProf570k < 30 bits) WITH DALI_Z ================")
    print(dark_df.to_string(index=False, float_format=lambda x: f"{x:.3f}"))

    sha_p = OUT_DIR / "V2_03f_02_SHA256.tsv"
    with sha_p.open("w", encoding="utf-8") as fh:
        for p in [Path(__file__).resolve(), dali_pairs_csv, main_csv, dark_csv]:
            if p.exists():
                rel = p.relative_to(NEW_ROOT) if NEW_ROOT in p.parents else p
                fh.write(f"{sha256_file(p)}\t{rel}\n")
    print(f"\n[DONE] DaliLite.v5 benchmark & SHA-256 saved to: {OUT_DIR}")


if __name__ == "__main__":
    main()
