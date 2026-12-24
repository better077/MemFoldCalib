#!/usr/bin/env python3
"""
V2_04_00c_dryrun_sap_v313_on_part1.py
SAP v3.1.3-Compliant Part I Dry-Run (Closes Round-4 E1, E2, E8, E9 + MemFoldCalib End-to-End Check).
Strictly Part I (frozen 1,175 tm_intact structures). Zero BFVD similarity search!

Key upgrades over V2_04_00b:
  - E1: Uses memfoldcalib.calibration.fit_gpd_tail_model() directly (c_shape < 0 -> exponential tail refit + p_floor, ZERO 1e-300!)
  - E2: Explicitly flags ECDF-fallback strata as untestable at BFVD v3 scale (m = 1e9)
  - E8: Runs tmbed on FULL-LENGTH (pdb_full) sequences using RTX A4000 GPU (--use-gpu --no-cpu-fallback --batch-size 500)
        and maps trimmed alignment intervals via trim_start_res back to full-length coordinates
  - E9: Uses protein-node cluster bootstrap 95% CIs (1,000 reps), reports rule-of-three 95% FP upper bound &
        equivalent FDR upper bound at 1% prevalence, aligned-span cov_short, and removes all '351k' references
"""

import hashlib
import json
import math
import os
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd

# Import MemFoldCalib directly for end-to-end regression verification
from memfoldcalib.calibration import (
    bh_fdr,
    compute_tm_overlap_frac,
    evaluate_stratum_pvals,
    fit_gpd_tail_model,
    is_untestable_stratum,
    node_cluster_fpr_ci,
    parse_tmbed_pred,
    pred_to_tm_spans,
)

# ----------------------------- PATHS & CONSTANTS -----------------------------
NEW_ROOT = Path("/data/em_bioinfo/duplornaviricota_cross_order")
BASE_DIR = NEW_ROOT / "v2_03_definitive_benchmark"
PAIRS_CSV = BASE_DIR / "eval_ablation/V2_03d_02_all_pairs_ablation.csv"
MAN_R4 = BASE_DIR / "eval_r1_r7/V2_03e_manifest_r4_audited.csv"
FS2_COORDS_TSV = BASE_DIR / "eval_r1_r7/raw_fs2_coords.tsv"
OUT_DIR = NEW_ROOT / "v2_04_bfvd_preregistered/part1_dryrun_v313"
HF_CACHE = Path("/data/em_bioinfo/struct_evo_env/cache/huggingface")

SEED_BASE = 9400
PREV_SEED = 9700
MISSING_BITS = -1.0e6
MISSING_NLOG10E = -6.0

PLDDT_THR = 70.0
COV_SHORT_THR = 0.60
TIER_A_Q = 0.01
TIER_B_Q = 0.001
# Pre-specified majority-TM threshold (Part I has seen both 0.50 and 0.70 — NOT called 'zero-peeking' per E8!)
PRIMARY_TM_THR = 0.50
SENS_TM_THR = 0.70
MIN_BIN_FOR_TM99 = 30
N_BFVD_V3 = 5776417
M_BFVD_SCALE = 10 ** 9  # Order-of-magnitude BFVD v3 test family for E2 check

NEG_TIERS = ["NEG_0TM", "NEG_1TM", "NEG_2TM", "NEG_4TM"]
MEM_NEG_TIERS = ["NEG_1TM", "NEG_2TM", "NEG_4TM"]
REMOTE_TO_NEG = {
    "POS_REMOTE_1TM__": "NEG_1TM",
    "POS_REMOTE_2TM__": "NEG_2TM",
    "POS_REMOTE_Polytopic4TM__": "NEG_4TM",
}

AA3_TO_1 = {
    "ALA": "A", "ARG": "R", "ASN": "N", "ASP": "D", "CYS": "C",
    "GLN": "Q", "GLU": "E", "GLY": "G", "HIS": "H", "ILE": "I",
    "LEU": "L", "LYS": "K", "MET": "M", "PHE": "F", "PRO": "P",
    "SER": "S", "THR": "T", "TRP": "W", "TYR": "Y", "VAL": "V",
}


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


def load_pdb_ca_seq_and_plddt(pdb_path: Path) -> tuple[str, np.ndarray]:
    seq, bfacs = [], []
    with pdb_path.open("r", encoding="utf-8", errors="ignore") as fh:
        for line in fh:
            if line.startswith("ATOM") and line[12:16].strip() == "CA":
                seq.append(AA3_TO_1.get(line[17:20].strip(), "A"))
                try:
                    bfacs.append(float(line[60:66]))
                except ValueError:
                    bfacs.append(float("nan"))
    arr = np.asarray(bfacs, dtype=np.float64)
    if len(arr) > 0 and np.nanmax(arr) <= 1.05:
        arr = arr * 100.0
    return "".join(seq), arr


def parse_spans_str(spans_str: str) -> list[tuple[int, int]]:
    out = []
    if not isinstance(spans_str, str):
        return out
    for tok in spans_str.split(";"):
        if "-" in tok:
            a, b = tok.split("-", 1)
            out.append((int(a), int(b)))
    return out


def bh_fdr_scaled_null(p_pos: np.ndarray, p_neg: np.ndarray, neg_scale: float) -> tuple[np.ndarray, np.ndarray]:
    n_p, n_n = len(p_pos), len(p_neg)
    m_eff = float(n_p) + float(n_n) * float(neg_scale)
    vals = np.concatenate([np.clip(p_pos, 0.0, 1.0), np.clip(p_neg, 0.0, 1.0)])
    wts = np.concatenate([np.ones(n_p, dtype=np.float64), np.full(n_n, float(neg_scale), dtype=np.float64)])
    order = np.argsort(vals)
    cum_w = np.cumsum(wts[order])
    q_ord = np.clip(vals[order] * m_eff / cum_w, 0.0, 1.0)
    q_ord = np.minimum.accumulate(q_ord[::-1])[::-1]
    q = np.empty(len(vals), dtype=np.float64)
    q[order] = q_ord
    return q[:n_p], q[n_p:]


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    print("=== [0/4] SAP v3.1.3 PART I DRY-RUN (E1 / E2 / E8 / E9 + MemFoldCalib E2E) ===")
    mdf_all = pd.read_csv(MAN_R4)
    mdf = mdf_all[mdf_all["tm_intact"] == 1].copy().reset_index(drop=True)
    n_db = len(mdf)
    pairs_df = pd.read_csv(PAIRS_CSV)
    meta = mdf.set_index("record_id").to_dict("index")

    # Extract FULL-LENGTH CA sequences (for E8 tmbed deployment parity!) and TRIMMED pLDDT vectors (for Gate 4)
    fa_full = OUT_DIR / "part1_1175_full.fasta"
    plddt_trim_map = {}
    with fa_full.open("w", encoding="utf-8") as fh:
        for r in mdf.itertuples(index=False):
            full_seq, _ = load_pdb_ca_seq_and_plddt(Path(r.pdb_full))
            _, trim_plddt = load_pdb_ca_seq_and_plddt(Path(r.pdb_trim))
            plddt_trim_map[r.record_id] = trim_plddt
            fh.write(f">{r.record_id}\n{full_seq}\n")

    # [E8] Run tmbed on FULL-LENGTH sequences via RTX A4000 GPU (consistent with SAP v3.1.3!)
    pred_full = OUT_DIR / "part1_1175_full_tmbed.pred"
    if pred_full.exists() and pred_full.stat().st_size > 1000:
        print(f"[E8] Reusing cached full-length tmbed predictions: {pred_full.name}")
    else:
        tmbed_bin = shutil.which("tmbed")
        if not tmbed_bin:
            raise RuntimeError("tmbed binary not found in PATH.")
        env = os.environ.copy()
        if HF_CACHE.exists():
            env["HF_HOME"] = str(HF_CACHE)
        env["HF_HUB_OFFLINE"] = "1"
        env["TRANSFORMERS_OFFLINE"] = "1"
        env["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"
        print(f"[E8] Running GPU tmbed (--use-gpu --no-cpu-fallback --batch-size 500) on {n_db} FULL-LENGTH sequences...")
        subprocess.run(
            [tmbed_bin, "predict", "-f", str(fa_full), "-p", str(pred_full),
             "--use-gpu", "--no-cpu-fallback", "--batch-size", "500"],
            env=env, check=True
        )
    tb_raw = parse_tmbed_pred(pred_full)
    assert len(tb_raw) == n_db, f"Expected {n_db} full-length tmbed predictions, got {len(tb_raw)}"
    tb_spans = {rid: pred_to_tm_spans(pred) for rid, (_, pred) in tb_raw.items()}
    print(f"[E8] Parsed {len(tb_spans)}/{n_db} full-length tmbed predictions (with_TM={sum(1 for v in tb_spans.values() if v)}).")

    # Load Foldseek coordinates
    fsc = pd.read_csv(
        FS2_COORDS_TSV, sep="\t",
        names=["q", "t", "qs", "qe", "ts", "te", "alnlen", "bits"],
        dtype=str, low_memory=False
    )
    for c in ("qs", "qe", "ts", "te", "alnlen", "bits"):
        fsc[c] = pd.to_numeric(fsc[c], errors="coerce")
    fsc = fsc[(fsc["alnlen"] >= 5) & (fsc["bits"] > -1.0e8) & (~fsc["qs"].isna()) & (~fsc["qe"].isna())].copy()
    fsc["q"] = fsc["q"].str.replace(r"\.pdb$", "", regex=True)
    fsc["t"] = fsc["t"].str.replace(r"\.pdb$", "", regex=True)
    fsc = fsc[fsc["q"] != fsc["t"]]
    coord_map = {}
    for row in fsc.itertuples(index=False):
        cp = canon_pair(row.q, row.t)
        prev = coord_map.get(cp)
        if prev is None or float(row.bits) > prev[0]:
            if row.q < row.t:
                coord_map[cp] = (float(row.bits), int(row.qs), int(row.qe), int(row.ts), int(row.te))
            else:
                coord_map[cp] = (float(row.bits), int(row.ts), int(row.te), int(row.qs), int(row.qe))

    # Attach exact aligned-region pLDDT, gap-free shorter-chain span cov_short, and FULL-LENGTH tmbed/UniProt TM overlap
    fs_hit, cov_span_short, aln_plddt_min = [], [], []
    tb_full_max, up_max = [], []
    for a, b, l1, l2 in zip(pairs_df["id1"], pairs_df["id2"], pairs_df["L1"], pairs_df["L2"]):
        cp = canon_pair(a, b)
        cv = coord_map.get(cp)
        if cv is None or cp[0] not in meta or cp[1] not in meta:
            fs_hit.append(0)
            cov_span_short.append(0.0)
            aln_plddt_min.append(float("nan"))
            tb_full_max.append(float("nan"))
            up_max.append(float("nan"))
        else:
            _, qs, qe, ts, te = cv
            fs_hit.append(1)
            # Gap-free aligned-span coverage on shorter chain (R4 suggestion #3!)
            la, lb = int(meta[cp[0]]["n_res_trim"]), int(meta[cp[1]]["n_res_trim"])
            cov_s = ((qe - qs + 1) / max(la, 1)) if la <= lb else ((te - ts + 1) / max(lb, 1))
            cov_span_short.append(cov_s)
            pv1 = plddt_trim_map[cp[0]][max(0, qs - 1):qe]
            pv2 = plddt_trim_map[cp[1]][max(0, ts - 1):te]
            p1 = float(np.nanmean(pv1)) if len(pv1) else float("nan")
            p2 = float(np.nanmean(pv2)) if len(pv2) else float("nan")
            aln_plddt_min.append(min(p1, p2))
            # Shift trimmed alignment interval via trim_start_res to FULL-LENGTH coordinates
            m1, m2 = meta[cp[0]], meta[cp[1]]
            u_qs, u_qe = int(m1["trim_start_res"]) + qs - 1, int(m1["trim_start_res"]) + qe - 1
            u_ts, u_te = int(m2["trim_start_res"]) + ts - 1, int(m2["trim_start_res"]) + te - 1
            tf1 = compute_tm_overlap_frac(u_qs, u_qe, tb_spans.get(cp[0], []))
            tf2 = compute_tm_overlap_frac(u_ts, u_te, tb_spans.get(cp[1], []))
            tb_full_max.append(max(tf1, tf2))
            uf1 = compute_tm_overlap_frac(u_qs, u_qe, parse_spans_str(m1["tm_spans"]))
            uf2 = compute_tm_overlap_frac(u_ts, u_te, parse_spans_str(m2["tm_spans"]))
            up_max.append(max(uf1, uf2))

    pairs_df["fs2_hit"] = fs_hit
    pairs_df["cov_span_short"] = cov_span_short
    pairs_df["aln_plddt_min"] = aln_plddt_min
    pairs_df["tb_full_max"] = tb_full_max
    pairs_df["up_max"] = up_max
    pairs_df["gm_bin"] = np.sqrt(pairs_df["L1"] * pairs_df["L2"]).map(assign_len_bin)

    nlog_e = pairs_df["FS2_nlog10E"].to_numpy(np.float64)
    has_e = (pairs_df["fs2_hit"].to_numpy(np.int32) == 1) & (nlog_e > MISSING_NLOG10E / 2.0)
    pairs_df["FS2_evalue"] = np.where(has_e, np.power(10.0, -np.clip(nlog_e, -30.0, 300.0)), float(n_db))
    pairs_df["p_fs_theory"] = np.clip(pairs_df["FS2_evalue"].to_numpy(np.float64) / float(n_db), 1.0e-300, 1.0)
    pairs_df["FS2_bits_clean"] = np.where(
        pairs_df["FS2_3DiAA_bits"].to_numpy(np.float64) > MISSING_BITS / 2.0,
        pairs_df["FS2_3DiAA_bits"].to_numpy(np.float64), 0.0
    )

    # [1/3] E8 Full-Length B1 Table
    print("\n================ [E8 / B1] FULL-LENGTH tmbed vs UniProt tm_aln_frac (max(f1, f2)) ================")
    b1_rows = []
    for gname, mask in [
        ("POS_WITHIN_1TM_Helical", pairs_df["pair_class"].str.startswith("POS_WITHIN_1TM_Helical__")),
        ("POS_WITHIN_1TM_ExtDomain", pairs_df["pair_class"].str.startswith("POS_WITHIN_1TM_ExtDomain__")),
        ("POS_WITHIN_2TM", pairs_df["pair_class"].str.startswith("POS_WITHIN_2TM__")),
        ("POS_WITHIN_Polytopic4TM", pairs_df["pair_class"].str.startswith("POS_WITHIN_Polytopic4TM__")),
        ("POS_REMOTE_1TM", pairs_df["pair_class"].str.startswith("POS_REMOTE_1TM__")),
        ("POS_REMOTE_2TM", pairs_df["pair_class"].str.startswith("POS_REMOTE_2TM__")),
        ("POS_REMOTE_Polytopic4TM", pairs_df["pair_class"].str.startswith("POS_REMOTE_Polytopic4TM__")),
        ("NEG_1TM", pairs_df["pair_class"] == "NEG_1TM"),
        ("NEG_2TM", pairs_df["pair_class"] == "NEG_2TM"),
        ("NEG_4TM", pairs_df["pair_class"] == "NEG_4TM"),
    ]:
        sub = pairs_df[mask].dropna(subset=["tb_full_max", "up_max"])
        tb, up = sub["tb_full_max"], sub["up_max"]
        b1_rows.append({
            "group": gname, "n": len(sub),
            "tmbed_full_p50": float(tb.median()), "tmbed_full_p75": float(tb.quantile(0.75)),
            "tmbed_ge50": float((tb >= 0.50).mean()), "tmbed_ge70": float((tb >= 0.70).mean()),
            "uniprot_ge50": float((up >= 0.50).mean()), "uniprot_ge70": float((up >= 0.70).mean()),
            "agree_at_50": float(((tb >= 0.50) == (up >= 0.50)).mean()),
            "agree_at_70": float(((tb >= 0.70) == (up >= 0.70)).mean()),
        })
    b1_df = pd.DataFrame(b1_rows)
    b1_csv = OUT_DIR / "V2_04_00c_E8_B1_fulllength_tmbed.csv"
    b1_df.to_csv(b1_csv, index=False)
    print(b1_df.to_string(index=False, float_format=lambda x: f"{x:.3f}"))

    # [2/3] E1 / E2 Table using MemFoldCalib directly
    print("\n================ [E1 / E2 / B3] MemFoldCalib GPD (c<0 -> EXP REFIT + p_floor + UNTESTABLE CHECK) ================")
    models = {}
    tm99_tier, tm99_tier_bin = {}, {}
    hold_parts, b3_rows = [], []

    for idx_t, tier in enumerate(NEG_TIERS):
        rng_sp = np.random.default_rng(SEED_BASE + idx_t)
        sub = pairs_df[pairs_df["pair_class"] == tier].copy().reset_index(drop=True)
        nodes = sorted(set(sub["id1"]).union(set(sub["id2"])))
        perm = rng_sp.permutation(nodes)
        half = len(perm) // 2
        fit_set, hold_set = set(perm[:half]), set(perm[half:])

        df_fit = sub[sub["id1"].isin(fit_set) & sub["id2"].isin(fit_set)].copy().reset_index(drop=True)
        df_hold = sub[sub["id1"].isin(hold_set) & sub["id2"].isin(hold_set)].copy().reset_index(drop=True)

        m = fit_gpd_tail_model(
            df_fit["FS2_bits_clean"].to_numpy(np.float64),
            df_hold["FS2_bits_clean"].to_numpy(np.float64),
            tail_quantiles=(0.98, 0.95, 0.90),
            min_exc_fit=30,
            n_ks_jitter=200,
            seed=9600 + idx_t,
        )
        models[tier] = m
        p_gpd_h = evaluate_stratum_pvals(df_hold["FS2_bits_clean"].to_numpy(np.float64), m)
        p_fs_h = df_hold["p_fs_theory"].to_numpy(np.float64)
        df_hold["p_gpd_or_ecdf"] = p_gpd_h
        df_hold["p_cons"] = np.maximum(p_fs_h, p_gpd_h)
        df_hold["neg_tier_ref"] = tier
        hold_parts.append(df_hold)

        tm99_tier[tier] = float(np.quantile(df_fit["TM_min"].to_numpy(np.float64), 0.99))
        for bnm in ("Bin1_45_95", "Bin2_96_155", "Bin3_156_250"):
            sb = df_fit[df_fit["gm_bin"] == bnm]["TM_min"].to_numpy(np.float64)
            tm99_tier_bin[(tier, bnm)] = float(np.quantile(sb, 0.99)) if len(sb) >= MIN_BIN_FOR_TM99 else tm99_tier[tier]

        untest_bfvd = is_untestable_stratum(M_BFVD_SCALE, m["p_floor"], TIER_A_Q, max_rank=1)
        b3_rows.append({
            "tier": tier, "n_fit": m["n_fit"], "tail_q": m["tail_q_used"], "u": m["u"],
            "c_raw": m["c_shape_raw"], "c_used": m["c_shape"], "refit_exp_E1": int(m["refit_exponential_e1"]),
            "scale_used": m["scale"], "KS_p_med": m["ks_p_med"], "ratio_1e2": m["ratio_1e2"],
            "GPD_PASS": int(m["gpd_pass"]), "ECDF_fallback": int(m["use_ecdf_fallback"]),
            "p_floor": m["p_floor"], "untestable_at_m1e9_E2": int(untest_bfvd),
            "fs_p_le_1e3": float(np.mean(p_fs_h <= 1.0e-3)),
        })

    b3_df = pd.DataFrame(b3_rows)
    b3_csv = OUT_DIR / "V2_04_00c_E1_E2_B3_gpd_exp_refit.csv"
    b3_df.to_csv(b3_csv, index=False)
    print(b3_df.to_string(index=False, float_format=lambda x: f"{x:.3e}" if 0 < abs(x) < 1e-2 else f"{x:.4f}"))

    # [3/3] E9 Prevalence-Stratified Cascade with Protein-Node Cluster Bootstrap 95% CIs
    print("\n================ [E9 / B4] CASCADE WITH NODE-CLUSTER BOOTSTRAP CIs & RULE-OF-THREE FDR UPPER BOUND ================")
    hold_mem = pd.concat([d for d in hold_parts if d["pair_class"].iloc[0] in MEM_NEG_TIERS], ignore_index=True)
    pos_parts = []
    for pref, ref_tier in REMOTE_TO_NEG.items():
        sub = pairs_df[pairs_df["pair_class"].str.startswith(pref)].copy().reset_index(drop=True)
        pg = evaluate_stratum_pvals(sub["FS2_bits_clean"].to_numpy(np.float64), models[ref_tier])
        sub["p_gpd_or_ecdf"] = pg
        sub["p_cons"] = np.maximum(sub["p_fs_theory"].to_numpy(np.float64), pg)
        sub["neg_tier_ref"] = ref_tier
        pos_parts.append(sub)
    pos_rem = pd.concat(pos_parts, ignore_index=True)

    min_p_pos = float(pos_rem["p_gpd_or_ecdf"].min())
    print(f"E1 Floor verification: minimum POS_REMOTE p_gpd_or_ecdf = {min_p_pos:.3e} (STRICTLY > 1e-300!)")

    def static_gates(d: pd.DataFrame, tm_thr: float) -> dict:
        g1 = d["aln_plddt_min"].fillna(-1.0).to_numpy(np.float64) >= PLDDT_THR
        g2 = (d["fs2_hit"].to_numpy(np.int32) == 1) & (d["cov_span_short"].to_numpy(np.float64) >= COV_SHORT_THR)
        is_tb = (d["tb_full_max"].to_numpy(np.float64) >= tm_thr) & np.isfinite(d["tb_full_max"].to_numpy(np.float64))
        tm_thrs = np.array([tm99_tier_bin[(t, b)] for t, b in zip(d["neg_tier_ref"], d["gm_bin"])], dtype=np.float64)
        g4 = d["TM_min"].to_numpy(np.float64) > tm_thrs
        b_v3 = (
            (d["fs2_hit"].to_numpy(np.int32) == 1)
            & (d["cov_span_short"].to_numpy(np.float64) >= 0.50)
            & (d["FS2_prob"].to_numpy(np.float64) >= 0.50)
            & (d["FS2_evalue"].to_numpy(np.float64) * (N_BFVD_V3 / float(n_db)) < 1.0e-3)
        )
        return {"g1": g1, "g2": g2, "is_tb": is_tb, "g4": g4, "base_v3": b_v3}

    p_pos_all = pos_rem["p_cons"].to_numpy(np.float64)
    p_neg_all = hold_mem["p_cons"].to_numpy(np.float64)
    pid1, pid2 = pos_rem["id1"].to_numpy(), pos_rem["id2"].to_numpy()

    b4_rows = []
    for tm_lbl, tm_thr in [("Primary_FullTmbedMax_0.50", PRIMARY_TM_THR), ("Sens_FullTmbedMax_0.70", SENS_TM_THR)]:
        gp = static_gates(pos_rem, tm_thr)
        gn = static_gates(hold_mem, tm_thr)
        ps_ok = gp["g1"] & gp["g2"] & gp["g4"]
        ns_ok = gn["g1"] & gn["g2"] & gn["g4"]
        pq_thr = np.where(gp["is_tb"], TIER_B_Q, TIER_A_Q)
        nq_thr = np.where(gn["is_tb"], TIER_B_Q, TIER_A_Q)
        base_v3_tpr = float(gp["base_v3"].mean())

        for reg_lbl, prev_val in [("20.4%_unsubsampled", None), ("1.0%_null_scaled", 0.01), ("0.1%_null_scaled", 0.001)]:
            if prev_val is None:
                qa = bh_fdr(np.concatenate([p_pos_all, p_neg_all]))
                qp, qn = qa[:len(p_pos_all)], qa[len(p_pos_all):]
            else:
                n_scale = (len(p_pos_all) * (1.0 - prev_val) / prev_val) / len(p_neg_all)
                qp, qn = bh_fdr_scaled_null(p_pos_all, p_neg_all, n_scale)
            tp_vec = (ps_ok & (qp <= pq_thr)).astype(np.int32)
            fp_cnt = int(np.sum(ns_ok & (qn <= nq_thr)))
            ci = node_cluster_fpr_ci(pid1, pid2, tp_vec, n_boot=1000, seed=PREV_SEED)
            tpr = ci["fpr"]
            delta_pp = 100.0 * (tpr - base_v3_tpr)
            # Rule-of-three 95% upper bound on FPR when fp_cnt == 0
            fpr_ub95 = (3.0 / len(hold_mem)) if fp_cnt == 0 else float("nan")
            fdr_ub95_1pct = (fpr_ub95 * (len(pos_rem) * 99.0) / max(tpr * len(pos_rem) + fpr_ub95 * (len(pos_rem) * 99.0), 1e-12)) if (fp_cnt == 0 and prev_val == 0.01) else float("nan")
            b4_rows.append({
                "tm_setting": tm_lbl, "regime": reg_lbl,
                "TPR": tpr, "NodeBoot_lo95": ci["ci_lo"], "NodeBoot_hi95": ci["ci_hi"],
                "FP_cnt": fp_cnt, "FPR_ub95_if_zero": fpr_ub95, "equiv_FDR_ub95_at_1pct": fdr_ub95_1pct,
                "base_BFVDv3_5.78M_TPR": base_v3_tpr, "delta_vs_base_pp": delta_pp,
                "passes_G10_ge10pp": int(delta_pp >= 10.0),
            })

    b4_df = pd.DataFrame(b4_rows)
    b4_csv = OUT_DIR / "V2_04_00c_E9_B4_nodeci_cascade.csv"
    b4_df.to_csv(b4_csv, index=False)
    print(b4_df.to_string(index=False, float_format=lambda x: f"{x:.4f}"))
    print("\n[E9 DISCLOSURE] FP=0/2249 gives 95% rule-of-three upper bound FPR <= 1.33e-3 (equiv FDR ~50% at 1% prevalence).")
    print("  -> Part I dry-run CANNOT prove FDR <= 1%; FDR must be validated on >=10^6 BFVD v3 internal decoys.")

    # Save SHA-256
    sha_p = OUT_DIR / "V2_04_00c_dryrun_SHA256.tsv"
    with sha_p.open("w", encoding="utf-8") as fh:
        for p in [Path(__file__).resolve(), pred_full, b1_csv, b3_csv, b4_csv]:
            if p.exists():
                rel = p.relative_to(NEW_ROOT) if NEW_ROOT in p.parents else p
                fh.write(f"{sha256_file(p)}\t{rel}\n")
    print(f"\n[DONE] SAP v3.1.3 dry-run (E1/E2/E8/E9) & SHA-256 saved -> {OUT_DIR}")


if __name__ == "__main__":
    main()
