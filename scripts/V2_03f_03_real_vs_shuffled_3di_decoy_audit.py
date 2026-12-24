#!/usr/bin/env python3
"""
V2_03f_03_real_vs_shuffled_3di_decoy_audit.py
Direct Part I Head-to-Head Calibration Audit:
  Real Topology-Matched Non-Homologous Decoys
  vs Representation-Shuffled 3Di+AA Decoys (Struct-Caliper-style, Shi et al. Nov 2026)
  vs Reversed 3Di+AA Decoys
  vs Soluble 0-TM Real Decoys (globular-only calibration)
  vs Native Foldseek E-values

Strictly Part I (frozen 1,175 structures). Zero BFVD contact.

Reads:
  /data/em_bioinfo/duplornaviricota_cross_order/v2_03_definitive_benchmark/eval_ablation/pdbs_trim
  /data/em_bioinfo/duplornaviricota_cross_order/v2_03_definitive_benchmark/eval_ablation/V2_03d_02_all_pairs_ablation.csv
  /data/em_bioinfo/duplornaviricota_cross_order/v2_03_definitive_benchmark/eval_r1_r7/V2_03e_manifest_r4_audited.csv
Writes:
  /data/em_bioinfo/duplornaviricota_cross_order/v2_03_definitive_benchmark/eval_r8_decoy_comparison/
"""

import hashlib
import shutil
import subprocess
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import pandas as pd

# ----------------------------- PATHS & CONSTANTS -----------------------------
NEW_ROOT = Path("/data/em_bioinfo/duplornaviricota_cross_order")
BASE_DIR = NEW_ROOT / "v2_03_definitive_benchmark"
PDB_TRIM_SYM = BASE_DIR / "eval_ablation/pdbs_trim"
PAIRS_CSV = BASE_DIR / "eval_ablation/V2_03d_02_all_pairs_ablation.csv"
MAN_R4 = BASE_DIR / "eval_r1_r7/V2_03e_manifest_r4_audited.csv"
OUT_DIR = BASE_DIR / "eval_r8_decoy_comparison"

FOLDSEEK_BIN = shutil.which("foldseek") or "foldseek"
THREADS = 32
SPLIT_SEED_BASE = 9400  # Exact match to V2_04_00_dryrun_sap_v31_on_part1.py
N_SHUF_REPS = 5
SHUF_SEED_BASE = 9500
NEG_TIERS = ["NEG_0TM", "NEG_1TM", "NEG_2TM", "NEG_4TM"]


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def parse_index(index_path: Path) -> list[tuple[str, int, int]]:
    entries = []
    with index_path.open("r", encoding="utf-8") as fh:
        for line in fh:
            parts = line.rstrip("\r\n").split("\t")
            if len(parts) >= 3:
                entries.append((parts[0], int(parts[1]), int(parts[2])))
    return entries


def split_payload_and_suffix(raw: bytes) -> tuple[bytes, bytes]:
    if raw.endswith(b"\n\x00"):
        return raw[:-2], b"\n\x00"
    if raw.endswith(b"\x00"):
        return raw[:-1], b"\x00"
    if raw.endswith(b"\n"):
        return raw[:-1], b"\n"
    return raw, b""


def copy_companion_db_files(orig_prefix: Path, dst_prefix: Path):
    """Copy all untouched Foldseek companion files so q_db shares exact metadata/index offsets."""
    parent = orig_prefix.parent
    stem = orig_prefix.name
    dst_dir = dst_prefix.parent
    dst_stem = dst_prefix.name
    dst_dir.mkdir(parents=True, exist_ok=True)
    for src in parent.iterdir():
        if src.name == stem or src.name.startswith(stem + ".") or src.name.startswith(stem + "_"):
            suffix = src.name[len(stem):]
            if suffix in ("", "_ss"):
                continue  # Payload overwritten explicitly
            dst = dst_dir / (dst_stem + suffix)
            shutil.copy2(src, dst)


def build_transformed_db(
    orig_prefix: Path,
    dst_prefix: Path,
    aa_bytes: bytes,
    ss_bytes: bytes,
    aa_idx: list[tuple[str, int, int]],
    ss_idx: list[tuple[str, int, int]],
    mode: str,
    rng: np.random.Generator | None = None,
):
    """Create db_rev or db_shuf preserving exact byte lengths, .index offsets, and (AA, 3Di) histograms."""
    copy_companion_db_files(orig_prefix, dst_prefix)
    aa_map = {k: (off, ln) for k, off, ln in aa_idx}
    ss_map = {k: (off, ln) for k, off, ln in ss_idx}

    new_aa = bytearray(aa_bytes)
    new_ss = bytearray(ss_bytes)
    n_non_pal = 0
    n_changed = 0

    for key, off_a, ln_a in aa_idx:
        off_s, ln_s = ss_map[key]
        raw_a = aa_bytes[off_a:off_a + ln_a]
        raw_s = ss_bytes[off_s:off_s + ln_s]
        seq_a, suf_a = split_payload_and_suffix(raw_a)
        seq_s, suf_s = split_payload_and_suffix(raw_s)
        assert len(seq_a) == len(seq_s), f"Length mismatch for key={key}: AA={len(seq_a)} vs 3Di={len(seq_s)}"

        if mode == "reverse":
            t_a = seq_a[::-1]
            t_s = seq_s[::-1]
            if seq_a != seq_a[::-1]:
                n_non_pal += 1
                if t_a != seq_a:
                    n_changed += 1
        elif mode == "shuffle":
            assert rng is not None
            perm = rng.permutation(len(seq_a))
            t_a = bytes(seq_a[int(i)] for i in perm)
            t_s = bytes(seq_s[int(i)] for i in perm)
            if len(set(seq_a)) > 1:
                n_non_pal += 1
                if t_a != seq_a or t_s != seq_s:
                    n_changed += 1
        else:
            raise ValueError(f"Unknown mode: {mode}")

        assert len(t_a) == len(seq_a) and len(t_s) == len(seq_s)
        assert Counter(t_a) == Counter(seq_a), f"AA histogram mismatch on key={key}"
        assert Counter(t_s) == Counter(seq_s), f"3Di histogram mismatch on key={key}"

        out_a = t_a + suf_a
        out_s = t_s + suf_s
        assert len(out_a) == ln_a and len(out_s) == ln_s
        new_aa[off_a:off_a + ln_a] = out_a
        new_ss[off_s:off_s + ln_s] = out_s

    assert n_changed == n_non_pal or mode == "shuffle", f"Reversal failed on {n_non_pal - n_changed} entries"
    assert len(new_aa) == len(aa_bytes) and len(new_ss) == len(ss_bytes)
    Path(str(dst_prefix)).write_bytes(bytes(new_aa))
    Path(str(dst_prefix) + "_ss").write_bytes(bytes(new_ss))


def run_foldseek_dir_search(q_db: Path, t_db: Path, out_tsv: Path, work_dir: Path) -> pd.DataFrame:
    """Run exhaustive Foldseek alignment-type 2 search and return clean directed (q, t) max-bits table."""
    if out_tsv.exists() and out_tsv.stat().st_size > 100:
        print(f"  [CACHE] Reusing {out_tsv.name}")
    else:
        shutil.rmtree(work_dir, ignore_errors=True)
        work_dir.mkdir(parents=True, exist_ok=True)
        aln_db = work_dir / "aln"
        tmp_dir = work_dir / "tmp"
        subprocess.run([
            FOLDSEEK_BIN, "search", str(q_db), str(t_db), str(aln_db), str(tmp_dir),
            "--alignment-type", "2", "--exhaustive-search", "1", "-e", "1000",
            "--threads", str(THREADS), "-v", "0"
        ], check=True)
        subprocess.run([
            FOLDSEEK_BIN, "convertalis", str(q_db), str(t_db), str(aln_db), str(out_tsv),
            "--format-output", "query,target,alnlen,evalue,bits", "-v", "0"
        ], check=True)
        shutil.rmtree(work_dir, ignore_errors=True)

    df = pd.read_csv(out_tsv, sep="\t", names=["q", "t", "alnlen", "evalue", "bits"], dtype=str, low_memory=False)
    for c in ("alnlen", "evalue", "bits"):
        df[c] = pd.to_numeric(df[c], errors="coerce")
    df = df[
        (df["alnlen"] >= 5)
        & df["bits"].notna() & np.isfinite(df["bits"]) & (df["bits"] > -1.0e8)
        & df["evalue"].notna() & np.isfinite(df["evalue"])
    ].copy()
    df["q"] = df["q"].str.replace(r"\.pdb$", "", regex=True)
    df["t"] = df["t"].str.replace(r"\.pdb$", "", regex=True)
    df = df[df["q"] != df["t"]]
    # Keep best bits per directed pair (q, t)
    df = df.sort_values("bits", ascending=False).drop_duplicates(subset=["q", "t"], keep="first").reset_index(drop=True)
    return df


def build_score_lookup(df: pd.DataFrame) -> tuple[dict, dict]:
    bmap = dict(zip(zip(df["q"], df["t"]), df["bits"].astype(float)))
    emap = dict(zip(zip(df["q"], df["t"]), df["evalue"].astype(float)))
    return bmap, emap


def summarize_dist(label: str, tier: str, arr: np.ndarray) -> dict:
    a = np.asarray(arr, dtype=np.float64)
    return {
        "tier": tier, "null_type": label, "n_pairs": len(a),
        "frac_zero": float(np.mean(a <= 0.0)),
        "p50": float(np.quantile(a, 0.50)),
        "p95": float(np.quantile(a, 0.95)),
        "p99": float(np.quantile(a, 0.99)),
        "p995": float(np.quantile(a, 0.995)),
        "max": float(np.max(a)),
    }


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    for p in (PDB_TRIM_SYM, PAIRS_CSV, MAN_R4):
        if not p.exists():
            raise FileNotFoundError(f"Missing required Part I input: {p}")

    db_root = OUT_DIR / "dbs"
    raw_dir = OUT_DIR / "raw_tsv"
    work_root = OUT_DIR / "tmp_work"
    db_root.mkdir(parents=True, exist_ok=True)
    raw_dir.mkdir(parents=True, exist_ok=True)

    # [1/4] Create canonical Foldseek DB from frozen Part I trimmed PDBs
    db_orig = db_root / "db_orig"
    if not (Path(str(db_orig) + ".index").exists() and Path(str(db_orig) + "_ss.index").exists()):
        print("[1/4] Building canonical Foldseek DB from frozen pdbs_trim...")
        subprocess.run([FOLDSEEK_BIN, "createdb", str(PDB_TRIM_SYM), str(db_orig), "--threads", str(THREADS), "-v", "0"], check=True)
    else:
        print("[1/4] Reusing cached canonical Foldseek DB db_orig.")

    aa_idx = parse_index(Path(str(db_orig) + ".index"))
    ss_idx = parse_index(Path(str(db_orig) + "_ss.index"))
    assert len(aa_idx) == len(ss_idx), f"Index count mismatch: AA={len(aa_idx)} vs 3Di={len(ss_idx)}"
    assert {k for k, _, _ in aa_idx} == {k for k, _, _ in ss_idx}, "Key sets differ between AA and 3Di DBs"
    n_db = len(aa_idx)
    print(f"  Verified db_orig: n_entries={n_db} (1:1 AA <-> 3Di match)")

    aa_bytes = Path(str(db_orig)).read_bytes()
    ss_bytes = Path(str(db_orig) + "_ss").read_bytes()

    # [2/4] Build Reversed & 5x Shuffled representation-level null DBs
    print("[2/4] Building Reversed + 5x Representation-Shuffled (AA, 3Di) query DBs...")
    db_rev = db_root / "db_rev"
    if not Path(str(db_rev) + ".index").exists():
        build_transformed_db(db_orig, db_rev, aa_bytes, ss_bytes, aa_idx, ss_idx, mode="reverse")
        print("  [PASS] db_rev built (exact byte length, .index offsets & histograms verified).")

    shuf_dbs = []
    for rep in range(N_SHUF_REPS):
        s_db = db_root / f"db_shuf_{rep}"
        if not Path(str(s_db) + ".index").exists():
            rng_rep = np.random.default_rng(SHUF_SEED_BASE + rep)
            build_transformed_db(db_orig, s_db, aa_bytes, ss_bytes, aa_idx, ss_idx, mode="shuffle", rng=rng_rep)
        shuf_dbs.append(s_db)
    print(f"  [PASS] {N_SHUF_REPS}x db_shuf DBs ready (exact byte length & joint (AA, 3Di) pairing preserved).")

    # [3/4] Run exhaustive Foldseek --alignment-type 2 searches (real, reversed, 5x shuffled)
    print("[3/4] Running exhaustive Foldseek FS2 searches (orig + rev + 5x shuf)...")
    orig_df = run_foldseek_dir_search(db_orig, db_orig, raw_dir / "fs2_orig_vs_orig.tsv", work_root / "orig")
    orig_bmap, orig_emap = build_score_lookup(orig_df)
    print(f"  orig_vs_orig directed hits: {len(orig_df)}")

    rev_df = run_foldseek_dir_search(db_rev, db_orig, raw_dir / "fs2_rev_vs_orig.tsv", work_root / "rev")
    rev_bmap, _ = build_score_lookup(rev_df)
    print(f"  rev_vs_orig  directed hits: {len(rev_df)}")

    shuf_bmaps = []
    for rep, s_db in enumerate(shuf_dbs):
        sdf = run_foldseek_dir_search(s_db, db_orig, raw_dir / f"fs2_shuf{rep}_vs_orig.tsv", work_root / f"shuf{rep}")
        sb, _ = build_score_lookup(sdf)
        shuf_bmaps.append(sb)
        print(f"  shuf{rep}_vs_orig directed hits: {len(sdf)}")

    shutil.rmtree(work_root, ignore_errors=True)

    # [4/4] Compare Null Distributions & Calibration FPR on exact V2_04_00 50/50 node split
    print("\n[4/4] Comparing Real vs Reversed vs Shuffled (Struct-Caliper-style) vs Native E-value...")
    pairs_df = pd.read_csv(PAIRS_CSV)
    dist_rows = []
    fpr_rows = []

    # Pre-store real 0-TM Fit directed scores for globular-only calibration control
    sol_fit_bits = None
    tier_cache = {}

    for idx_t, tier in enumerate(NEG_TIERS):
        rng_sp = np.random.default_rng(SPLIT_SEED_BASE + idx_t)
        sub = pairs_df[pairs_df["pair_class"] == tier].copy().reset_index(drop=True)
        nodes = sorted(set(sub["id1"]).union(set(sub["id2"])))
        perm = rng_sp.permutation(nodes)
        half = len(perm) // 2
        fit_set, hold_set = set(perm[:half]), set(perm[half:])

        fit_pairs = [
            (a, b) for a, b in zip(sub["id1"], sub["id2"])
            if (a in fit_set and b in fit_set)
        ]
        hold_pairs = [
            (a, b) for a, b in zip(sub["id1"], sub["id2"])
            if (a in hold_set and b in hold_set)
        ]
        # Directed pairs in BOTH orientations (strictly matched for real vs rev/shuf comparison!)
        fit_dir = [(a, b) for a, b in fit_pairs] + [(b, a) for a, b in fit_pairs]
        hold_dir = [(a, b) for a, b in hold_pairs] + [(b, a) for a, b in hold_pairs]

        real_fit_b = np.array([orig_bmap.get(p, 0.0) for p in fit_dir], dtype=np.float64)
        real_hold_b = np.array([orig_bmap.get(p, 0.0) for p in hold_dir], dtype=np.float64)
        real_hold_e = np.array([orig_emap.get(p, float(n_db)) for p in hold_dir], dtype=np.float64)
        rev_fit_b = np.array([rev_bmap.get(p, 0.0) for p in fit_dir], dtype=np.float64)
        shuf_fit_b = np.concatenate([
            np.array([sb.get(p, 0.0) for p in fit_dir], dtype=np.float64)
            for sb in shuf_bmaps
        ])

        if tier == "NEG_0TM":
            sol_fit_bits = real_fit_b.copy()

        # Table 1: Null distributions
        dist_rows.append(summarize_dist("Real_Topo_Fit", tier, real_fit_b))
        dist_rows.append(summarize_dist("Real_Topo_Holdout", tier, real_hold_b))
        dist_rows.append(summarize_dist("Reversed_3DiAA", tier, rev_fit_b))
        dist_rows.append(summarize_dist("Shuffled_3DiAA_5x", tier, shuf_fit_b))

        tier_cache[tier] = (hold_dir, real_fit_b, real_hold_b, real_hold_e, rev_fit_b, shuf_fit_b)

    # Table 2: Calibration FPR Audit on Real_Topo_Holdout (actual FPR vs nominal 1% and 0.5%)
    for tier in NEG_TIERS:
        hold_dir, real_fit_b, real_hold_b, real_hold_e, rev_fit_b, shuf_fit_b = tier_cache[tier]
        n_hold = len(real_hold_b)

        # Group holdout directed pairs by query q for Query-Specific Shuffled calibration (Struct-Caliper-style)
        by_q = defaultdict(list)
        for idx_p, (q, t) in enumerate(hold_dir):
            by_q[q].append((idx_p, t))
        qs_hit_01 = np.zeros(n_hold, dtype=np.int32)
        qs_hit_005 = np.zeros(n_hold, dtype=np.int32)
        for q, items in by_q.items():
            # Background scores for query q: 5 shuffled copies of q vs all holdout targets paired with q
            bg = []
            for sb in shuf_bmaps:
                for _, t in items:
                    bg.append(sb.get((q, t), 0.0))
            bg_arr = np.asarray(bg, dtype=np.float64)
            tq_99 = float(np.quantile(bg_arr, 0.99))
            tq_995 = float(np.quantile(bg_arr, 0.995))
            for idx_p, _ in items:
                if real_hold_b[idx_p] > tq_99:
                    qs_hit_01[idx_p] = 1
                if real_hold_b[idx_p] > tq_995:
                    qs_hit_005[idx_p] = 1

        def add_fpr_row(method: str, nom_fpr: float, fpr_actual: float, thr_val: float):
            fpr_rows.append({
                "tier": tier, "method": method, "n_hold_dir": n_hold,
                "nominal_FPR": nom_fpr, "thr_bits": thr_val,
                "actual_FPR": fpr_actual, "inflation_x": fpr_actual / nom_fpr,
            })

        for nom_p, q_lvl in [(0.01, 0.99), (0.005, 0.995)]:
            t_shuf = float(np.quantile(shuf_fit_b, q_lvl))
            t_rev = float(np.quantile(rev_fit_b, q_lvl))
            t_0tm = float(np.quantile(sol_fit_bits, q_lvl))
            t_real = float(np.quantile(real_fit_b, q_lvl))
            add_fpr_row("Shuffled_3DiAA_Pooled", nom_p, float(np.mean(real_hold_b > t_shuf)), t_shuf)
            add_fpr_row("Reversed_3DiAA_Pooled", nom_p, float(np.mean(real_hold_b > t_rev)), t_rev)
            add_fpr_row("Soluble_0TM_Real_Calib", nom_p, float(np.mean(real_hold_b > t_0tm)), t_0tm)
            add_fpr_row("Real_Topo_Matched_Fit", nom_p, float(np.mean(real_hold_b > t_real)), t_real)

        add_fpr_row("Shuffled_3DiAA_QuerySpec", 0.01, float(np.mean(qs_hit_01)), float("nan"))
        add_fpr_row("Shuffled_3DiAA_QuerySpec", 0.005, float(np.mean(qs_hit_005)), float("nan"))
        add_fpr_row("Native_FS2_p_E_div_Ndb", 0.01, float(np.mean((real_hold_e / float(n_db)) <= 0.01)), float("nan"))
        add_fpr_row("Native_FS2_raw_E_le_0.01", 0.01, float(np.mean(real_hold_e <= 0.01)), float("nan"))

    dist_df = pd.DataFrame(dist_rows)
    fpr_df = pd.DataFrame(fpr_rows)
    dist_csv = OUT_DIR / "V2_03f_03_null_distributions.csv"
    fpr_csv = OUT_DIR / "V2_03f_03_calibration_fpr_audit.csv"
    dist_df.to_csv(dist_csv, index=False)
    fpr_df.to_csv(fpr_csv, index=False)

    print("\n================ [TABLE 1] NULL SCORE DISTRIBUTIONS (FS2_3DiAA_bits, DIRECTED) ================")
    print(dist_df.to_string(index=False, float_format=lambda x: f"{x:.3f}"))

    print("\n================ [TABLE 2] ACTUAL EMPIRICAL FPR ON DECOY_HOLDOUT (NOMINAL 1.0%) ================")
    t1 = fpr_df[fpr_df["nominal_FPR"] == 0.01].copy()
    print(t1.to_string(index=False, float_format=lambda x: f"{x:.4f}"))

    print("\n================ [TABLE 3] ACTUAL EMPIRICAL FPR ON DECOY_HOLDOUT (NOMINAL 0.5%) ================")
    t05 = fpr_df[fpr_df["nominal_FPR"] == 0.005].copy()
    print(t05.to_string(index=False, float_format=lambda x: f"{x:.4f}"))

    # Clean large DB copies to keep /data tidy? Keep raw TSVs + CSVs + SHA-256 (dbs are tiny ~10 MB)
    sha_p = OUT_DIR / "V2_03f_03_SHA256.tsv"
    to_hash = [Path(__file__).resolve(), dist_csv, fpr_csv, raw_dir / "fs2_orig_vs_orig.tsv", raw_dir / "fs2_rev_vs_orig.tsv"]
    with sha_p.open("w", encoding="utf-8") as fh:
        for p in to_hash:
            if p.exists():
                rel = p.relative_to(NEW_ROOT) if NEW_ROOT in p.parents else p
                fh.write(f"{sha256_file(p)}\t{rel}\n")
    print(f"\n[DONE] Real vs Reversed vs Shuffled decoy audit & SHA-256 saved to: {OUT_DIR}")


if __name__ == "__main__":
    main()
