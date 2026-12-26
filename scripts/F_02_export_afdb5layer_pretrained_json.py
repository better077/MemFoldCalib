#!/usr/bin/env python3
"""
F_02_export_afdb5layer_pretrained_json.py
Export exact, lossless-compressed `afdb5layer_fs2_models.json` from frozen Part I
5-layer leak-free cellular AFDB v6 NEG_REF Foldseek FS2 pairs (`fs2_orig_vs_orig.tsv`)
for bundling inside `MemFoldCalib v0.2.0` (`--pretrained afdb5layer`).

Accepts CLI path overrides (--manifest, --orig-tsv, --ref-csv, --out-json) so external
users can reproduce the export cleanly without workstation-specific hardcoded paths.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import re
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

from memfoldcalib.calibration import (
    compress_fit_scores,
    evaluate_stratum_pvals,
    fit_gpd_tail_model,
)

NEW_ROOT = Path("/data/em_bioinfo/duplornaviricota_cross_order")
DEFAULT_MAN_R4 = NEW_ROOT / "v2_03_definitive_benchmark/eval_r1_r7/V2_03e_manifest_r4_audited.csv"
DEFAULT_ORIG_TSV = NEW_ROOT / "v2_03_definitive_benchmark/eval_r8_decoy_comparison/raw_tsv/fs2_orig_vs_orig.tsv"
DEFAULT_REF_CSV = NEW_ROOT / "v2_04_bfvd_preregistered/stage2c_external_transfer/V2_04_06_afdb_5layer_models.csv"
DEFAULT_OUT_PKG = NEW_ROOT / "memfoldcalib/memfoldcalib/data/afdb5layer_fs2_models.json"
DEFAULT_OUT_FIG = NEW_ROOT / "paperA_figures/afdb5layer_fs2_models.json"

TM_CLASSES = ("0TM", "1TM", "2TM", "Polytopic_ge3TM")
TM_TO_AFDB = {
    "0TM": "NEG_0TM",
    "1TM": "NEG_1TM",
    "2TM": "NEG_2TM",
    "Polytopic_ge3TM": "NEG_4TM",
}


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 22), b""):
            h.update(chunk)
    return h.hexdigest()


def split_set(val: object) -> set[str]:
    if not isinstance(val, str) or val in ("", "nan", "None"):
        return set()
    return {x.strip() for x in re.split(r"[;,\s]+", val) if x.strip() and x.strip() != "nan"}


def shares_5layer(m1: dict[str, set[str]], m2: dict[str, set[str]]) -> bool:
    for k in ("pfam", "clan", "ipr", "g3d_h", "g3d_t", "ssf"):
        if m1[k] and m2[k] and not m1[k].isdisjoint(m2[k]):
            return True
    return False


def main() -> None:
    ap = argparse.ArgumentParser(description="Export MemFoldCalib afdb5layer_fs2_models.json with domain-of-applicability metadata.")
    ap.add_argument("--manifest", type=Path, default=DEFAULT_MAN_R4, help="Path to V2_03e_manifest_r4_audited.csv")
    ap.add_argument("--orig-tsv", type=Path, default=DEFAULT_ORIG_TSV, help="Path to fs2_orig_vs_orig.tsv")
    ap.add_argument("--ref-csv", type=Path, default=DEFAULT_REF_CSV, help="Optional reference CSV for assertion checks")
    ap.add_argument("--out-json", type=Path, action="append", default=None, help="Output JSON path(s); defaults to package data/ and paperA_figures/")
    ap.add_argument("--skip-ref-check", action="store_true", help="Skip assertion check against V2_04_06_afdb_5layer_models.csv")
    args = ap.parse_args()

    out_targets = args.out_json if args.out_json else [DEFAULT_OUT_PKG, DEFAULT_OUT_FIG]

    print("=== EXPORTING PRETRAINED `afdb5layer_fs2_models.json` FOR MEMFOLDCALIB v0.2.0 ===")
    man = pd.read_csv(args.manifest)
    man = man[(man["tm_intact"] == 1) & (man["role"] == "NEG_REF")].copy()
    ref_df = pd.read_csv(args.ref_csv) if (not args.skip_ref_check and args.ref_csv.exists()) else None

    ann: dict[str, dict[str, set[str]]] = {}
    for r in man.itertuples(index=False):
        ann[str(r.record_id)] = {
            "pfam": split_set(getattr(r, "pfam_ids", "")),
            "clan": split_set(getattr(r, "pfam_clans", "")),
            "ipr": split_set(getattr(r, "interpro_ids", "")),
            "g3d_h": split_set(getattr(r, "gene3d_h", "")),
            "g3d_t": split_set(getattr(r, "gene3d_t", "")),
            "ssf": split_set(getattr(r, "supfam_ids", "")),
        }

    bmap: dict[tuple[str, str], float] = {}
    odf = pd.read_csv(args.orig_tsv, sep="\t", names=["q", "t", "alnlen", "evalue", "bits"], dtype=str)
    odf["bits"] = pd.to_numeric(odf["bits"], errors="coerce")
    odf["q"] = odf["q"].str.replace(r"\.pdb$", "", regex=True)
    odf["t"] = odf["t"].str.replace(r"\.pdb$", "", regex=True)
    for r in odf.itertuples(index=False):
        if r.q != r.t and r.q in ann and r.t in ann and np.isfinite(r.bits):
            pk = (r.q, r.t)
            if pk not in bmap or float(r.bits) > bmap[pk]:
                bmap[pk] = float(r.bits)
    print(f"  Loaded {len(bmap):,} directed NEG_REF x NEG_REF Foldseek FS2 hits.")

    models_out: dict[str, dict] = {}
    fit_nodes_map: dict[str, int] = {}
    probes = np.array([0.0, 10.0, 20.0, 35.0, 60.0, 120.0, 500.0], dtype=np.float64)

    for idx_t, tc in enumerate(TM_CLASSES):
        tier = TM_TO_AFDB[tc]
        nodes = sorted(man[man["tier"] == tier]["record_id"].astype(str).unique())
        rng = np.random.default_rng(4200 + idx_t)
        perm = rng.permutation(nodes)
        half = len(perm) // 2
        fit_nodes, hold_nodes = perm[:half].tolist(), perm[half:].tolist()
        fit_nodes_map[tc] = len(fit_nodes)

        s_fit = np.asarray(
            [bmap.get((a, b), 0.0) for a in fit_nodes for b in fit_nodes if a != b and not shares_5layer(ann[a], ann[b])],
            dtype=np.float64,
        )
        s_hold = np.asarray(
            [bmap.get((a, b), 0.0) for a in hold_nodes for b in hold_nodes if a != b and not shares_5layer(ann[a], ann[b])],
            dtype=np.float64,
        )
        mdl = fit_gpd_tail_model(
            s_fit, s_hold,
            tail_quantiles=(0.98, 0.95, 0.90), min_exc_fit=30, n_ks_jitter=200, seed=42,
        )

        if ref_df is not None:
            rr = ref_df[ref_df["tm_class"] == tc].iloc[0]
            assert mdl["n_fit"] == int(rr["n_fit_pairs"]), f"{tc} n_fit mismatch"
            assert math.isclose(mdl["u"], float(rr["u_bits"]), abs_tol=0.02), f"{tc} u mismatch"
            assert math.isclose(mdl["c_shape"], float(rr["c_used"]), abs_tol=1e-3), f"{tc} c mismatch"
            assert math.isclose(mdl["scale"], float(rr["scale"]), abs_tol=5e-3), f"{tc} scale mismatch"
            assert math.isclose(mdl["p_floor"], float(rr["p_floor"]), rel_tol=1e-3), f"{tc} p_floor mismatch"
            assert int(mdl["use_ecdf_fallback"]) == int(rr["ECDF_fb"]), f"{tc} ecdf_fb mismatch"

        m_comp = {k: v for k, v in mdl.items() if k != "fit_scores_sorted"}
        m_comp["fit_scores_counts"] = compress_fit_scores(mdl["fit_scores_sorted"])
        m_comp["afdb_tier"] = tier
        m_comp["n_nodes_fit"] = len(fit_nodes)
        m_comp["n_nodes_hold"] = len(hold_nodes)
        np.testing.assert_array_equal(evaluate_stratum_pvals(probes, mdl), evaluate_stratum_pvals(probes, m_comp))
        models_out[tc] = m_comp
        print(
            f"  [PASS] {tc:16s} | nodes_fit={len(fit_nodes):2d} | n_fit={mdl['n_fit']:4d} | "
            f"u={mdl['u']:.2f} | c={mdl['c_shape']:.4f} | ecdf_fb={mdl['use_ecdf_fallback']} | p_floor={mdl['p_floor']:.3e}"
        )

    src_hashes = {
        args.manifest.name: sha256_file(args.manifest),
        args.orig_tsv.name: sha256_file(args.orig_tsv),
    }
    if ref_df is not None:
        src_hashes[args.ref_csv.name] = sha256_file(args.ref_csv)

    payload = {
        "name": "afdb5layer",
        "version": "0.2.0",
        "transfer_status": "post_hoc_exploratory_reference_null",
        "engine": "Foldseek 11.b853a93 (--alignment-type 2, 3Di+AA bitscore)",
        "description": (
            "Exploratory reference null distributions fitted on 60-90 five-layer homology-excluded "
            "cellular AFDB v6 Swiss-Prot proteins per stratum (45-250 aa; Pfam, Clan, InterPro, "
            "Gene3D/CATH, SUPFAM exclusions). Empirically improved calibration at alpha >= 1e-3 "
            "in BFVD v3 transfer tests, NOT validated for tail extrapolation below 1e-3 or p_floor."
        ),
        "preregistration_doi": "10.5281/zenodo.25607272",
        "domain_of_applicability": {
            "engine": "Foldseek",
            "engine_version": "11.b853a93",
            "alignment_type": 2,
            "length_min": 45,
            "length_max": 250,
            "polytopic_fit_definition": ">=4-TM",
            "valid_alpha_min": 1e-3,
            "fit_nodes_per_stratum": fit_nodes_map,
            "calibration_status": "exploratory_reference_null_not_validated_below_1e-3",
        },
        "exported_utc": datetime.now(timezone.utc).isoformat(),
        "source_files_sha256": src_hashes,
        "models": models_out,
    }

    text = json.dumps(payload, indent=2)
    for dst in out_targets:
        dst.parent.mkdir(parents=True, exist_ok=True)
        dst.write_text(text, encoding="utf-8")
        print(f"  [SAVED] {dst} ({dst.stat().st_size / 1024:.1f} KB, sha256={sha256_file(dst)})")


if __name__ == "__main__":
    main()
