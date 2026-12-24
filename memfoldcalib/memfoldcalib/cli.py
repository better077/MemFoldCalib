"""Command-line interface for MemFoldCalib."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from . import __version__
from .calibration import (
    calibrate_hits_dataframe,
    compute_tm_overlap_frac,
    fit_gpd_tail_model,
    node_cluster_fpr_ci,
    parse_tmbed_pred,
    pred_to_tm_spans,
)


def _cmd_fit_null(args: argparse.Namespace) -> None:
    df = pd.read_csv(args.decoy_tsv, sep="\t")
    required = {"id1", "id2", "stratum", "bits"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"decoy-tsv missing required columns: {sorted(missing)}")

    models: dict[str, dict] = {}
    audit_rows: list[dict] = []
    for idx, (stratum, g) in enumerate(df.groupby("stratum", sort=True)):
        rng = np.random.default_rng(args.seed + idx)
        nodes = sorted(set(g["id1"]).union(set(g["id2"])))
        perm = rng.permutation(nodes)
        half = len(perm) // 2
        fit_set, hold_set = set(perm[:half]), set(perm[half:])
        df_fit = g[g["id1"].isin(fit_set) & g["id2"].isin(fit_set)]
        df_hold = g[g["id1"].isin(hold_set) & g["id2"].isin(hold_set)]
        m = fit_gpd_tail_model(
            df_fit["bits"].to_numpy(np.float64),
            df_hold["bits"].to_numpy(np.float64),
            seed=args.seed + 100 + idx,
        )
        models[str(stratum)] = m
        row = {k: v for k, v in m.items() if k != "fit_scores_sorted"}
        row["stratum"] = str(stratum)
        audit_rows.append(row)

    out_json = Path(args.out_model)
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps({"version": __version__, "models": models}, indent=2), encoding="utf-8")

    audit_df = pd.DataFrame(audit_rows)
    if args.out_audit:
        Path(args.out_audit).parent.mkdir(parents=True, exist_ok=True)
        audit_df.to_csv(args.out_audit, index=False)

    print(f"[MemFoldCalib] Fitted {len(models)} stratum null models -> {out_json}")
    print(audit_df[["stratum", "n_fit", "n_hold", "tail_q_used", "u", "ks_p_med", "ratio_1e2", "gpd_pass", "use_ecdf_fallback"]].to_string(index=False))


def _cmd_calibrate(args: argparse.Namespace) -> None:
    payload = json.loads(Path(args.model_json).read_text(encoding="utf-8"))
    models = payload["models"]
    df = pd.read_csv(args.hits_tsv, sep="\t")

    if args.tmbed_pred and {"qstart", "qend", "tstart", "tend"}.issubset(df.columns):
        raw = parse_tmbed_pred(args.tmbed_pred)
        spans = {rid: pred_to_tm_spans(pred) for rid, (_, pred) in raw.items()}
        tm_max = []
        for r in df.itertuples(index=False):
            f1 = compute_tm_overlap_frac(int(r.qstart), int(r.qend), spans.get(str(r.query), []))
            f2 = compute_tm_overlap_frac(int(r.tstart), int(r.tend), spans.get(str(r.target), []))
            tm_max.append(max(f1, f2))
        df["tm_aln_frac_max"] = tm_max

    cal = calibrate_hits_dataframe(
        df,
        models=models,
        n_db=args.n_db,
        cov_short_thr=args.cov_short,
        tm_thr=args.tm_thr,
        tier_a_q=args.tier_a_q,
        tier_b_q=args.tier_b_q,
    )
    out_p = Path(args.out_tsv)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    cal.to_csv(out_p, sep="\t", index=False)
    print(
        f"[MemFoldCalib] Calibrated {len(cal)} hits -> {out_p} | "
        f"pass_gate={int(cal['pass_gate'].sum())} "
        f"(Tier-A={int((cal['pass_gate'] & (cal['tier'] == 'Tier-A')).sum())}, "
        f"Tier-B={int((cal['pass_gate'] & (cal['tier'] == 'Tier-B')).sum())})"
    )


def _cmd_audit_fpr(args: argparse.Namespace) -> None:
    df = pd.read_csv(args.calibrated_tsv, sep="\t")
    rows = []
    group_col = "stratum" if "stratum" in df.columns else "q_stratum"
    for grp, g in df.groupby(group_col, sort=True):
        ci = node_cluster_fpr_ci(
            g["query"].to_numpy(),
            g["target"].to_numpy(),
            g["pass_gate"].astype(int).to_numpy(),
            n_boot=args.n_boot,
            seed=args.seed,
        )
        rows.append({"stratum": str(grp), "n_pairs": len(g), "n_pass": int(g["pass_gate"].sum()), **ci})
    out_df = pd.DataFrame(rows)
    if args.out_csv:
        Path(args.out_csv).parent.mkdir(parents=True, exist_ok=True)
        out_df.to_csv(args.out_csv, index=False)
    print(out_df.to_string(index=False, float_format=lambda x: f"{x:.4f}"))


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        prog="memfoldcalib",
        description="Topology-stratified statistical calibration for membrane protein structure searches.",
    )
    parser.add_argument("--version", action="version", version=f"memfoldcalib {__version__}")
    sub = parser.add_subparsers(dest="command", required=True)

    p_fit = sub.add_parser("fit-null", help="Fit topology-stratified GPD tail models with jittered KS validation.")
    p_fit.add_argument("--decoy-tsv", required=True, help="Tab-separated decoys with id1, id2, stratum, bits.")
    p_fit.add_argument("--out-model", required=True, help="Output JSON path for fitted null models.")
    p_fit.add_argument("--out-audit", default="", help="Optional CSV path for KS validation summary.")
    p_fit.add_argument("--seed", type=int, default=9400, help="RNG seed for 50/50 node split.")
    p_fit.set_defaults(func=_cmd_fit_null)

    p_cal = sub.add_parser("calibrate", help="Calibrate Foldseek/structure hits against fitted null models.")
    p_cal.add_argument("--hits-tsv", required=True, help="TSV with query, target, qlen, tlen, alnlen, bits, evalue, q_stratum, t_stratum.")
    p_cal.add_argument("--model-json", required=True, help="JSON model file created by fit-null.")
    p_cal.add_argument("--n-db", type=int, required=True, help="Effective database size N_db for E/N_db scaling.")
    p_cal.add_argument("--tmbed-pred", default="", help="Optional 3-line tmbed prediction file for Tier-B assignment.")
    p_cal.add_argument("--cov-short", type=float, default=0.60, help="Minimum alnlen / min(qlen, tlen).")
    p_cal.add_argument("--tm-thr", type=float, default=0.50, help="max(f1, f2) TM overlap threshold for Tier-B.")
    p_cal.add_argument("--tier-a-q", type=float, default=0.01, help="BH-FDR threshold for Tier-A.")
    p_cal.add_argument("--tier-b-q", type=float, default=0.001, help="BH-FDR threshold for Tier-B.")
    p_cal.add_argument("--out-tsv", required=True, help="Output calibrated TSV.")
    p_cal.set_defaults(func=_cmd_calibrate)

    p_aud = sub.add_parser("audit-fpr", help="Compute empirical FPR with protein-node cluster bootstrap 95% CI.")
    p_aud.add_argument("--calibrated-tsv", required=True, help="Calibrated decoy TSV from calibrate subcommand.")
    p_aud.add_argument("--n-boot", type=int, default=1000, help="Bootstrap replicates.")
    p_aud.add_argument("--seed", type=int, default=42, help="RNG seed.")
    p_aud.add_argument("--out-csv", default="", help="Optional CSV output path.")
    p_aud.set_defaults(func=_cmd_audit_fpr)

    args = parser.parse_args(argv)
    args.func(args)


if __name__ == "__main__":
    main()
