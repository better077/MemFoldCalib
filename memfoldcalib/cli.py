"""Command-line interface for MemFoldCalib."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from . import __version__
from .calibration import (
    PRETRAINED_REGISTRY,
    calibrate_hits_dataframe,
    check_domain_applicability,
    compress_fit_scores,
    compute_tm_overlap_frac,
    fit_gpd_tail_model,
    list_pretrained_models,
    load_pretrained_models,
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
        row = {k: v for k, v in m.items() if k != "fit_scores_sorted"}
        row["stratum"] = str(stratum)
        audit_rows.append(row)
        if not args.full_scores:
            m_save = {k: v for k, v in m.items() if k != "fit_scores_sorted"}
            m_save["fit_scores_counts"] = compress_fit_scores(m["fit_scores_sorted"])
            models[str(stratum)] = m_save
        else:
            models[str(stratum)] = m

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
    if args.pretrained:
        payload = load_pretrained_models(args.pretrained)
        source_label = f"pretrained:{args.pretrained}"
    else:
        payload = json.loads(Path(args.model_json).read_text(encoding="utf-8"))
        source_label = str(args.model_json)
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

    dom_meta = payload.get("domain_of_applicability")
    cal = calibrate_hits_dataframe(
        df,
        models=models,
        n_db=args.n_db,
        cov_short_thr=args.cov_short,
        tm_thr=args.tm_thr,
        tier_a_q=args.tier_a_q,
        tier_b_q=args.tier_b_q,
        domain_metadata=None,
    )
    if dom_meta:
        for msg in check_domain_applicability(cal, dom_meta, models=models, calibrated_p=cal["p_cons"].to_numpy(np.float64)):
            print(msg, file=sys.stderr)
    out_p = Path(args.out_tsv)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    cal.to_csv(out_p, sep="\t", index=False)
    print(
        f"[MemFoldCalib] Calibrated {len(cal)} hits using {source_label} -> {out_p} | "
        f"pass_gate={int(cal['pass_gate'].sum())} "
        f"(Tier-A={int((cal['pass_gate'] & (cal['tier'] == 'Tier-A')).sum())}, "
        f"Tier-B={int((cal['pass_gate'] & (cal['tier'] == 'Tier-B')).sum())})"
    )


def _cmd_list_pretrained(_args: argparse.Namespace) -> None:
    reg = list_pretrained_models()
    for name, info in reg.items():
        status = "READY" if info["available"] else "MISSING"
        print(f"[{status}] {name} ({info['filename']}) | version={info['version']} | doi={info['source_doi']}")
        if info["description"]:
            print(f"  {info['description']}")
        for st in info["strata"]:
            m = info["models"][st]
            print(
                f"    - {st:16s}: n_fit={m.get('n_fit', '?')} u={m.get('u', '?')} "
                f"c={m.get('c_shape', '?'):.4f} ecdf_fb={m.get('use_ecdf_fallback', '?')} "
                f"p_floor={m.get('p_floor', '?'):.3e}"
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
    p_fit.add_argument("--full-scores", action="store_true", help="Store full fit_scores_sorted list instead of compact lossless fit_scores_counts.")
    p_fit.set_defaults(func=_cmd_fit_null)

    p_cal = sub.add_parser("calibrate", help="Calibrate Foldseek/structure hits against fitted or bundled pretrained null models.")
    p_cal.add_argument("--hits-tsv", required=True, help="TSV with query, target, qlen, tlen, alnlen, bits, evalue, q_stratum, t_stratum.")
    m_grp = p_cal.add_mutually_exclusive_group(required=True)
    m_grp.add_argument("--model-json", help="JSON model file created by fit-null.")
    m_grp.add_argument("--pretrained", choices=sorted(PRETRAINED_REGISTRY), help="Use a bundled pretrained null model (e.g., afdb5layer).")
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

    p_lp = sub.add_parser("list-pretrained", help="List bundled pretrained null calibration models and strata metadata.")
    p_lp.set_defaults(func=_cmd_list_pretrained)

    args = parser.parse_args(argv)
    args.func(args)


if __name__ == "__main__":
    main()
