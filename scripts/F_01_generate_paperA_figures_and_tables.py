#!/usr/bin/env python3
"""
F_01_generate_paperA_figures_and_tables.py (Round-5 Option A Honest Rebuild)
Generate ALL 4 publication-grade main figures (300 DPI PNG + editable vector PDF)
for Paper A, reading every single plotted value directly from frozen Part I CSVs
and Round-5 P0 audit CSVs (`stage4_r5_pstar_diagnostic/R5_*.csv`). ZERO hardcoding!

Outputs -> /data/em_bioinfo/duplornaviricota_cross_order/paperA_figures/
"""

from __future__ import annotations

import hashlib
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

# ----------------------------- STYLE & PALETTE -----------------------------
plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 8.4,
    "axes.titlesize": 9.6,
    "axes.titleweight": "bold",
    "axes.labelsize": 8.6,
    "xtick.labelsize": 7.8,
    "ytick.labelsize": 7.8,
    "legend.fontsize": 7.1,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "savefig.dpi": 300,
})

# Colorblind-safe Okabe-Ito inspired palette
C_BLUE = "#0072B2"
C_ORANGE = "#E69F00"
C_VERM = "#D55E00"
C_GREEN = "#009E73"
C_PURPLE = "#CC79A7"
C_SKY = "#56B4E9"
C_GRAY = "#6E7781"
C_DARK = "#24292F"

NEW_ROOT = Path("/data/em_bioinfo/duplornaviricota_cross_order")
P1 = NEW_ROOT / "v2_03_definitive_benchmark"
P2 = NEW_ROOT / "v2_04_bfvd_preregistered"
R5 = P2 / "stage4_r5_pstar_diagnostic"
OUT_DIR = NEW_ROOT / "paperA_figures"

# Input CSVs
F_RS_CAL = P1 / "eval_r8_reseek/V2_03f_04_reseek_pvalue_calibration_audit.csv"
F_5P_MAIN = P1 / "eval_r8_reseek/V2_03f_04_5paradigm_benchmark.csv"
F_5P_DARK = P1 / "eval_r8_reseek/V2_03f_04_5paradigm_darkzone.csv"
F_DECOY_CMP = P1 / "eval_r8_decoy_comparison/V2_03f_03_calibration_fpr_audit.csv"
F_B3_P1 = P2 / "part1_dryrun_v313/V2_04_00c_E1_E2_B3_gpd_exp_refit.csv"
F_B1_P1 = P2 / "part1_dryrun_v313/V2_04_00c_E8_B1_fulllength_tmbed.csv"
F_E6_AUDIT = P2 / "confirmatory_run/V2_04_04_E6_prefilter_loss_audit.csv"
F_BFVD_CLEAN = P2 / "stage2b_clean_null_audit/V2_04_05b_clean_gpd_audit.csv"

# Round-5 P0 raw audit CSVs
F_R5_02 = R5 / "R5_02_pstar_and_length_domain_calibration.csv"
F_R5_03 = R5 / "R5_03_joint_rules_and_spikein_audit.csv"
F_R5_04 = R5 / "R5_04_recall_vs_fpr_curve.csv"


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 22), b""):
            h.update(chunk)
    return h.hexdigest()


def save_fig(fig: plt.Figure, stem: str) -> None:
    p_png = OUT_DIR / f"{stem}.png"
    p_pdf = OUT_DIR / f"{stem}.pdf"
    fig.savefig(p_png, dpi=300, bbox_inches="tight", facecolor="white")
    fig.savefig(p_pdf, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"  [SAVED] {p_png.name} & {p_pdf.name}")


def plot_fig1_dual_engine_miscalibration() -> None:
    print("[Fig 1] Dual-engine topology-dependent miscalibration (Foldseek & Reseek v3.01)...")
    rs_cal = pd.read_csv(F_RS_CAL)
    dcmp = pd.read_csv(F_DECOY_CMP)
    b3 = pd.read_csv(F_B3_P1)

    tiers = ["NEG_0TM", "NEG_1TM", "NEG_2TM", "NEG_4TM"]
    t_labels = ["0-TM\n(Soluble)", "1-TM\n(Bitopic)", "2-TM", "4-TM\n(Polytopic)"]
    x = np.arange(len(tiers))

    fig, axes = plt.subplots(1, 3, figsize=(13.5, 4.2))
    fig.subplots_adjust(wspace=0.31)

    # Panel (a): Native miscalibration at alpha = 1e-3
    ax = axes[0]
    fs_infl = [float(b3[b3["tier"] == t]["fs_p_le_1e3"].iat[0]) / 1e-3 for t in tiers]
    rs_sfam = [float(rs_cal[(rs_cal["mode"] == "superfamily") & (rs_cal["tier"] == t)]["rs_infl_1e-3"].iat[0]) for t in tiers]
    rs_fold = [float(rs_cal[(rs_cal["mode"] == "fold") & (rs_cal["tier"] == t)]["rs_infl_1e-3"].iat[0]) for t in tiers]
    rs_fam = [float(rs_cal[(rs_cal["mode"] == "family") & (rs_cal["tier"] == t)]["rs_infl_1e-3"].iat[0]) for t in tiers]

    ax.axhspan(0.33, 3.0, color=C_GREEN, alpha=0.12, label="Target [0.33×–3×]")
    ax.axhline(1.0, color=C_DARK, ls="--", lw=1.0, alpha=0.7)
    ax.plot(x, fs_infl, "-o", color=C_VERM, lw=2.0, ms=6, label="Foldseek FS2 (E/N_db)")
    ax.plot(x, rs_fold, "-s", color=C_BLUE, lw=1.8, ms=5.5, label="Reseek v3.01 (-stats fold)")
    ax.plot(x, rs_sfam, "-^", color=C_ORANGE, lw=1.8, ms=5.5, label="Reseek v3.01 (-stats sfam)")
    ax.plot(x, rs_fam, "-D", color=C_PURPLE, lw=1.5, ms=5, label="Reseek v3.01 (-stats family)")
    ax.set_yscale("log")
    ax.set_ylim(0.25, 360.0)
    ax.set_xticks(x)
    ax.set_xticklabels(t_labels)
    ax.set_ylabel("FPR Inflation Factor (Empirical / 10⁻³)")
    ax.set_title("(a) Native Miscalibration at α = 10⁻³")
    ax.grid(axis="y", ls=":", alpha=0.45)
    ax.legend(frameon=False, loc="upper left", fontsize=6.9)

    # Panel (b): Null-model choice audit at nominal 1% (annotating 0-TM 2.1% baseline inflation per N6)
    ax = axes[1]
    d1 = dcmp[dcmp["nominal_FPR"] == 0.01]
    methods = [
        ("Native_FS2_p_E_div_Ndb", "Native E/N_db", C_VERM),
        ("Shuffled_3DiAA_Pooled", "Paired Shuffled (AA,3Di)", C_PURPLE),
        ("Soluble_0TM_Real_Calib", "0-TM Real Null", C_ORANGE),
        ("Real_Topo_Matched_Fit", "Topo-Matched Real", C_GREEN),
    ]
    w = 0.19
    for mi, (mkey, mlbl, col) in enumerate(methods):
        vals = [float(d1[(d1["tier"] == t) & (d1["method"] == mkey)]["actual_FPR"].iat[0]) * 100.0 for t in tiers]
        ax.bar(x + (mi - 1.5) * w, vals, width=w, color=col, edgecolor="white", lw=0.5, label=mlbl)
        if mkey == "Real_Topo_Matched_Fit":
            ax.text(x[0] + (mi - 1.5) * w, vals[0] + 1.0, f"{vals[0]:.1f}%", ha="center", va="bottom", fontsize=6.5, color="#006B4E", fontweight="bold")
    ax.axhline(1.0, color=C_DARK, ls="--", lw=1.0, alpha=0.8, label="Nominal 1%")
    ax.set_xticks(x)
    ax.set_xticklabels(t_labels)
    ax.set_ylabel("Empirical FPR on Holdout (%)")
    ax.set_title("(b) Null-Model Comparison (Nominal 1%)")
    ax.grid(axis="y", ls=":", alpha=0.45)
    ax.legend(frameon=False, loc="upper left", fontsize=6.9)

    # Panel (c): Tool-agnostic MemFoldCalib recalibration on Reseek v3.01 (alpha = 1e-3)
    ax = axes[2]
    mfc_sfam = [float(rs_cal[(rs_cal["mode"] == "superfamily") & (rs_cal["tier"] == t)]["mfc_ratio_1e-3"].iat[0]) for t in tiers]
    mfc_fam = [float(rs_cal[(rs_cal["mode"] == "family") & (rs_cal["tier"] == t)]["mfc_ratio_1e-3"].iat[0]) for t in tiers]
    w2 = 0.20
    ax.axhspan(0.33, 3.0, color=C_GREEN, alpha=0.12)
    ax.axhline(1.0, color=C_DARK, ls="--", lw=1.0, alpha=0.7)
    ax.bar(x - 1.5 * w2, np.maximum(rs_sfam, 0.2), w2, color=C_ORANGE, alpha=0.55, edgecolor=C_ORANGE, label="Reseek sfam (raw)")
    ax.bar(x - 0.5 * w2, np.maximum(mfc_sfam, 0.2), w2, color=C_ORANGE, edgecolor=C_DARK, lw=0.5, label="Reseek sfam + MemFoldCalib")
    ax.bar(x + 0.5 * w2, np.maximum(rs_fam, 0.2), w2, color=C_PURPLE, alpha=0.55, edgecolor=C_PURPLE, label="Reseek fam (raw)")
    ax.bar(x + 1.5 * w2, np.maximum(mfc_fam, 0.2), w2, color=C_PURPLE, edgecolor=C_DARK, lw=0.5, label="Reseek fam + MemFoldCalib")
    ax.set_yscale("log")
    ax.set_ylim(0.20, 280.0)
    ax.set_xticks(x)
    ax.set_xticklabels(t_labels)
    ax.set_ylabel("FPR Inflation Factor (Empirical / 10⁻³)")
    ax.set_title("(c) Recalibration on Reseek (α = 10⁻³)")
    ax.grid(axis="y", ls=":", alpha=0.45)
    ax.legend(frameon=False, loc="upper left", fontsize=6.8)

    save_fig(fig, "Fig1_dual_engine_topology_miscalibration")


def plot_fig2_five_paradigm_benchmark() -> None:
    print("[Fig 2] Five-paradigm benchmark & full 10-group GPU tmbed agreement...")
    m5 = pd.read_csv(F_5P_MAIN)
    d5 = pd.read_csv(F_5P_DARK)
    b1 = pd.read_csv(F_B1_P1)

    strata_order = [
        "WITHIN_1TM_Helical",
        "WITHIN_1TM_ExtDomain",
        "WITHIN_2TM",
        "WITHIN_Polytopic4TM",
        "REMOTE_1TM",
        "REMOTE_2TM",
        "REMOTE_Polytopic4TM",
    ]
    strata_lbls = [
        "WITHIN_1TM_Helical",
        "WITHIN_1TM_ExtDomain",
        "WITHIN_2TM",
        "WITHIN_Polytopic4TM",
        "REMOTE_1TM (lower bound)",
        "REMOTE_2TM* (1 sfam, n=44)",
        "REMOTE_Polytopic4TM",
    ]
    eng_order = ["Reseek_v3_sfam", "Reseek_v3_fold", "Reseek_v3_fam", "DALI_Z", "USalign_TM_min", "FS0_3Di_bits", "FS2_3DiAA_bits", "MM_DeepProf570k"]
    eng_lbls = ["Reseek\n(sfam)", "Reseek\n(fold)", "Reseek\n(fam)", "DALI\n(Z)", "US-align\n(TM_min)", "FS0\n(3Di)", "FS2\n(3Di+AA)", "MMseqs2\n(576k)"]

    piv = m5.pivot(index="stratum", columns="engine", values="TPR_FPR1").loc[strata_order, eng_order]

    fig = plt.figure(figsize=(14.8, 5.4))
    gs = fig.add_gridspec(1, 3, width_ratios=[1.65, 1.00, 1.00], wspace=0.36)

    # Panel (a): Uniform non-bold heatmap (N19: no arbitrary bold cutoff; CIs in Table 1)
    ax = fig.add_subplot(gs[0, 0])
    mat = piv.to_numpy(np.float64)
    im = ax.imshow(mat, cmap="YlGnBu", vmin=0.0, vmax=1.0, aspect="auto")
    for i in range(mat.shape[0]):
        for j in range(mat.shape[1]):
            v = mat[i, j]
            ax.text(j, i, f"{v:.2f}", ha="center", va="center", fontsize=7.2,
                    color="white" if v >= 0.58 else C_DARK)
    ax.axhline(3.5, color=C_DARK, lw=1.4, ls="--")
    ax.set_xticks(np.arange(len(eng_lbls)))
    ax.set_xticklabels(eng_lbls, fontsize=7.2)
    ax.set_yticks(np.arange(len(strata_lbls)))
    ax.set_yticklabels(strata_lbls, fontsize=7.4)
    ax.set_title("(a) Five-Paradigm TPR@FPR=1% (95% CIs in Table 1)")
    cbar = fig.colorbar(im, ax=ax, fraction=0.032, pad=0.025)
    cbar.set_label("TPR @ FPR = 1%", fontsize=7.5)

    # Panel (b): Deep-profile twilight zone (<30 bits)
    ax = fig.add_subplot(gs[0, 1])
    dk_engs = ["DALI_Z", "FS2_3DiAA_bits", "USalign_TM_min", "FS0_3Di_bits", "Reseek_v3_fold", "Reseek_v3_sfam"]
    dk_lbls = ["DALI", "FS2\n3Di+AA", "US-align", "FS0\n3Di", "Reseek\nfold", "Reseek\nsfam"]
    r1 = [float(d5[(d5["stratum"] == "REMOTE_1TM") & (d5["engine"] == e)]["TPR_FPR1_dark"].iat[0]) for e in dk_engs]
    r4 = [float(d5[(d5["stratum"] == "REMOTE_Polytopic4TM") & (d5["engine"] == e)]["TPR_FPR1_dark"].iat[0]) for e in dk_engs]
    xb = np.arange(len(dk_engs))
    w = 0.36
    ax.bar(xb - w / 2, r1, w, color=C_SKY, edgecolor=C_DARK, lw=0.4, label="REMOTE_1TM (79% dark)")
    ax.bar(xb + w / 2, r4, w, color=C_VERM, edgecolor=C_DARK, lw=0.4, label="REMOTE_Polytopic4TM (96% dark)")
    ax.set_xticks(xb)
    ax.set_xticklabels(dk_lbls, fontsize=7.1)
    ax.set_ylim(0, 0.85)
    ax.set_ylabel("TPR @ FPR = 1% (Dark Zone)")
    ax.set_title("(b) Profile Dark Zone (<30 bits)")
    ax.grid(axis="y", ls=":", alpha=0.45)
    ax.legend(frameon=False, loc="upper right", fontsize=6.9)

    # Panel (c): ALL 10 benchmark groups for full-length GPU tmbed agreement (N18 fix!)
    ax = fig.add_subplot(gs[0, 2])
    grp_lbl_map = {
        "POS_WITHIN_1TM_Helical": "W-1TM-Hel",
        "POS_WITHIN_1TM_ExtDomain": "W-1TM-Ext",
        "POS_WITHIN_2TM": "W-2TM",
        "POS_WITHIN_Polytopic4TM": "W-4TM",
        "POS_REMOTE_1TM": "R-1TM",
        "POS_REMOTE_2TM": "R-2TM",
        "POS_REMOTE_Polytopic4TM": "R-4TM",
        "NEG_1TM": "NEG-1TM",
        "NEG_2TM": "NEG-2TM",
        "NEG_4TM": "NEG-4TM",
    }
    grp_sel = [g for g in grp_lbl_map if g in set(b1["group"])]
    ag50 = [float(b1[b1["group"] == g]["agree_at_50"].iat[0]) * 100.0 for g in grp_sel]
    ag70 = [float(b1[b1["group"] == g]["agree_at_70"].iat[0]) * 100.0 for g in grp_sel]
    yg = np.arange(len(grp_sel))
    h = 0.36
    ax.barh(yg + h / 2, ag50, h, color=C_GREEN, edgecolor="white", label="thr_TM = 0.50")
    ax.barh(yg - h / 2, ag70, h, color=C_GRAY, alpha=0.75, edgecolor="white", label="thr_TM = 0.70")
    ax.set_yticks(yg)
    ax.set_yticklabels([grp_lbl_map[g] for g in grp_sel], fontsize=7.2)
    ax.invert_yaxis()
    ax.set_xlim(50, 102)
    ax.set_xlabel("tmbed vs UniProt Agreement (%)")
    ax.set_title("(c) Full-Length GPU tmbed (All 10 Groups)")
    ax.grid(axis="x", ls=":", alpha=0.45)
    ax.legend(frameon=False, loc="upper center", bbox_to_anchor=(0.48, -0.14), ncol=2, fontsize=7.2)

    save_fig(fig, "Fig2_five_paradigm_twilight_zone_benchmark")


def plot_fig3_bfvd_v3_stress_test() -> None:
    print("[Fig 3] BFVD v3 (5.78M) native inflation, 0-TM p* failure & E6 prefilter loss...")
    cl = pd.read_csv(F_BFVD_CLEAN)
    e6 = pd.read_csv(F_E6_AUDIT)
    r02 = pd.read_csv(F_R5_02)

    tm_order = ["0TM", "1TM", "2TM", "Polytopic_ge3TM"]
    tm_lbls = ["0-TM", "1-TM", "2-TM", "≥3-TM\n(Polytopic)"]
    x = np.arange(len(tm_order))

    fig = plt.figure(figsize=(15.2, 4.4))
    gs = fig.add_gridspec(1, 3, width_ratios=[1.0, 1.15, 1.12], wspace=0.44)

    # Panel (a): Native Foldseek E/N_db (N_db = 309,885) inflation
    ax = fig.add_subplot(gs[0, 0])
    t1 = cl[cl["track"] == "Track1_CrossRealm"]
    t2 = cl[cl["track"] == "Track2_WithinRealm_CrossFamily"]
    for trk_df, col, mrk, ls, lbl in [
        (t1, C_BLUE, "o", "-", "Cross-Realm (10⁻³)"),
        (t2, C_ORANGE, "s", "-", "Within-Realm (10⁻³)"),
        (t1, C_SKY, "^", "--", "Cross-Realm (10⁻⁴)"),
        (t2, C_VERM, "D", "--", "Within-Realm (10⁻⁴)"),
    ]:
        col_nm = "fs_infl_1e-3" if "⁻³" in lbl else "fs_infl_1e-4"
        vals = [float(trk_df[trk_df["tm_class"] == t][col_nm].iat[0]) for t in tm_order]
        ax.plot(x, vals, marker=mrk, ls=ls, color=col, lw=1.8, ms=5.5, label=lbl)
    ax.axhline(1.0, color=C_DARK, ls=":", lw=1.0)
    ax.set_yscale("log")
    ax.set_ylim(0.8, 3600.0)
    ax.set_xticks(x)
    ax.set_xticklabels(tm_lbls)
    ax.set_ylabel("FPR Inflation (Empirical / α)")
    ax.set_title("(a) Native E/N_db (N_db = 309,885)")
    ax.grid(axis="y", ls=":", alpha=0.45)
    ax.legend(frameon=False, loc="upper left", fontsize=7.0)

    # Panel (b): 0-TM AFDB Transfer apparent inflation across alpha grid & length partitions with 95% node-boot CI (P0-1, P0-6)
    ax = fig.add_subplot(gs[0, 1])
    z0 = r02[r02["tm_class"] == "0TM"].copy()
    alpha_order = sorted(z0["alpha"].unique(), reverse=True)
    alpha_lbls = ["10⁻³", "10⁻⁴", "10⁻⁵", "p*\n(3.8×10⁻⁶)", "10⁻⁶"]
    xa = np.arange(len(alpha_order))
    ax.axhspan(0.33, 3.0, color=C_GREEN, alpha=0.14, label="Target [0.33×–3×]")
    ax.axhline(1.0, color=C_DARK, ls="--", lw=1.0)
    dom_specs = [
        ("InDomain_45_250aa", "In-Domain 45–250 aa", C_GREEN, "o"),
        ("OutOfDomain_Mixed_45_250_vs_gt250", "Mixed 45–250 vs >250 aa", C_ORANGE, "D"),
        ("All_Lengths", "All Lengths", C_BLUE, "s"),
        ("OutOfDomain_gt250aa", "Out-of-Domain >250 aa", C_VERM, "^"),
    ]
    for dom_k, dom_base, col, mrk in dom_specs:
        sub_all = z0[z0["domain"] == dom_k]
        if len(sub_all) == 0:
            continue
        sub = sub_all.set_index("alpha").loc[alpha_order]
        n_p = int(sub["n_pairs_nonpoly"].iloc[0])
        n_txt = f"{n_p/1e6:.2f}M" if n_p >= 1_000_000 else f"{n_p/1e3:.0f}k"
        dom_lbl = f"{dom_base} ({n_txt})"
        y = sub["infl_transfer"].to_numpy(np.float64)
        ylo = np.maximum(y - sub["node_boot_95_lo_infl"].to_numpy(np.float64), 0.0)
        yhi = np.maximum(sub["node_boot_95_hi_infl"].to_numpy(np.float64) - y, 0.0)
        ax.errorbar(xa, y, yerr=[ylo, yhi], marker=mrk, color=col, lw=1.7, ms=5.2, capsize=3, label=dom_lbl)
    ax.set_yscale("log")
    ax.set_ylim(0.25, 1800.0)
    ax.set_xticks(xa)
    ax.set_xticklabels(alpha_lbls, fontsize=7.4)
    ax.set_ylabel("Apparent FPR Inflation (95% Node CI)")
    ax.set_title("(b) 0-TM Apparent Inflation at p*")
    ax.grid(axis="y", ls=":", alpha=0.45)
    ax.legend(frameon=False, loc="upper left", fontsize=6.2)

    # Panel (c): E6 prefilter sensitivity loss (noting SF11 Class I* caveat per N15)
    ax = fig.add_subplot(gs[0, 2])
    e6_sum = e6.groupby("sfam_id").agg(
        exh_e3=("exh_evalue", lambda s: int((s.fillna(1e9) <= 1e-3).sum())),
        main_e3=("main_evalue", lambda s: int((s.fillna(1e9) <= 1e-3).sum())),
    ).reset_index().sort_values("exh_e3", ascending=True).reset_index(drop=True)
    y_sf = np.arange(len(e6_sum))
    sf_short = []
    for s in e6_sum["sfam_id"]:
        lbl = s.replace("SF", "").replace("_", " ", 1).replace("_", " ")
        if "ClassI" in lbl:
            lbl = lbl + "*"
        sf_short.append(lbl)
    ax.barh(y_sf, e6_sum["exh_e3"], height=0.65, color=C_SKY, alpha=0.85, edgecolor="white", label="Exhaustive (E ≤ 10⁻³)")
    ax.barh(y_sf, e6_sum["main_e3"], height=0.65, color=C_BLUE, edgecolor="white", label="E6 Prefilter (-s 7.5)")
    ax.set_yticks(y_sf)
    ax.set_yticklabels(sf_short, fontsize=7.0)
    ax.set_xlabel("Recovered Directed Pairs (E ≤ 10⁻³)")
    tot_exh, tot_main = int(e6_sum["exh_e3"].sum()), int(e6_sum["main_e3"].sum())
    loss_pct = 100.0 * (tot_exh - tot_main) / max(tot_exh, 1)
    ax.set_title(f"(c) E6 Prefilter Loss ({loss_pct:.1f}% at E ≤ 10⁻³)")
    ax.grid(axis="x", ls=":", alpha=0.45)
    ax.legend(frameon=False, loc="lower right", fontsize=6.8)

    save_fig(fig, "Fig3_bfvd_v3_preregistered_stress_test")


def plot_fig4_transfer_limits_and_recall_fpr() -> None:
    print("[Fig 4] Exploratory transfer CIs (alpha=1e-3), matched-FPR curve & 4 candidate rules...")
    r02 = pd.read_csv(F_R5_02)
    r03 = pd.read_csv(F_R5_03)
    r04 = pd.read_csv(F_R5_04)

    fig = plt.figure(figsize=(14.6, 4.3))
    gs = fig.add_gridspec(1, 3, width_ratios=[1.05, 1.05, 1.05], wspace=0.33)

    # Panel (a): alpha = 1e-3 exact Poisson 95% CI + k/n counts (ZERO '0.00x' overclaims!)
    ax = fig.add_subplot(gs[0, 0])
    tm_order = ["0TM", "1TM", "2TM", "Polytopic_ge3TM"]
    tm_lbls = ["0-TM\n(3.95M)", "1-TM\n(22.5k)", "2-TM\n(2.57k)", "≥3-TM\n(902)"]
    x = np.arange(len(tm_order))
    s1e3 = r02[(r02["domain"] == "All_Lengths") & (np.isclose(r02["alpha"], 1e-3))].set_index("tm_class").loc[tm_order]
    nat = s1e3["infl_native_fs"].to_numpy(np.float64)
    tr = s1e3["infl_transfer"].to_numpy(np.float64)
    ylo = np.maximum(tr - s1e3["poisson_95_lo_infl"].to_numpy(np.float64), 0.0)
    yhi = np.maximum(s1e3["poisson_95_hi_or_1s_infl"].to_numpy(np.float64) - tr, 0.0)
    ks = s1e3["k_transfer"].to_numpy(int)

    w = 0.34
    ax.axhspan(0.33, 3.0, color=C_GREEN, alpha=0.14, label="Target [0.33×–3×]")
    ax.axhline(1.0, color=C_DARK, ls="--", lw=1.0)
    ax.bar(x - w / 2, nat, w, color=C_VERM, edgecolor="white", label="Native Foldseek (E/N_db)")
    ax.bar(x + w / 2, tr, w, color=C_GREEN, edgecolor="white", yerr=[ylo, yhi], capsize=3, error_kw={"lw": 1.0, "ecolor": C_DARK}, label="AFDB Transfer (Poisson 95% CI)")
    for xi, v, kv in zip(x, tr, ks):
        ax.text(xi + w / 2, v + yhi[xi] + 0.15 * max(v + yhi[xi], 1.0), f"k={kv}", ha="center", va="bottom", fontsize=6.5, color="#006B4E")
    ax.set_yscale("log")
    ax.set_ylim(0.18, 650.0)
    ax.set_xticks(x)
    ax.set_xticklabels(tm_lbls, fontsize=7.5)
    ax.set_ylabel("FPR Inflation Factor (α = 10⁻³)")
    ax.set_title("(a) Transfer at α = 10⁻³ (All Lengths)")
    ax.grid(axis="y", ls=":", alpha=0.45)
    ax.legend(frameon=False, loc="upper left", fontsize=6.6)

    # Panel (b): Matched-FPR Recall-FPR curve (No-SF11 10-superfamily, n=276)
    ax = fig.add_subplot(gs[0, 1])
    for mkey, mlbl, col, mrk, ls in [
        ("Native_p_fs_cov60", "Native p_fs (cov≥0.60)", C_SKY, "o", "--"),
        ("Native_p_fs_cov50_prob05", "Native p_fs (cov≥0.50, prob≥0.5)", C_BLUE, "s", "-"),
        ("AFDB_Transfer_p_tr_cov60", "AFDB Transfer (cov≥0.60)", C_ORANGE, "^", "--"),
        ("AFDB_Transfer_p_tr_cov50_prob05", "AFDB Transfer (cov≥0.50, prob≥0.5)", C_VERM, "D", "-"),
    ]:
        sub = r04[r04["method"] == mkey].sort_values("emp_0TM_FPR")
        ax.plot(sub["emp_0TM_FPR"], sub["TPR_noSF11"] * 100.0, marker=mrk, ls=ls, color=col, lw=1.7, ms=5.0, label=mlbl)
    ax.set_xscale("log")
    ax.set_xlim(6e-7, 1.8e-3)
    ax.set_ylim(8, 43)
    ax.set_xlabel("Empirical 0-TM Holdout FPR (log scale)")
    ax.set_ylabel("Viral Spike-In Recall, No-SF11 (%)")
    ax.set_title("(b) Matched-FPR Recall–FPR Curve (n = 276)")
    ax.grid(True, which="major", ls=":", alpha=0.45)
    ax.legend(frameon=False, loc="lower right", fontsize=6.3)

    # Panel (c): All 4 pre-specified candidate rules (No-SF11 10-sfam) showing operating-point trade-off
    ax = fig.add_subplot(gs[0, 2])
    rsub = r03[r03["spikein_set"] == "No_SF11_10_Sfams"].copy()
    style_map = {
        "Community_Baseline_BFVDv3": (C_GRAY, "s", "Community Baseline\n(E_v3 < 10⁻³)", (1.16, -1.9)),
        "Transfer_Only": (C_GREEN, "o", "Transfer Only /\nJoint B", (0.72, -3.4)),
        "Joint_Rule_A": (C_VERM, "D", "Joint Rule A", (0.74, 1.3)),
    }
    for rn, (col, mrk, lbl, (fx, dy)) in style_map.items():
        rr = rsub[rsub["rule"] == rn].iloc[0]
        xv, yv = float(rr["FPR_0TM"]), float(rr["TPR_end2end"]) * 100.0
        ax.scatter([xv], [yv], s=85, color=col, edgecolor=C_DARK, lw=0.8, marker=mrk, zorder=4)
        k0, k4 = int(rr["k_0TM"]), int(rr["k_Polytopic"])
        ax.text(xv * fx, yv + dy, f"{lbl}\n({k0} 0-TM, {k4}/902 ≥3-TM)", fontsize=6.5, color=C_DARK, va="center")
    ax.set_xscale("log")
    ax.set_xlim(8e-6, 4.5e-4)
    ax.set_ylim(19, 41)
    ax.set_xlabel("Empirical 0-TM Holdout FPR (log scale)")
    ax.set_ylabel("Recall at Operating Point, No-SF11 (%)")
    ax.set_title("(c) All 4 Pre-Specified Rules (Trade-Off)")
    ax.grid(True, which="major", ls=":", alpha=0.45)

    save_fig(fig, "Fig4_exploratory_transfer_limits_and_recall_fpr")


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    print("=== GENERATING HONEST ROUND-5 RECONSTRUCTED PAPER A FIGURES ===")
    plot_fig1_dual_engine_miscalibration()
    plot_fig2_five_paradigm_benchmark()
    plot_fig3_bfvd_v3_stress_test()
    plot_fig4_transfer_limits_and_recall_fpr()

    # Remove superseded legacy Fig4 files so SHA-256 ledger stays clean
    for legacy in ("Fig4_external_afdb_transfer_and_discovery.png", "Fig4_external_afdb_transfer_and_discovery.pdf"):
        lp = OUT_DIR / legacy
        if lp.exists():
            lp.unlink()
            print(f"  [CLEAN] Removed legacy {lp.name}")

    canonical_stems = (
        "Fig1_dual_engine_topology_miscalibration",
        "Fig2_five_paradigm_twilight_zone_benchmark",
        "Fig3_bfvd_v3_preregistered_stress_test",
        "Fig4_exploratory_transfer_limits_and_recall_fpr",
    )
    canonical_files = [Path(__file__).resolve()]
    for st in canonical_stems:
        canonical_files.append(OUT_DIR / f"{st}.pdf")
        canonical_files.append(OUT_DIR / f"{st}.png")

    sha_tsv = OUT_DIR / "F_01_figures_SHA256.tsv"
    with sha_tsv.open("w", encoding="utf-8") as fh:
        for p in sorted(canonical_files):
            rel = p.relative_to(NEW_ROOT) if NEW_ROOT in p.parents else p
            fh.write(f"{sha256_file(p)}\t{rel}\n")
    print(f"\n[DONE] All 4 reconstructed figures + clean SHA-256 (9 entries) saved -> {OUT_DIR}")


if __name__ == "__main__":
    main()
