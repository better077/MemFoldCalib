#!/usr/bin/env python3
"""
V2_04_06_external_afdb_transfer_calibration.py
Post-hoc / Exploratory Cross-Database Transfer Calibration Test:
  Fits `MemFoldCalib v0.1.1` (E1/E2 GPD) on the FULL 5-layer leak-free cellular AFDB Swiss-Prot
  reference pairs already computed in `fs2_orig_vs_orig.tsv` (~3,500-8,000 clean directed pairs
  per TM class, zero homology leakage across Pfam + Clan + InterPro + Gene3D + SUPFAM), then
  transfers those null models onto:
    1. Clean BFVD v3 `Track1_CrossRealm` Holdout (cross-database calibration check vs native E/N_db)
    2. Frozen E5 viral spike-in (306 directed pairs across 11 ICTV superfamilies)
    3. 23.73M BFVD v3 dsRNA query alignments (Pass-1 q-side + GPU tmbed + Pass-2 conservative R2)

Strictly leaves frozen `stage2_calibration_results/` and `stage2b_clean_null_audit/` untouched!
"""

import csv
import hashlib
import json
import os
import re
import shutil
import subprocess
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import genpareto

from memfoldcalib.calibration import (
    compute_tm_overlap_frac,
    fit_gpd_tail_model,
    is_untestable_stratum,
    parse_tmbed_pred,
    pred_to_tm_spans,
)

# ----------------------------- PATHS & CONSTANTS -----------------------------
NEW_ROOT = Path("/data/em_bioinfo/duplornaviricota_cross_order")
P1_ROOT = NEW_ROOT / "v2_03_definitive_benchmark"
MAN_R4 = P1_ROOT / "eval_r1_r7/V2_03e_manifest_r4_audited.csv"
ORIG_TSV = P1_ROOT / "eval_r8_decoy_comparison/raw_tsv/fs2_orig_vs_orig.tsv"

BFVD_DIR = Path("/data/em_bioinfo/databases/bfvd/unpacked/bfvd_foldseekdb")
BFVD_DB = BFVD_DIR / "bfvd"
META_TSV = Path("/data/em_bioinfo/databases/bfvd/unpacked/bfvd_v3_metadata.tsv")
HF_CACHE = Path("/data/em_bioinfo/struct_evo_env/cache/huggingface")

OUT_ROOT = NEW_ROOT / "v2_04_bfvd_preregistered"
PREP_DIR = OUT_ROOT / "prep"
RUN_DIR = OUT_ROOT / "confirmatory_run"
S2_DIR = OUT_ROOT / "stage2_calibration_results"
S2B_DIR = OUT_ROOT / "stage2b_clean_null_audit"
RES_DIR = OUT_ROOT / "stage2c_external_transfer"

CONF_TSV = PREP_DIR / "V2_04_confirmatory_99pct_nr30.tsv"
QUERY_CSV = PREP_DIR / "V2_04_query_manifest.csv"
SPIKE_CSV = PREP_DIR / "V2_04_spikein_viral_manifest.csv"
SPIKE_PAIRS_CSV = PREP_DIR / "V2_04_spikein_viral_pairs.csv"

DECOY_HITS_GZ = RUN_DIR / "hits_decoys_dual_realm.tsv.gz"
SPIKE_HITS_GZ = RUN_DIR / "hits_spikein_viral.tsv.gz"
DSRNA_HITS_GZ = RUN_DIR / "hits_dsrna_queries.tsv.gz"
TAX_LIN_TSV = RUN_DIR / "taxid_lineages.tsv"
Q_TMBED_PRED = S2_DIR / "query_749_full_tmbed.pred"

CLEAN_DEN_CSV = S2B_DIR / "clean_denominators.csv"
SELF_MM_TSV = S2B_DIR / "mm_dbs/decoy_self_mm.tsv"
SPROT_MM_TSV = S2B_DIR / "mm_dbs/decoy_vs_sprot.tsv"

COLS_12 = ["query", "target", "qstart", "qend", "qlen", "tstart", "tend", "tlen", "alnlen", "bits", "evalue", "prob"]
DECOY_COLS = COLS_12 + ["split", "track", "q_realm", "t_realm", "q_family", "t_family", "q_stratum", "t_stratum"]

N_BFVD_V3 = 5776417
COV_SHORT_THR = 0.60
PRIMARY_TM_THR = 0.50
TIER_A_Q = 0.01
TIER_B_Q = 0.001
BASE_E_THR = 1e-3
BASE_COV_THR = 0.50
BASE_PROB_THR = 0.50
CHUNK_SIZE = 1_000_000
MAX_CAND_TARGETS_TMBED = 5000

TM_TO_AFDB = {
    "0TM": "NEG_0TM",
    "1TM": "NEG_1TM",
    "2TM": "NEG_2TM",
    "Polytopic_ge3TM": "NEG_4TM",
}
TM_CLASSES = ("0TM", "1TM", "2TM", "Polytopic_ge3TM")
ALPHA_LEVELS = (1e-2, 1e-3, 1e-4)

EC_RE = re.compile(r"\bEC\s*(\d+\.\d+\.\d+\.\d+)\b", re.IGNORECASE)
HALLMARK_KW = (
    "dna polymerase", "rna-directed rna polymerase", "rna-dependent rna polymerase", "rdrp",
    "helicase", "methyltransferase", "guanylyltransferase", "protease", "proteinase", "peptidase",
    "integrase", "rnase h", "ribonuclease", "dutpase", "2og-fe", "oxygenase", "hydroxylase",
    "kinase", "reductase", "terminase", "primase", "ligase", "nuclease", "hydrolase",
    "capsid", "coat protein", "glycoprotein", "portal protein", "tail fiber", "lysin", "endolysin",
)
TMBED_BIN = shutil.which("tmbed") or "tmbed"


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 22), b""):
            h.update(chunk)
    return h.hexdigest()


def split_set(val) -> set[str]:
    if not isinstance(val, str) or val in ("", "nan", "None"):
        return set()
    return {x.strip() for x in re.split(r"[;,\s]+", val) if x.strip() and x.strip() != "nan"}


def shares_5layer(m1: dict, m2: dict) -> bool:
    for k in ("pfam", "clan", "ipr", "g3d_h", "g3d_t", "ssf"):
        if m1[k] and m2[k] and not m1[k].isdisjoint(m2[k]):
            return True
    return False


def assign_tm_class(n_tmh: int) -> str:
    if n_tmh <= 0:
        return "0TM"
    if n_tmh == 1:
        return "1TM"
    if n_tmh == 2:
        return "2TM"
    return "Polytopic_ge3TM"


def compute_span_cov_short(qstart, qend, qlen, tstart, tend, tlen) -> np.ndarray:
    qs, qe, ql = np.asarray(qstart, np.float64), np.asarray(qend, np.float64), np.asarray(qlen, np.float64)
    ts, te, tl = np.asarray(tstart, np.float64), np.asarray(tend, np.float64), np.asarray(tlen, np.float64)
    qspan = np.maximum(0.0, qe - qs + 1.0)
    tspan = np.maximum(0.0, te - ts + 1.0)
    return np.where(ql <= tl, qspan / np.maximum(ql, 1.0), tspan / np.maximum(tl, 1.0))


def bh_fdr_sparse(p_obs: np.ndarray, m_total: int) -> np.ndarray:
    p = np.clip(np.asarray(p_obs, dtype=np.float64), 0.0, 1.0)
    n = len(p)
    if n == 0 or m_total <= 0:
        return np.array([], dtype=np.float64)
    order = np.argsort(p)
    ranks = np.arange(1, n + 1, dtype=np.float64)
    q_ord = np.clip(p[order] * float(m_total) / ranks, 0.0, 1.0)
    q_ord = np.minimum.accumulate(q_ord[::-1])[::-1]
    q = np.empty(n, dtype=np.float64)
    q[order] = q_ord
    return q


def bh_p_star(p_obs: np.ndarray, m_total: int, q_thr: float) -> float:
    if len(p_obs) == 0:
        return 0.0
    q = bh_fdr_sparse(p_obs, m_total)
    ok = q <= q_thr
    return float(np.max(p_obs[ok])) if np.any(ok) else 0.0


def bh_p_star_scaled_null(p_pos: np.ndarray, p_neg_obs: np.ndarray, neg_scale: float, n_neg_total: int, q_thr: float) -> float:
    n_p = len(p_pos)
    m_eff = float(n_p) + float(n_neg_total) * float(neg_scale)
    vals = np.concatenate([np.clip(p_pos, 0.0, 1.0), np.clip(p_neg_obs, 0.0, 1.0)])
    wts = np.concatenate([np.ones(n_p, dtype=np.float64), np.full(len(p_neg_obs), float(neg_scale), dtype=np.float64)])
    order = np.argsort(vals)
    cum_w = np.cumsum(wts[order])
    q_ord = np.clip(vals[order] * m_eff / cum_w, 0.0, 1.0)
    q_ord = np.minimum.accumulate(q_ord[::-1])[::-1]
    ok = q_ord <= q_thr
    return float(np.max(vals[order][ok])) if np.any(ok) else 0.0


def eval_afdb_model(scores: np.ndarray, mdl: dict, enforce_floor: bool = True) -> np.ndarray:
    s = np.asarray(scores, dtype=np.float64)
    if len(s) == 0:
        return np.array([], dtype=np.float64)
    fit_sorted = mdl["fit_sorted"]
    n_fit = len(fit_sorted)

    def _ecdf(vals: np.ndarray) -> np.ndarray:
        idx = np.searchsorted(fit_sorted, vals, side="left")
        return np.clip((n_fit - idx + 1.0) / (float(n_fit) + 1.0), 1e-300, 1.0)

    if mdl.get("use_ecdf_fallback", True):
        return _ecdf(s)
    u, tail_frac, c_shape, scale = float(mdl["u"]), float(mdl["tail_frac"]), float(mdl["c_shape"]), float(mdl["scale"])
    p_floor = float(mdl["p_floor"]) if enforce_floor else 1e-300
    out = np.ones(len(s), dtype=np.float64)
    above = s > u
    if np.any(above):
        sf = genpareto.sf(s[above] - u, c_shape, loc=0.0, scale=scale)
        out[above] = np.clip(tail_frac * sf, p_floor, 1.0)
    if np.any(~above):
        out[~above] = np.maximum(_ecdf(s[~above]), p_floor)
    return out


def eval_by_tm(bits: np.ndarray, tm_arr: np.ndarray, models: dict, enforce_floor: bool = True) -> np.ndarray:
    out = np.ones(len(bits), dtype=np.float64)
    for tc in TM_CLASSES:
        mk = (tm_arr == tc)
        if np.any(mk):
            out[mk] = eval_afdb_model(bits[mk], models[tc], enforce_floor=enforce_floor)
    return out


def run_gpu_tmbed_subset(accs: list[str], pred_path: Path, acc_to_key: dict[str, str], label: str) -> dict[str, tuple[str, list[tuple[int, int]]]]:
    uniq_accs = sorted(set(accs))
    fa_path = pred_path.with_suffix(".fasta")
    if not (pred_path.exists() and pred_path.stat().st_size > 100):
        print(f"  [E8 tmbed] Extracting {len(uniq_accs):,} sequences ({label})...")
        keys = [acc_to_key[a] for a in uniq_accs if a in acc_to_key]
        want = set(keys)
        k2a = {acc_to_key[a]: a for a in uniq_accs if a in acc_to_key}
        offsets = {}
        with Path(str(BFVD_DB) + ".index").open("r", encoding="utf-8") as fh:
            for line in fh:
                ps = line.rstrip("\r\n").split("\t")
                if len(ps) >= 3 and ps[0] in want:
                    offsets[ps[0]] = (int(ps[1]), int(ps[2]))
        with BFVD_DB.open("rb") as fdat, fa_path.open("w", encoding="utf-8") as fout:
            for k in keys:
                if k not in offsets:
                    continue
                off, ln = offsets[k]
                fdat.seek(off)
                raw = fdat.read(ln).rstrip(b"\x00\r\n ").decode("ascii", errors="ignore").upper()
                clean = re.sub(r"[^ACDEFGHIKLMNPQRSTVWYX]", "", raw)
                if clean:
                    fout.write(f">{k2a[k]}\n{clean}\n")
        env = os.environ.copy()
        if HF_CACHE.exists():
            env["HF_HOME"] = str(HF_CACHE)
        env["HF_HUB_OFFLINE"] = "1"
        env["TRANSFORMERS_OFFLINE"] = "1"
        env["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"
        subprocess.run([
            TMBED_BIN, "predict", "-f", str(fa_path), "-p", str(pred_path),
            "--use-gpu", "--no-cpu-fallback", "--batch-size", "500"
        ], env=env, check=True)
    raw = parse_tmbed_pred(pred_path)
    return {a: (assign_tm_class(len(pred_to_tm_spans(p))), pred_to_tm_spans(p)) for a, (_, p) in raw.items()}


def step1_fit_afdb_5layer_null(m_dsrna_xp: int) -> tuple[dict, pd.DataFrame]:
    print("\n=== [1/4] FITTING EXTERNAL 5-LAYER LEAK-FREE AFDB SWISS-PROT GPD MODELS ===")
    man = pd.read_csv(MAN_R4)
    man = man[(man["tm_intact"] == 1) & (man["role"] == "NEG_REF")].copy()
    ann = {}
    for r in man.itertuples(index=False):
        ann[str(r.record_id)] = {
            "pfam": split_set(getattr(r, "pfam_ids", "")),
            "clan": split_set(getattr(r, "pfam_clans", "")),
            "ipr": split_set(getattr(r, "interpro_ids", "")),
            "g3d_h": split_set(getattr(r, "gene3d_h", "")),
            "g3d_t": split_set(getattr(r, "gene3d_t", "")),
            "ssf": split_set(getattr(r, "supfam_ids", "")),
        }

    # Load full orig_vs_orig Foldseek FS2 directed bitscores
    bmap = {}
    odf = pd.read_csv(ORIG_TSV, sep="\t", names=["q", "t", "alnlen", "evalue", "bits"], dtype=str)
    odf["bits"] = pd.to_numeric(odf["bits"], errors="coerce")
    odf["q"] = odf["q"].str.replace(r"\.pdb$", "", regex=True)
    odf["t"] = odf["t"].str.replace(r"\.pdb$", "", regex=True)
    for r in odf.itertuples(index=False):
        if r.q != r.t and r.q in ann and r.t in ann and np.isfinite(r.bits):
            pk = (r.q, r.t)
            if pk not in bmap or float(r.bits) > bmap[pk]:
                bmap[pk] = float(r.bits)
    print(f"  Loaded {len(bmap):,} directed NEG_REF x NEG_REF Foldseek FS2 hits from fs2_orig_vs_orig.tsv.")

    models = {}
    rows = []
    json_out = {}
    for idx_t, tc in enumerate(TM_CLASSES):
        tier = TM_TO_AFDB[tc]
        nodes = sorted(man[man["tier"] == tier]["record_id"].astype(str).unique())
        rng = np.random.default_rng(4200 + idx_t)
        perm = rng.permutation(nodes)
        half = len(perm) // 2
        fit_nodes, hold_nodes = perm[:half].tolist(), perm[half:].tolist()

        s_fit = [bmap.get((a, b), 0.0) for a in fit_nodes for b in fit_nodes if a != b and not shares_5layer(ann[a], ann[b])]
        s_hold = [bmap.get((a, b), 0.0) for a in hold_nodes for b in hold_nodes if a != b and not shares_5layer(ann[a], ann[b])]
        # Full model (Fit+Hold pooled) ONLY reported for reference; strictly use Fit->Holdout for validation!
        mdl = fit_gpd_tail_model(
            np.asarray(s_fit, np.float64), np.asarray(s_hold, np.float64),
            tail_quantiles=(0.98, 0.95, 0.90), min_exc_fit=30, n_ks_jitter=200, seed=42
        )
        # Keep sorted array for fast exact ECDF below u
        mdl["fit_sorted"] = np.asarray(mdl.pop("fit_scores_sorted"), dtype=np.float64)
        models[tc] = mdl
        json_out[tc] = {k: v for k, v in mdl.items() if k != "fit_sorted"}

        rows.append({
            "tm_class": tc, "afdb_tier": tier, "n_nodes_fit": len(fit_nodes), "n_nodes_hold": len(hold_nodes),
            "n_fit_pairs": mdl["n_fit"], "n_hold_pairs": mdl["n_hold"],
            "tail_q": mdl["tail_q_used"], "u_bits": round(mdl["u"], 2), "s_max": round(mdl["s_max_decoy"], 1),
            "c_raw": round(mdl["c_shape_raw"], 4), "c_used": round(mdl["c_shape"], 4),
            "refit_E1": int(mdl["refit_exponential_e1"]), "scale": round(mdl["scale"], 3),
            "KS_p_med": round(mdl["ks_p_med"], 4), "ratio_1e2": round(mdl["ratio_1e2"], 3),
            "GPD_PASS": int(mdl["gpd_pass"]), "ECDF_fb": int(mdl["use_ecdf_fallback"]),
            "p_floor": mdl["p_floor"],
            "untest_dsRNA_A": int(is_untestable_stratum(m_dsrna_xp, mdl["p_floor"], TIER_A_Q)),
        })

    df_m = pd.DataFrame(rows)
    df_m.to_csv(RES_DIR / "V2_04_06_afdb_5layer_models.csv", index=False)
    (RES_DIR / "V2_04_06_afdb_5layer_models.json").write_text(json.dumps(json_out, indent=2), encoding="utf-8")
    print(df_m[["tm_class", "n_fit_pairs", "tail_q", "u_bits", "s_max", "c_raw", "c_used", "refit_E1", "scale", "KS_p_med", "ratio_1e2", "GPD_PASS", "p_floor"]].to_string(index=False))
    return models, df_m


def load_clean_bfvd_t1_holdout(n_target: int, scale_v3: float, models: dict) -> tuple[pd.DataFrame, pd.DataFrame]:
    print("\n=== [2/4] CROSS-DATABASE TRANSFER CHECK ON CLEAN BFVD v3 Track1_CrossRealm HOLDOUT ===")
    dec_man = pd.read_csv(RUN_DIR / "decoy_pool_manifest.csv")
    decoy_accs = set(dec_man["accession"].astype(str))
    poly_accs, ecs_map, kw_map = set(), {}, {}
    with META_TSV.open("r", encoding="utf-8", errors="replace") as fh:
        for r in csv.DictReader(fh, delimiter="\t"):
            acc = (r.get("accession") or "").strip()
            if acc in decoy_accs:
                nm = (r.get("protein_name") or "").strip().lower()
                if "polyprotein" in nm:
                    poly_accs.add(acc)
                ec = set(EC_RE.findall(nm))
                kw = {k for k in HALLMARK_KW if k in nm}
                if ec:
                    ecs_map[acc] = ec
                if kw:
                    kw_map[acc] = kw

    self_pairs = set()
    with SELF_MM_TSV.open("r", encoding="utf-8") as fh:
        for line in fh:
            ps = line.split("\t")
            if len(ps) >= 11 and ps[0] != ps[1]:
                a, b = (ps[0], ps[1]) if ps[0] < ps[1] else (ps[1], ps[0])
                self_pairs.add((a, b))
    sprot_hits = defaultdict(set)
    with SPROT_MM_TSV.open("r", encoding="utf-8") as fh:
        for line in fh:
            ps = line.split("\t")
            if len(ps) >= 2:
                sprot_hits[ps[0]].add(ps[1])

    dec = pd.read_csv(DECOY_HITS_GZ, sep="\t", compression="gzip", header=0, names=DECOY_COLS)
    dec = dec[(dec["track"] == "Track1_CrossRealm") & (dec["split"] == "Decoy_Holdout")].copy()
    dec["bits"] = pd.to_numeric(dec["bits"], errors="coerce")
    dec["evalue"] = pd.to_numeric(dec["evalue"], errors="coerce")
    dec["prob"] = pd.to_numeric(dec["prob"], errors="coerce")
    dec = dec.sort_values("bits", ascending=False).drop_duplicates(["query", "target"], keep="first").reset_index(drop=True)
    dec["q_tm"] = dec["q_stratum"].str.split("__", n=1).str[0]
    dec["t_tm"] = dec["t_stratum"].str.split("__", n=1).str[0]
    dec["cov_short"] = compute_span_cov_short(dec["qstart"], dec["qend"], dec["qlen"], dec["tstart"], dec["tend"], dec["tlen"])
    dec["p_fs"] = np.clip(dec["evalue"].to_numpy(np.float64) / float(n_target), 1e-300, 1.0)

    keep = np.ones(len(dec), dtype=bool)
    for i, (q, t) in enumerate(zip(dec["query"].astype(str), dec["target"].astype(str))):
        if q in poly_accs or t in poly_accs:
            keep[i] = False
        elif ((q, t) if q < t else (t, q)) in self_pairs:
            keep[i] = False
        elif (q in sprot_hits and t in sprot_hits and not sprot_hits[q].isdisjoint(sprot_hits[t])):
            keep[i] = False
        elif (q in ecs_map and t in ecs_map and not ecs_map[q].isdisjoint(ecs_map[t])):
            keep[i] = False
        elif (q in kw_map and t in kw_map and not kw_map[q].isdisjoint(kw_map[t])):
            keep[i] = False
    dh = dec[keep].copy().reset_index(drop=True)
    dh["p_tr_floor"] = np.maximum(dh["p_fs"].to_numpy(), np.maximum(
        eval_by_tm(dh["bits"].to_numpy(), dh["q_tm"].to_numpy(), models, enforce_floor=True),
        eval_by_tm(dh["bits"].to_numpy(), dh["t_tm"].to_numpy(), models, enforce_floor=True),
    ))
    dh["p_tr_unclip"] = np.maximum(dh["p_fs"].to_numpy(), np.maximum(
        eval_by_tm(dh["bits"].to_numpy(), dh["q_tm"].to_numpy(), models, enforce_floor=False),
        eval_by_tm(dh["bits"].to_numpy(), dh["t_tm"].to_numpy(), models, enforce_floor=False),
    ))

    clean_den = pd.read_csv(CLEAN_DEN_CSV)
    tr_rows = []
    for tc in TM_CLASSES:
        nh = int(clean_den[(clean_den["split"] == "Decoy_Holdout") & (clean_den["track"] == "Track1_CrossRealm") & (clean_den["tm_class"] == tc)]["n_total_pairs"].sum())
        sub = dh[(dh["q_tm"] == tc) & (dh["t_tm"] == tc)]
        base_v3 = int(((sub["evalue"] * scale_v3 < BASE_E_THR) & (sub["cov_short"] >= BASE_COV_THR) & (sub["prob"] >= BASE_PROB_THR)).sum())
        r = {"tm_class": tc, "n_hold_pairs": nh, "base_v3_fpr": base_v3 / max(nh, 1)}
        for al in ALPHA_LEVELS:
            tag = f"{al:.0e}".replace("-0", "-")
            r[f"fs_infl_{tag}"] = (float((sub["p_fs"] <= al).sum()) / max(nh, 1)) / al
            r[f"tr_ratio_{tag}"] = (float((sub["p_tr_floor"] <= al).sum()) / max(nh, 1)) / al
            r[f"tr_unclip_{tag}"] = (float((sub["p_tr_unclip"] <= al).sum()) / max(nh, 1)) / al
        tr_rows.append(r)
    tr_df = pd.DataFrame(tr_rows)
    tr_df.to_csv(RES_DIR / "V2_04_06_bfvd_transfer_holdout_audit.csv", index=False)
    print(tr_df.to_string(index=False))
    return dh, tr_df


def main():
    RES_DIR.mkdir(parents=True, exist_ok=True)
    print("=== [0/4] EXTERNAL 5-LAYER AFDB TRANSFER CALIBRATION ON BFVD v3 ===")
    conf_df = pd.read_csv(CONF_TSV, sep="\t")
    conf_hc_accs = set(conf_df[conf_df["is_hc_af2"] == 1]["rep_accession"].astype(str))
    n_target = len(conf_hc_accs)
    scale_v3 = float(N_BFVD_V3) / float(n_target)

    q_df = pd.read_csv(QUERY_CSV)
    dsrna_accs = set(q_df["accession"].astype(str))
    sp_df = pd.read_csv(SPIKE_CSV)
    spike_accs = set(sp_df["accession"].astype(str))
    sp_pairs_df = pd.read_csv(SPIKE_PAIRS_CSV)

    acc_to_key, key_to_taxid = {}, {}
    with (BFVD_DIR / "bfvd.lookup").open("r", encoding="utf-8", errors="replace") as fh:
        for line in fh:
            ps = line.rstrip("\r\n").split("\t")
            if len(ps) >= 2:
                acc_to_key[ps[1].split()[0]] = ps[0]
    with (BFVD_DIR / "bfvd_mapping").open("r", encoding="utf-8", errors="replace") as fh:
        for line in fh:
            ps = line.rstrip("\r\n").split("\t")
            if len(ps) >= 2:
                key_to_taxid[ps[0]] = ps[1]
    tax_df = pd.read_csv(TAX_LIN_TSV, sep="\t", dtype=str).fillna("")
    tax_map = tax_df.set_index("taxid").to_dict("index")
    duplo_taxids = {t for t, v in tax_map.items() if "duplornaviricota" in v["lineage"].lower()}
    n_non_duplo = sum(1 for a in conf_hc_accs if key_to_taxid.get(acc_to_key.get(a, ""), "") not in duplo_taxids)
    m_dsrna_all = len(dsrna_accs) * (n_target - 1)
    m_dsrna_xp = len(dsrna_accs) * n_non_duplo
    m_spike_all = len(spike_accs) * (n_target - 1)

    # [1/4] Fit external 5-layer leak-free AFDB models
    models, _ = step1_fit_afdb_5layer_null(m_dsrna_xp)

    # [2/4] Cross-database transfer validation on clean BFVD v3 Track1_CrossRealm Holdout
    dh, _ = load_clean_bfvd_t1_holdout(n_target, scale_v3, models)

    # [3/4] E5 viral spike-in & cross-phylum dsRNA evaluation (both E1-floored and unclipped E1-exp!)
    print("\n=== [3/4] E5 VIRAL SPIKE-IN (306 PAIRS) & CROSS-PHYLUM dsRNA EVALUATION ===")
    tb_q = {a: (assign_tm_class(len(pred_to_tm_spans(p))), pred_to_tm_spans(p)) for a, (_, p) in parse_tmbed_pred(Q_TMBED_PRED).items()}
    q_tm_map = {a: tb_q.get(a, ("0TM", []))[0] for a in dsrna_accs.union(spike_accs)}
    q_sp_map = {a: tb_q.get(a, ("0TM", []))[1] for a in dsrna_accs.union(spike_accs)}

    # Stream dsRNA Pass-1 under unclipped E1-exp (superset for both floored and unclipped!)
    kept = []
    for chunk in pd.read_csv(DSRNA_HITS_GZ, sep="\t", compression="gzip", chunksize=CHUNK_SIZE, header=0, names=COLS_12):
        qa = chunk["query"].astype(str).to_numpy()
        bits = chunk["bits"].to_numpy(np.float64)
        ev = chunk["evalue"].to_numpy(np.float64)
        p_fs = np.clip(ev / float(n_target), 1e-300, 1.0)
        qtm = np.array([q_tm_map.get(q, "0TM") for q in qa], dtype=object)
        p_fl = np.maximum(p_fs, eval_by_tm(bits, qtm, models, enforce_floor=True))
        p_uc = np.maximum(p_fs, eval_by_tm(bits, qtm, models, enforce_floor=False))
        mk = p_uc <= 1e-5
        if np.any(mk):
            sub = chunk.loc[mk].copy()
            sub["cov_short"] = compute_span_cov_short(sub["qstart"], sub["qend"], sub["qlen"], sub["tstart"], sub["tend"], sub["tlen"])
            sub["p_fs"] = p_fs[mk]
            sub["p_q_floor"] = p_fl[mk]
            sub["p_q_unclip"] = p_uc[mk]
            sub["is_xphylum"] = [int(key_to_taxid.get(acc_to_key.get(t, ""), "") not in duplo_taxids) for t in sub["target"].astype(str)]
            kept.append(sub)
    ds_p1 = pd.concat(kept, ignore_index=True) if kept else pd.DataFrame()
    ds_p1 = ds_p1.sort_values("bits", ascending=False).drop_duplicates(["query", "target"], keep="first").reset_index(drop=True)
    xp1 = ds_p1[ds_p1["is_xphylum"] == 1].copy().reset_index(drop=True)
    xp1["q_p1_unclip"] = bh_fdr_sparse(xp1["p_q_unclip"].to_numpy(), m_dsrna_xp)
    pstar_xp_fl = bh_p_star(xp1["p_q_floor"].to_numpy(), m_dsrna_xp, TIER_A_Q)
    pstar_xp_uc = bh_p_star(xp1["p_q_unclip"].to_numpy(), m_dsrna_xp, TIER_A_Q)
    pstar_all_uc = bh_p_star(ds_p1["p_q_unclip"].to_numpy(), m_dsrna_all, TIER_A_Q)
    print(f"  Cross-Phylum dsRNA Pass-1 BH p* (q<=0.01): E1_floored = {pstar_xp_fl:.3e} | E1_unclipped_exp = {pstar_xp_uc:.3e}")
    print(f"  Cross-Phylum dsRNA Pass-1 hits (q<=0.01): unclipped = {int((xp1['q_p1_unclip']<=TIER_A_Q).sum()):,}")

    # Pass-2 target GPU tmbed on Pass-1 cross-phylum q <= 0.01 (capped at 5,000)
    cand_df = xp1[xp1["q_p1_unclip"] <= TIER_A_Q].sort_values("p_q_unclip").copy().reset_index(drop=True)
    cand_tgts = sorted(cand_df["target"].astype(str).unique())
    if len(cand_tgts) > MAX_CAND_TARGETS_TMBED:
        cand_tgts = cand_df["target"].astype(str).drop_duplicates().head(MAX_CAND_TARGETS_TMBED).tolist()
    tb_t = dict(tb_q)
    need_t = [a for a in cand_tgts if a not in tb_t]
    if need_t:
        tb_t.update(run_gpu_tmbed_subset(need_t, RES_DIR / "xphylum_cand_targets_tmbed.pred", acc_to_key, f"{len(need_t):,} xphylum cand targets"))
    cand_df = cand_df[cand_df["target"].isin(set(cand_tgts))].copy().reset_index(drop=True)
    ttm = np.array([tb_t.get(t, ("Polytopic_ge3TM", []))[0] for t in cand_df["target"].astype(str)], dtype=object)
    cand_df["t_tm_class"] = ttm
    cand_df["q_tm_class"] = [q_tm_map.get(q, "0TM") for q in cand_df["query"].astype(str)]
    cand_df["p_tr_floor"] = np.maximum(cand_df["p_q_floor"].to_numpy(), eval_by_tm(cand_df["bits"].to_numpy(), ttm, models, enforce_floor=True))
    cand_df["p_tr_unclip"] = np.maximum(cand_df["p_q_unclip"].to_numpy(), eval_by_tm(cand_df["bits"].to_numpy(), ttm, models, enforce_floor=False))
    cand_df["q_bh_xphylum_unclip"] = bh_fdr_sparse(cand_df["p_tr_unclip"].to_numpy(), m_dsrna_xp)
    cand_df["q_bh_xphylum_floor"] = bh_fdr_sparse(cand_df["p_tr_floor"].to_numpy(), m_dsrna_xp)
    cand_df["tm_aln_frac_max"] = [
        max(compute_tm_overlap_frac(int(r.qstart), int(r.qend), q_sp_map.get(str(r.query), [])),
            compute_tm_overlap_frac(int(r.tstart), int(r.tend), tb_t.get(str(r.target), ("0TM", []))[1]))
        for r in cand_df.itertuples(index=False)
    ]
    cand_df["tier_050"] = np.where(cand_df["tm_aln_frac_max"] >= PRIMARY_TM_THR, "Tier-B", "Tier-A")
    cand_pass = cand_df[
        (cand_df["cov_short"] >= COV_SHORT_THR)
        & (((cand_df["tier_050"] == "Tier-A") & (cand_df["q_bh_xphylum_unclip"] <= TIER_A_Q))
           | ((cand_df["tier_050"] == "Tier-B") & (cand_df["q_bh_xphylum_unclip"] <= TIER_B_Q)))
    ].copy().sort_values("p_tr_unclip").reset_index(drop=True)

    # Enrich metadata + taxonomy for passing cross-phylum dsRNA candidates
    want_m = set(cand_pass["query"]).union(set(cand_pass["target"]))
    meta_map = {}
    with META_TSV.open("r", encoding="utf-8", errors="replace") as fh:
        for r in csv.DictReader(fh, delimiter="\t"):
            if r["accession"] in want_m:
                meta_map[r["accession"]] = r
    for pf, cid in (("q", "query"), ("t", "target")):
        cand_pass[f"{pf}_name"] = [meta_map.get(a, {}).get("protein_name", "") for a in cand_pass[cid]]
        cand_pass[f"{pf}_plddt"] = [meta_map.get(a, {}).get("plddt", "") for a in cand_pass[cid]]
        cand_pass[f"{pf}_realm"] = [tax_map.get(key_to_taxid.get(acc_to_key.get(a, ""), ""), {}).get("realm", "") for a in cand_pass[cid]]
        cand_pass[f"{pf}_phylum"] = [tax_map.get(key_to_taxid.get(acc_to_key.get(a, ""), ""), {}).get("phylum", "") for a in cand_pass[cid]]
        cand_pass[f"{pf}_family"] = [tax_map.get(key_to_taxid.get(acc_to_key.get(a, ""), ""), {}).get("family", "") for a in cand_pass[cid]]
        cand_pass[f"{pf}_host"] = [meta_map.get(a, {}).get("ictv_host_category", "") for a in cand_pass[cid]]
    cand_pass.to_csv(RES_DIR / "V2_04_06_dsrna_xphylum_transfer_candidates.csv", index=False)

    print(f"\n--- Cross-Phylum dsRNA Candidates (AFDB Transfer E1-exp, q<=0.01/0.001, cov>=0.60): {len(cand_pass):,} directed hits ---")
    print(f"    (unique queries={cand_pass['query'].nunique() if len(cand_pass) else 0}, unique targets={cand_pass['target'].nunique() if len(cand_pass) else 0})")
    if len(cand_pass):
        show_c = ["query", "target", "q_family", "t_realm", "t_family", "bits", "evalue", "cov_short", "tm_aln_frac_max", "tier_050", "p_tr_unclip", "q_bh_xphylum_unclip", "t_name"]
        print(cand_pass[show_c].head(15).to_string(index=False))

    # Frozen E5 Viral Spike-In evaluation (306 directed pairs) vs Clean BFVD v3 Track1 Holdout & Community Baseline
    sp_lookup = {}
    for r in sp_pairs_df.itertuples(index=False):
        sp_lookup[(str(r.acc_1), str(r.acc_2))] = r.sfam_id
        sp_lookup[(str(r.acc_2), str(r.acc_1))] = r.sfam_id
    sp_pos = {}
    for chunk in pd.read_csv(SPIKE_HITS_GZ, sep="\t", compression="gzip", chunksize=CHUNK_SIZE, header=0, names=COLS_12):
        qa, ta = chunk["query"].astype(str).to_numpy(), chunk["target"].astype(str).to_numpy()
        for i in range(len(chunk)):
            pk = (qa[i], ta[i])
            if pk in sp_lookup:
                bv = float(chunk["bits"].iat[i])
                if pk not in sp_pos or bv > sp_pos[pk]["bits"]:
                    sp_pos[pk] = {
                        "bits": bv, "evalue": float(chunk["evalue"].iat[i]), "prob": float(chunk["prob"].iat[i]),
                        "cov_short": float(compute_span_cov_short(chunk["qstart"].iat[i], chunk["qend"].iat[i], chunk["qlen"].iat[i], chunk["tstart"].iat[i], chunk["tend"].iat[i], chunk["tlen"].iat[i])),
                    }
    sp_rows = []
    for r in sp_pairs_df.itertuples(index=False):
        for q, t in ((str(r.acc_1), str(r.acc_2)), (str(r.acc_2), str(r.acc_1))):
            h = sp_pos.get((q, t))
            if not h:
                sp_rows.append({"sfam_id": r.sfam_id, "query": q, "target": t, "found_E6": 0, "bits": 0.0, "evalue": 1e3, "prob": 0.0, "cov_short": 0.0, "p_floor": 1.0, "p_unclip": 1.0})
            else:
                qt, tt = q_tm_map.get(q, "0TM"), q_tm_map.get(t, "0TM")
                pfs = min(1.0, max(1e-300, h["evalue"] / float(n_target)))
                pfl = max(pfs, float(eval_afdb_model(np.array([h["bits"]]), models[qt], True)[0]), float(eval_afdb_model(np.array([h["bits"]]), models[tt], True)[0]))
                puc = max(pfs, float(eval_afdb_model(np.array([h["bits"]]), models[qt], False)[0]), float(eval_afdb_model(np.array([h["bits"]]), models[tt], False)[0]))
                sp_rows.append({"sfam_id": r.sfam_id, "query": q, "target": t, "found_E6": 1, "bits": h["bits"], "evalue": h["evalue"], "prob": h["prob"], "cov_short": h["cov_short"], "p_floor": pfl, "p_unclip": puc})
    sp_ev = pd.DataFrame(sp_rows)

    clean_den = pd.read_csv(CLEAN_DEN_CSV)
    nh_t1 = int(clean_den[(clean_den["split"] == "Decoy_Holdout") & (clean_den["track"] == "Track1_CrossRealm")]["n_total_pairs"].sum())
    dh_base_v3 = int(((dh["evalue"] * scale_v3 < BASE_E_THR) & (dh["cov_short"] >= BASE_COV_THR) & (dh["prob"] >= BASE_PROB_THR)).sum())
    p1_uc = bh_p_star_scaled_null(sp_ev["p_unclip"].to_numpy(), dh["p_tr_unclip"].to_numpy(), (len(sp_ev) * 99.0) / max(nh_t1, 1), nh_t1, TIER_A_Q)
    p01_uc = bh_p_star_scaled_null(sp_ev["p_unclip"].to_numpy(), dh["p_tr_unclip"].to_numpy(), (len(sp_ev) * 999.0) / max(nh_t1, 1), nh_t1, TIER_A_Q)
    p1_fl = bh_p_star_scaled_null(sp_ev["p_floor"].to_numpy(), dh["p_tr_floor"].to_numpy(), (len(sp_ev) * 99.0) / max(nh_t1, 1), nh_t1, TIER_A_Q)
    p01_fl = bh_p_star_scaled_null(sp_ev["p_floor"].to_numpy(), dh["p_tr_floor"].to_numpy(), (len(sp_ev) * 999.0) / max(nh_t1, 1), nh_t1, TIER_A_Q)
    base_v3 = ((sp_ev["evalue"] * scale_v3 < BASE_E_THR) & (sp_ev["cov_short"] >= BASE_COV_THR) & (sp_ev["prob"] >= BASE_PROB_THR)).to_numpy()

    comp = []
    for lbl, col, pth, dcol in [
        ("AFDB_Transfer_E1_Floored_XPhylum_pStar", "p_floor", pstar_xp_fl, "p_tr_floor"),
        ("AFDB_Transfer_E1_Unclip_XPhylum_pStar", "p_unclip", pstar_xp_uc, "p_tr_unclip"),
        ("AFDB_Transfer_E1_Unclip_All_pStar", "p_unclip", pstar_all_uc, "p_tr_unclip"),
        ("AFDB_Transfer_E1_Floored_Prev_1.0pct", "p_floor", p1_fl, "p_tr_floor"),
        ("AFDB_Transfer_E1_Unclip_Prev_1.0pct", "p_unclip", p1_uc, "p_tr_unclip"),
        ("AFDB_Transfer_E1_Unclip_Prev_0.1pct", "p_unclip", p01_uc, "p_tr_unclip"),
    ]:
        mk = ((sp_ev[col] <= pth) & (sp_ev["cov_short"] >= COV_SHORT_THR)).to_numpy()
        fp = int(np.sum((dh["cov_short"].to_numpy() >= COV_SHORT_THR) & (dh[dcol].to_numpy() <= pth)))
        comp.append({"method": lbl, "p_star": pth, "TP_of_306": int(mk.sum()), "TPR_end2end": float(mk.mean()), "TPR_given_E6": float(mk[sp_ev["found_E6"] == 1].mean()), "T1_holdout_FP": fp, "T1_holdout_FPR": fp / max(nh_t1, 1), "delta_vs_base_v3_pp": 100.0 * (float(mk.mean()) - float(base_v3.mean()))})
    comp.append({"method": "Community_Baseline_BFVDv3_5.78M", "p_star": np.nan, "TP_of_306": int(base_v3.sum()), "TPR_end2end": float(base_v3.mean()), "TPR_given_E6": float(base_v3[sp_ev["found_E6"] == 1].mean()), "T1_holdout_FP": dh_base_v3, "T1_holdout_FPR": dh_base_v3 / max(nh_t1, 1), "delta_vs_base_v3_pp": 0.0})
    comp_df = pd.DataFrame(comp)
    comp_df.to_csv(RES_DIR / "V2_04_06_spikein_transfer_vs_baseline.csv", index=False)
    print("\n--- [E5 / Gate 10] External AFDB Transfer Recall (306 directed viral pairs) vs Clean Track1 Holdout FPR ---")
    print(comp_df.to_string(index=False))

    # [4/4] SHA-256
    sha_tsv = RES_DIR / "V2_04_06_SHA256.tsv"
    with sha_tsv.open("w", encoding="utf-8") as fh:
        for p in sorted([Path(__file__).resolve(), *RES_DIR.glob("*.csv"), *RES_DIR.glob("*.json")]):
            rel = p.relative_to(NEW_ROOT) if NEW_ROOT in p.parents else p
            fh.write(f"{sha256_file(p)}\t{rel}\n")
    print(f"\n[DONE] External AFDB transfer calibration complete -> {RES_DIR}")


if __name__ == "__main__":
    main()
