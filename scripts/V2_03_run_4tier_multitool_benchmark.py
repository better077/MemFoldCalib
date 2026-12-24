#!/usr/bin/env python3
import hashlib, re, shutil, subprocess
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
import numpy as np
import pandas as pd
from Bio import SeqIO
from Bio.Seq import Seq
from Bio.SeqRecord import SeqRecord
from scipy.stats import rankdata

NEW_ROOT = Path("/data/em_bioinfo/duplornaviricota_cross_order")
BENCH_MANIFEST = NEW_ROOT / "v2_01_benchmark_sets/V2_02_master_benchmark_manifest.csv"
VIRAL_INV = NEW_ROOT / "03_struct_evo/pilot_clean/P3_02_clean_structures_inventory.csv"
VIRAL_PAIRS = NEW_ROOT / "03_struct_evo/pilot_clean/P3_02_usalign_clean_pairs.csv"
OUT_DIR = NEW_ROOT / "v2_02_benchmark_eval"
ALL_PDB_DIR = OUT_DIR / "all_414_pdbs_sym"

MMSEQS_BIN = shutil.which("mmseqs") or "/data/em_bioinfo/struct_evo_env/localcolabfold/colabfold-conda/bin/mmseqs"
SEED, N_BOOT, N_MAXSTAT_REPS = 42, 2000, 5000

AA3_TO_1 = {"ALA":"A","ARG":"R","ASN":"N","ASP":"D","CYS":"C","GLN":"Q","GLU":"E","GLY":"G","HIS":"H","ILE":"I",
            "LEU":"L","LYS":"K","MET":"M","PHE":"F","PRO":"P","SER":"S","THR":"T","TRP":"W","TYR":"Y","VAL":"V"}
MEM_KEYS = ["P6_Fus","P9_Env","P10_Holin","P12_Chap","NSP4","NS3_Virop","FAST_Fus"]

def extract_ca_seq(pdb_path: Path) -> str:
    aa, seen = [], set()
    for line in pdb_path.read_text(encoding="utf-8", errors="ignore").splitlines():
        if line.startswith("ATOM") and line[12:16].strip() == "CA":
            key = (line[21], line[22:27])
            if key not in seen:
                seen.add(key); aa.append(AA3_TO_1.get(line[17:20].strip().upper(), "X"))
    return "".join(aa)

def classify_viral_topo(pkey: str) -> str:
    if pkey in {"P9_Env","P10_Holin","FAST_Fus"}: return "Viral_1TM"
    if pkey == "NS3_Virop": return "Viral_2TM"
    return "Viral_OtherMem"

def shared_pfam(p1: str, p2: str) -> bool:
    if not p1 or not p2 or p1 == "nan" or p2 == "nan": return False
    return bool({x for x in str(p1).split(";") if x} & {x for x in str(p2).split(";") if x})

def run_usalign_pair(args):
    id1, p1, id2, p2, pclass = args
    res = subprocess.run(["USalign", str(p1), str(p2)], stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    if res.returncode != 0: return None
    out = res.stdout
    l1, l2 = re.search(r"Length of Structure_1:\s+(\d+)", out), re.search(r"Length of Structure_2:\s+(\d+)", out)
    ali = re.search(r"Aligned length=\s*(\d+),\s*RMSD=\s*([\d.]+),\s*Seq_ID=n_identical/n_aligned=\s*([\d.]+)", out)
    tm1 = re.search(r"TM-score=\s*([\d.]+)\s*\(normalized by length of Structure_1", out)
    tm2 = re.search(r"TM-score=\s*([\d.]+)\s*\(normalized by length of Structure_2", out)
    if not (l1 and l2 and ali and tm1 and tm2): return None
    L1, L2, Lali = int(l1.group(1)), int(l2.group(1)), int(ali.group(1))
    TM1, TM2 = float(tm1.group(1)), float(tm2.group(1))
    cov1, cov2 = Lali / max(L1, 1), Lali / max(L2, 1)
    return {"id1": id1, "id2": id2, "pair_class": pclass, "L1": L1, "L2": L2, "L_ali": Lali,
            "len_ratio": min(L1, L2) / max(L1, L2, 1), "cov_min": min(cov1, cov2), "cov_max": max(cov1, cov2),
            "rmsd": float(ali.group(2)), "seq_id": float(ali.group(3)),
            "TM_1": TM1, "TM_2": TM2, "TM_min": min(TM1, TM2), "TM_max": max(TM1, TM2)}

def roc_auc_pure(y_true: np.ndarray, scores: np.ndarray) -> float:
    pos, neg = scores[y_true == 1], scores[y_true == 0]
    if len(pos) == 0 or len(neg) == 0: return float("nan")
    ranks = rankdata(np.concatenate([pos, neg]))
    u = ranks[:len(pos)].sum() - len(pos) * (len(pos) + 1) / 2.0
    return float(u / (len(pos) * len(neg)))

def pr_auc_pure(y_true: np.ndarray, scores: np.ndarray) -> float:
    if y_true.sum() == 0: return float("nan")
    order = np.argsort(-scores, kind="mergesort")
    y_sorted = y_true[order]
    prec = np.cumsum(y_sorted) / np.arange(1, len(y_sorted) + 1)
    return float(prec[y_sorted == 1].sum() / y_true.sum())

def tpr_at_fpr(y_true: np.ndarray, scores: np.ndarray, target_fpr: float):
    pos, neg = scores[y_true == 1], scores[y_true == 0]
    if len(pos) == 0 or len(neg) == 0: return float("nan"), float("nan"), float("nan")
    thr = float(np.quantile(neg, 1.0 - target_fpr, method="higher"))
    return thr, float(np.mean(neg > thr)), float(np.mean(pos > thr))

def cliffs_delta_fast(x: np.ndarray, y: np.ndarray) -> float:
    if len(x) == 0 or len(y) == 0: return float("nan")
    ranks = rankdata(np.concatenate([x, y]))
    u = ranks[:len(x)].sum() - len(x) * (len(x) + 1) / 2.0
    return float(2.0 * u / (len(x) * len(y)) - 1.0)

def cluster_bootstrap_compare(df_a: pd.DataFrame, df_b: pd.DataFrame, score_col: str, rng: np.random.Generator, n_boot: int = N_BOOT):
    nodes_a = sorted(set(df_a["id1"]).union(set(df_a["id2"])))
    nodes_b = sorted(set(df_b["id1"]).union(set(df_b["id2"])))
    va = df_a[score_col].to_numpy(dtype=np.float64)
    vb = df_b[score_col].to_numpy(dtype=np.float64)
    obs_delta, obs_diff = cliffs_delta_fast(va, vb), float(np.median(va) - np.median(vb))

    na_map = {n: i for i, n in enumerate(nodes_a)}
    nb_map = {n: i for i, n in enumerate(nodes_b)}
    a_i1 = np.array([na_map[x] for x in df_a["id1"]], dtype=np.int32)
    a_i2 = np.array([na_map[x] for x in df_a["id2"]], dtype=np.int32)
    b_i1 = np.array([nb_map[x] for x in df_b["id1"]], dtype=np.int32)
    b_i2 = np.array([nb_map[x] for x in df_b["id2"]], dtype=np.int32)
    na, nb = len(nodes_a), len(nodes_b)

    boot_d, boot_f = [], []
    for _ in range(n_boot):
        ca = np.bincount(rng.integers(0, na, size=na), minlength=na)
        cb = np.bincount(rng.integers(0, nb, size=nb), minlength=nb)
        ea, eb = ca[a_i1] * ca[a_i2], cb[b_i1] * cb[b_i2]
        if ea.sum() == 0 or eb.sum() == 0: continue
        sa, sb = np.repeat(va, ea), np.repeat(vb, eb)
        boot_d.append(cliffs_delta_fast(sa, sb))
        boot_f.append(float(np.median(sa) - np.median(sb)))

    bd, bf = np.asarray(boot_d), np.asarray(boot_f)
    p2 = min(1.0, float(2.0 * min((np.sum(bd <= 0.0) + 1)/(len(bd) + 1), (np.sum(bd >= 0.0) + 1)/(len(bd) + 1))))
    return {"obs_delta": obs_delta, "delta_ci_lo": float(np.quantile(bd, 0.025)), "delta_ci_hi": float(np.quantile(bd, 0.975)),
            "obs_med_diff": obs_diff, "diff_ci_lo": float(np.quantile(bf, 0.025)), "diff_ci_hi": float(np.quantile(bf, 0.975)),
            "boot_p_two_sided": p2, "n_clusters_a": na, "n_clusters_b": nb}

def canon_pair(a: str, b: str):
    return (a, b) if a <= b else (b, a)

def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""): h.update(chunk)
    return h.hexdigest()

def main():
    rng = np.random.default_rng(SEED)
    for d in [OUT_DIR, ALL_PDB_DIR]: d.mkdir(parents=True, exist_ok=True)
    for old_p in ALL_PDB_DIR.glob("*.pdb"): old_p.unlink()

    bdf = pd.read_csv(BENCH_MANIFEST)
    v_mem = pd.read_csv(VIRAL_INV)
    v_mem = v_mem[v_mem["protein_key"].isin(MEM_KEYS)].copy()
    assert len(bdf) > 300 and len(v_mem) == 29

    all_meta, seq_records = {}, []
    for _, r in bdf.iterrows():
        rid, src = r["record_id"], Path(r["pdb_trim"])
        assert src.exists()
        (ALL_PDB_DIR / f"{rid}.pdb").symlink_to(src)
        seq_records.append(SeqRecord(Seq(extract_ca_seq(src)), id=rid, description=""))
        all_meta[rid] = {"role": r["role"], "tier": r["tier"], "topo_class": r["topo_class"],
                         "pos_family": str(r["pos_family"]), "pfam_ids": str(r["pfam_ids"]),
                         "len_trim": int(r["n_res_trim"]), "mean_plddt": float(r["mean_plddt"])}

    for _, r in v_mem.iterrows():
        rid, src = r["short_tag"], Path(r["pdb_trim"])
        assert src.exists()
        (ALL_PDB_DIR / f"{rid}.pdb").symlink_to(src)
        seq_records.append(SeqRecord(Seq(extract_ca_seq(src)), id=rid, description=""))
        all_meta[rid] = {"role": "Viral_Duplornaviricota", "tier": r["protein_key"],
                         "topo_class": classify_viral_topo(r["protein_key"]),
                         "pos_family": r["protein_key"], "pfam_ids": "",
                         "len_trim": int(r["n_res_trim"]), "mean_plddt": float(r["mean_plddt"])}

    assert len(all_meta) == len(bdf) + len(v_mem)
    all_fa = OUT_DIR / "all_414_trimmed.fasta"
    SeqIO.write(seq_records, all_fa, "fasta")
    print(f"[1/5] Unified {len(all_meta)} unique structures ({len(bdf)} same-source AFDB + {len(v_mem)} viral membrane/fusion).")

    us_tasks = []
    tier_neg_specs = [
        ("NonViral_1TM_Bitopic",  "NonViral_1TM_Bitopic",  "NEG_1TM_vs_1TM", 2400),
        ("NonViral_2TM",          "NonViral_2TM",          "NEG_2TM_vs_2TM", 2400),
        ("NonViral_Polytopic4TM", "NonViral_Polytopic4TM", "NEG_4TM_vs_4TM", 2400),
        ("NonViral_Soluble_0TM",  "NonViral_Soluble_0TM",  "NEG_0TM_vs_0TM", 2400),
        ("NonViral_1TM_Bitopic",  "NonViral_Polytopic4TM", "NEG_1TM_vs_4TM", 2000),
    ]
    for t1, t2, pcls, max_n in tier_neg_specs:
        l1, l2 = bdf[bdf["tier"] == t1]["record_id"].tolist(), bdf[bdf["tier"] == t2]["record_id"].tolist()
        cands = ([(l1[i], l1[j]) for i in range(len(l1)) for j in range(i+1, len(l1)) if not shared_pfam(all_meta[l1[i]]["pfam_ids"], all_meta[l1[j]]["pfam_ids"])]
                 if t1 == t2 else [(a, b) for a in l1 for b in l2 if not shared_pfam(all_meta[a]["pfam_ids"], all_meta[b]["pfam_ids"])])
        if len(cands) > max_n:
            cands = [cands[k] for k in rng.choice(len(cands), size=max_n, replace=False)]
        us_tasks.extend([(a, ALL_PDB_DIR / f"{a}.pdb", b, ALL_PDB_DIR / f"{b}.pdb", pcls) for a, b in cands])

    for fam, sub in bdf[bdf["role"] == "Known_Homolog_Positive"].groupby("pos_family"):
        ids, topo = sub["record_id"].tolist(), sub["topo_class"].iloc[0]
        pcls = f"POS_{topo}__{fam}"
        us_tasks.extend([(ids[i], ALL_PDB_DIR / f"{ids[i]}.pdb", ids[j], ALL_PDB_DIR / f"{ids[j]}.pdb", pcls)
                         for i in range(len(ids)) for j in range(i+1, len(ids))])

    vp = pd.read_csv(VIRAL_PAIRS)
    v_cross = vp[(vp["cross_prok_euk"] == 1) & vp["protein_key1"].isin(MEM_KEYS) & vp["protein_key2"].isin(MEM_KEYS)]
    for _, r in v_cross.iterrows():
        us_tasks.append((r["id1"], ALL_PDB_DIR / f"{r['id1']}.pdb", r["id2"], ALL_PDB_DIR / f"{r['id2']}.pdb", "VIRAL_Cross_ProkEuk"))

    v1tm_ids = [rid for rid, m in all_meta.items() if m["topo_class"] == "Viral_1TM"]
    nv1tm_ids = bdf[bdf["tier"] == "NonViral_1TM_Bitopic"]["record_id"].tolist()
    us_tasks.extend([(a, ALL_PDB_DIR / f"{a}.pdb", b, ALL_PDB_DIR / f"{b}.pdb", "VIRAL1TM_vs_AFDB1TM") for a in v1tm_ids for b in nv1tm_ids])

    v2tm_ids = [rid for rid, m in all_meta.items() if m["topo_class"] == "Viral_2TM"]
    nv2tm_ids = bdf[bdf["tier"] == "NonViral_2TM"]["record_id"].tolist()
    us_tasks.extend([(a, ALL_PDB_DIR / f"{a}.pdb", b, ALL_PDB_DIR / f"{b}.pdb", "VIRAL2TM_vs_AFDB2TM") for a in v2tm_ids for b in nv2tm_ids])

    print(f"[2/5] Running US-align on {len(us_tasks)} stratified pairs (32 CPU workers)...")
    us_rows = []
    with ProcessPoolExecutor(max_workers=32) as ex:
        for f in as_completed([ex.submit(run_usalign_pair, t) for t in us_tasks]):
            res = f.result()
            if res: us_rows.append(res)
    us_df = pd.DataFrame(us_rows)
    assert len(us_df) > 0

    print("[3/5] Running Engine 2: Foldseek (--exhaustive-search 1 -e 1000) all-vs-all on 414 structures...")
    fs_out, fs_tmp = OUT_DIR / "V2_03_foldseek_414_exhaustive.tsv", OUT_DIR / "tmp_foldseek"
    subprocess.run(["foldseek", "easy-search", str(ALL_PDB_DIR), str(ALL_PDB_DIR), str(fs_out), str(fs_tmp),
                    "--exhaustive-search", "1", "-e", "1000", "--threads", "32",
                    "--format-output", "query,target,alntmscore,qtmscore,ttmscore,rmsd,alnlen,evalue,bits", "-v", "0"], check=True)
    fs_raw = pd.read_csv(fs_out, sep="\t", names=["q","t","alntm","qtm","ttm","rmsd","alnlen","evalue","bits"])
    fs_raw["q"] = fs_raw["q"].str.replace(r"\.pdb$", "", regex=True)
    fs_raw["t"] = fs_raw["t"].str.replace(r"\.pdb$", "", regex=True)
    fs_raw = fs_raw[fs_raw["q"] != fs_raw["t"]]
    fs_map = {}
    for row in fs_raw.itertuples(index=False):
        cp = canon_pair(row.q, row.t)
        prev = fs_map.get(cp)
        if (prev is None) or (float(row.bits) > prev[0]):
            fs_map[cp] = (float(row.bits), float(row.alntm), min(float(row.qtm), float(row.ttm)), float(row.evalue))

    print("[4/5] Running Engine 3: MMseqs2 sequence baseline (easy-search -s 7.5 -e 1000)...")
    mm_out, mm_tmp = OUT_DIR / "V2_03_mmseqs_414_seq.tsv", OUT_DIR / "tmp_mmseqs"
    subprocess.run([MMSEQS_BIN, "easy-search", str(all_fa), str(all_fa), str(mm_out), str(mm_tmp),
                    "-s", "7.5", "-e", "1000", "--threads", "32",
                    "--format-output", "query,target,pident,alnlen,evalue,bits", "-v", "0"], check=True)
    shutil.rmtree(mm_tmp, ignore_errors=True)
    mm_raw = pd.read_csv(mm_out, sep="\t", names=["q","t","pident","alnlen","evalue","bits"]) if mm_out.stat().st_size > 0 else pd.DataFrame(columns=["q","t","pident","alnlen","evalue","bits"])
    mm_raw = mm_raw[mm_raw["q"] != mm_raw["t"]]
    mm_map = {}
    for row in mm_raw.itertuples(index=False):
        cp = canon_pair(row.q, row.t)
        prev = mm_map.get(cp)
        if (prev is None) or (float(row.bits) > prev[0]):
            mm_map[cp] = (float(row.bits), float(row.evalue), float(row.pident))

    fs_vals = [fs_map.get(canon_pair(a, b), (0.0, 0.0, 0.0, 1000.0)) for a, b in zip(us_df["id1"], us_df["id2"])]
    mm_vals = [mm_map.get(canon_pair(a, b), (0.0, 1000.0, 0.0)) for a, b in zip(us_df["id1"], us_df["id2"])]
    us_df["fs_bits"], us_df["fs_alntm"], us_df["fs_tm_min"], us_df["fs_evalue"] = zip(*fs_vals)
    us_df["mm_bits"], us_df["mm_evalue"], us_df["mm_pident"] = zip(*mm_vals)
    us_df["topo1"] = us_df["id1"].map(lambda x: all_meta[x]["topo_class"])
    us_df["topo2"] = us_df["id2"].map(lambda x: all_meta[x]["topo_class"])
    full_csv = OUT_DIR / "V2_03_all_pairs_3engines.csv"
    us_df.to_csv(full_csv, index=False)

    print("\n================ [A] SAME-SOURCE AFDB 4-TIER NULL DISTRIBUTIONS ================")
    null_classes = ["NEG_0TM_vs_0TM","NEG_4TM_vs_4TM","NEG_2TM_vs_2TM","NEG_1TM_vs_1TM","NEG_1TM_vs_4TM",
                    "VIRAL1TM_vs_AFDB1TM","VIRAL2TM_vs_AFDB2TM","VIRAL_Cross_ProkEuk"]
    null_rows = []
    for nc in null_classes:
        s = us_df[us_df["pair_class"] == nc]
        if len(s) == 0: continue
        null_rows.append({
            "pair_class": nc, "n_pairs": len(s),
            "TM_min_med": s["TM_min"].median(), "TM_min_p95": s["TM_min"].quantile(0.95),
            "TM_min_p99": s["TM_min"].quantile(0.99), "TM_min_max": s["TM_min"].max(),
            "TM_max_p95": s["TM_max"].quantile(0.95), "TM_max_p99": s["TM_max"].quantile(0.99),
            "TM_max_max": s["TM_max"].max(), "fs_bits_p95": s["fs_bits"].quantile(0.95),
            "fs_bits_p99": s["fs_bits"].quantile(0.99), "fs_alntm_p95": s["fs_alntm"].quantile(0.95),
        })
    null_tbl = pd.DataFrame(null_rows)
    null_tbl.to_csv(OUT_DIR / "V2_03_4tier_null_quantiles.csv", index=False)
    print(null_tbl.to_string(index=False, float_format=lambda x: f"{x:.3f}"))

    print("\n================ [B] TWILIGHT-ZONE BENCHMARK: ROC-AUC, PR-AUC & RECALL AT FPR=5%/1% ================")
    cal_rows = []
    for st_name, neg_cls, pos_prefix in [("1-TM","NEG_1TM_vs_1TM","POS_1-TM__"),("2-TM","NEG_2TM_vs_2TM","POS_2-TM__"),("Polytopic","NEG_4TM_vs_4TM","POS_Polytopic__")]:
        neg_s, pos_s = us_df[us_df["pair_class"] == neg_cls], us_df[us_df["pair_class"].str.startswith(pos_prefix)]
        if len(pos_s) == 0 or len(neg_s) == 0: continue
        comb = pd.concat([pos_s, neg_s], ignore_index=True)
        y = np.concatenate([np.ones(len(pos_s), dtype=np.int32), np.zeros(len(neg_s), dtype=np.int32)])
        for eng_label, col in [("USalign_TM_min","TM_min"),("USalign_TM_max","TM_max"),("Foldseek_bits","fs_bits"),("Foldseek_alntm","fs_alntm"),("MMseqs2_bits","mm_bits"),("Length_ratio","len_ratio")]:
            sc = comb[col].to_numpy(dtype=np.float64)
            t5, f5, r5 = tpr_at_fpr(y, sc, 0.05)
            t1, f1, r1 = tpr_at_fpr(y, sc, 0.01)
            cal_rows.append({"stratum": st_name, "n_pos": len(pos_s), "n_neg": len(neg_s), "engine": eng_label,
                             "AUROC": roc_auc_pure(y, sc), "AUPRC": pr_auc_pure(y, sc),
                             "thr_FPR5": t5, "actual_FPR5": f5, "TPR_at_FPR5": r5,
                             "thr_FPR1": t1, "actual_FPR1": f1, "TPR_at_FPR1": r1})
    cal_df = pd.DataFrame(cal_rows)
    cal_df.to_csv(OUT_DIR / "V2_03_calibrated_thresholds.csv", index=False)
    print(cal_df.to_string(index=False, float_format=lambda x: f"{x:.3f}"))

    print("\n================ [C] CLUSTER-BOOTSTRAP (2000 reps, TWO-SIDED) — NO PSEUDOREPLICATION ================")
    boot_specs = [
        ("1TM_vs_4TM_NullShift (TM_min)",   "NEG_1TM_vs_1TM",      "NEG_4TM_vs_4TM", "TM_min"),
        ("1TM_vs_0TM_NullShift (TM_min)",   "NEG_1TM_vs_1TM",      "NEG_0TM_vs_0TM", "TM_min"),
        ("1TM_vs_CrossTopo4TM (TM_min)",    "NEG_1TM_vs_1TM",      "NEG_1TM_vs_4TM", "TM_min"),
        ("Viral1TM_vs_AFDB1TM (TM_min)",    "VIRAL1TM_vs_AFDB1TM", "NEG_1TM_vs_1TM", "TM_min"),
        ("Viral2TM_vs_AFDB2TM (TM_min)",    "VIRAL2TM_vs_AFDB2TM", "NEG_2TM_vs_2TM", "TM_min"),
        ("ViralCross_vs_AFDB1TM (TM_min)",  "VIRAL_Cross_ProkEuk", "NEG_1TM_vs_1TM", "TM_min"),
        ("ViralCross_vs_AFDB4TM (TM_min)",  "VIRAL_Cross_ProkEuk", "NEG_4TM_vs_4TM", "TM_min"),
        ("ViralCross_vs_AFDB1TM (fs_bits)", "VIRAL_Cross_ProkEuk", "NEG_1TM_vs_1TM", "fs_bits"),
    ]
    boot_rows = []
    for label, ca, cb, col in boot_specs:
        da, db = us_df[us_df["pair_class"] == ca], us_df[us_df["pair_class"] == cb]
        if len(da) == 0 or len(db) == 0: continue
        boot_rows.append({"comparison": label, **cluster_bootstrap_compare(da, db, col, rng, n_boot=N_BOOT)})
    boot_df = pd.DataFrame(boot_rows)
    boot_df.to_csv(OUT_DIR / "V2_03_cluster_bootstrap_tests.csv", index=False)
    print(boot_df[["comparison","obs_delta","delta_ci_lo","delta_ci_hi","obs_med_diff","boot_p_two_sided"]].to_string(index=False, float_format=lambda x: f"{x:.4f}"))

    vc = us_df[us_df["pair_class"] == "VIRAL_Cross_ProkEuk"]
    nv1 = us_df[us_df["pair_class"] == "NEG_1TM_vs_1TM"]["TM_min"].to_numpy()
    nv4 = us_df[us_df["pair_class"] == "NEG_4TM_vs_4TM"]["TM_min"].to_numpy()
    top_row = vc.sort_values("TM_min", ascending=False).iloc[0]
    top_tm, n_vc = float(top_row["TM_min"]), len(vc)
    max1 = np.array([rng.choice(nv1, size=n_vc, replace=True).max() for _ in range(N_MAXSTAT_REPS)])
    max4 = np.array([rng.choice(nv4, size=n_vc, replace=True).max() for _ in range(N_MAXSTAT_REPS)])
    print("\n================ [D] FAMILY-WISE MAX-STATISTIC TEST FOR TOP VIRAL CROSS-PROK/EUK HIT ================")
    print(f"Top Viral Cross-Prok/Euk hit: {top_row['id1']} vs {top_row['id2']} | TM_min={top_tm:.4f} (TM_max={top_row['TM_max']:.4f}, cov_min={top_row['cov_min']:.3f}, fs_bits={top_row['fs_bits']:.1f}, mm_bits={top_row['mm_bits']:.1f})")
    print(f"vs {n_vc}-pair max in Same-Source AFDB 1-TM Null : median_max={np.median(max1):.4f} | 95th_max={np.quantile(max1,0.95):.4f} | FWER_P={(np.sum(max1>=top_tm)+1)/(N_MAXSTAT_REPS+1):.4f}")
    print(f"vs {n_vc}-pair max in Same-Source AFDB 4-TM Null : median_max={np.median(max4):.4f} | 95th_max={np.quantile(max4,0.95):.4f} | FWER_P={(np.sum(max4>=top_tm)+1)/(N_MAXSTAT_REPS+1):.4f}")

    with (OUT_DIR / "V2_03_SHA256.tsv").open("w", encoding="utf-8") as fh:
        for p in sorted([full_csv, OUT_DIR/"V2_03_4tier_null_quantiles.csv", OUT_DIR/"V2_03_calibrated_thresholds.csv", OUT_DIR/"V2_03_cluster_bootstrap_tests.csv"]):
            fh.write(f"{sha256_file(p)}\t{p.relative_to(NEW_ROOT)}\n")
    print(f"\nSaved all V2.03 outputs & SHA-256 to: {OUT_DIR}")

if __name__ == "__main__":
    main()
