#!/usr/bin/env python3
"""
V2_03c_clan_clean_and_expand_benchmark.py
Phase v2-2 (V2.03c): Pfam Clan + InterPro 零泄漏清洗 + 原核/非人扩充 + 1-TM 阳性家族扩充（分层 Helical vs Globular）
                      + 严格按家族隔离 Train/Test 切分 + Macro 家族等权召回率 + Full vs Trim 裁剪敏感性

直接回应 Checkpoint 1 外部专家与 V2.03b 红队排查发现：
1. 彻底清除 NEG_4TM_vs_4TM (CL0197 Claudin/PMP22) 与 NEG_1TM_vs_1TM (CL0011 Ig / CL0001 EGF) 的 Clan/超家族泄漏。
2. 增量扩充非人/原核（Bacteria + Archaea）非病毒 Swiss-Prot AFDB 结构（每层 +50），打破仅限人类蛋白的物种偏倚。
3. 扩充 5 个独立 1-TM 阳性 Pfam 家族，并按生物学架构明确分层：
   - 1TM_Helical（短螺旋型）: CytB5 (PF00173), Synaptobrevin (PF00957), Syntaxin (PF00804), Sec61_beta (PF03911), Peptidase_S24S26 (PF00717)
   - 1TM_Globular（球状胞外域+1TM）: IgV-set (PF07686), FN3 (PF00041)
4. 全量执行严格零泄漏过滤（剔除共享任何 Pfam ID / Pfam Clan / InterPro ID 的阴性对），并透明报告 mm_bits >= 30 的残留比例。
5. 严格按家族/蛋白节点隔离 50/50 Train/Test 切分（seed=42）：只在 Train 校准 FPR=5%/1% 阈值，在 Test 报告实际 FPR、Micro-TPR 与 Macro（家族等权）TPR。
6. 补充 full（未裁剪）vs trim_plddt50（裁剪）配对敏感性检验、2,000 次整簇自助法双侧检验与 190 对病毒 max-stat FWER 检验。
"""

import gzip
import hashlib
import json
import re
import shutil
import subprocess
import time
import urllib.parse
import urllib.request
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import pandas as pd
from Bio import SeqIO
from Bio.PDB import MMCIFParser, PDBIO
from Bio.Seq import Seq
from Bio.SeqRecord import SeqRecord
from scipy.stats import rankdata

NEW_ROOT = Path("/data/em_bioinfo/duplornaviricota_cross_order")
V2_02_DIR = NEW_ROOT / "v2_01_benchmark_sets"
V2_02_MAN = V2_02_DIR / "V2_02_master_benchmark_manifest.csv"
CIF_DIR = V2_02_DIR / "raw_afdb_cifs"
PDB_FULL_DIR = V2_02_DIR / "pdb_full"
PDB_TRIM_DIR = V2_02_DIR / "pdb_trim_plddt50"
CLAN_GZ = V2_02_DIR / "Pfam-A.clans.tsv.gz"

VIRAL_INV = NEW_ROOT / "03_struct_evo/pilot_clean/P3_02_clean_structures_inventory.csv"
VIRAL_PAIRS = NEW_ROOT / "03_struct_evo/pilot_clean/P3_02_usalign_clean_pairs.csv"

OUT_DIR = NEW_ROOT / "v2_02_benchmark_eval/clan_clean"
ALL_TRIM_DIR = OUT_DIR / "all_trim_pdbs_sym"
ALL_FULL_DIR = OUT_DIR / "all_full_pdbs_sym"

MMSEQS_BIN = shutil.which("mmseqs") or "/data/em_bioinfo/struct_evo_env/localcolabfold/colabfold-conda/bin/mmseqs"
SEED = 42
N_BOOT = 2000
N_MAXSTAT_REPS = 5000
PROK_ADD_PER_TIER = 50

AA3_TO_1 = {
    "ALA": "A", "ARG": "R", "ASN": "N", "ASP": "D", "CYS": "C",
    "GLN": "Q", "GLU": "E", "GLY": "G", "HIS": "H", "ILE": "I",
    "LEU": "L", "LYS": "K", "MET": "M", "PHE": "F", "PRO": "P",
    "SER": "S", "THR": "T", "TRP": "W", "TYR": "Y", "VAL": "V",
}
MEM_KEYS = ["P6_Fus", "P9_Env", "P10_Holin", "P12_Chap", "NSP4", "NS3_Virop", "FAST_Fus"]

# 原核（Bacteria taxid:2 / Archaea taxid:2157）增量非病毒对照
PROK_NONVIRAL_TIERS = [
    ("NonViral_1TM_Bitopic",  "reviewed:true AND (ft_transmem:*) AND (taxonomy_id:2 OR taxonomy_id:2157) AND (length:[45 TO 250])", 1, 1),
    ("NonViral_2TM",          "reviewed:true AND (ft_transmem:*) AND (taxonomy_id:2 OR taxonomy_id:2157) AND (length:[50 TO 250])", 2, 2),
    ("NonViral_Polytopic4TM", "reviewed:true AND (ft_transmem:*) AND (taxonomy_id:2 OR taxonomy_id:2157) AND (length:[80 TO 250])", 4, 12),
    ("NonViral_Soluble_0TM",  "reviewed:true AND NOT (ft_transmem:*) AND NOT (keyword:KW-0472) AND (taxonomy_id:2 OR taxonomy_id:2157) AND (length:[45 TO 250])", 0, 0),
]

# 新增 5 个独立 1-TM 阳性家族（明确区分 Helical 短螺旋 vs Globular 球状胞外域+1TM）
NEW_1TM_POSITIVE_FAMS = [
    ("POS_1TM_Syntaxin",     "1-TM", "1TM_Helical",  "reviewed:true AND (xref:pfam-PF00804) AND (ft_transmem:*) AND (length:[80 TO 250])", 1, 1, 20),
    ("POS_1TM_Sec61beta",    "1-TM", "1TM_Helical",  "reviewed:true AND (xref:pfam-PF03911) AND (ft_transmem:*) AND (length:[60 TO 160])", 1, 1, 20),
    ("POS_1TM_PeptS24S26",   "1-TM", "1TM_Helical",  "reviewed:true AND (xref:pfam-PF00717) AND (ft_transmem:*) AND (length:[100 TO 250])", 1, 1, 20),
    ("POS_1TM_IgVset",       "1-TM", "1TM_Globular", "reviewed:true AND (xref:pfam-PF07686) AND (ft_transmem:*) AND (length:[120 TO 250])", 1, 1, 25),
    ("POS_1TM_FN3",          "1-TM", "1TM_Globular", "reviewed:true AND (xref:pfam-PF00041) AND (ft_transmem:*) AND (length:[120 TO 250])", 1, 1, 25),
]


def http_get_json(url: str, retries: int = 3):
    for attempt in range(1, retries + 1):
        try:
            time.sleep(0.2)
            req = urllib.request.Request(url, headers={"User-Agent": "duplornaviricota_v2_03c/1.0"})
            with urllib.request.urlopen(req, timeout=45) as resp:
                return json.loads(resp.read().decode("utf-8"))
        except Exception:
            time.sleep(1.2 * attempt)
    return None


def load_pfam_clan_map() -> dict:
    """下载官方 Pfam-A.clans.tsv.gz（带优雅回退：失败则返回空字典并仅靠 InterPro 清洗）"""
    if not (CLAN_GZ.exists() and CLAN_GZ.stat().st_size > 10000):
        url = "https://ftp.ebi.ac.uk/pub/databases/Pfam/current_release/Pfam-A.clans.tsv.gz"
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "duplornaviricota_v2_03c/1.0"})
            with urllib.request.urlopen(req, timeout=60) as resp:
                CLAN_GZ.write_bytes(resp.read())
            print(f"[CLAN] Downloaded official Pfam-A.clans.tsv.gz ({CLAN_GZ.stat().st_size // 1024} KB).")
        except Exception as exc:
            print(f"[WARN] Could not download Pfam-A.clans.tsv.gz ({exc}); falling back to UniProt InterPro + Pfam only.")
            return {}
    cmap = {}
    with gzip.open(CLAN_GZ, "rt", encoding="utf-8", errors="ignore") as fh:
        for line in fh:
            parts = line.rstrip("\n").split("\t")
            if len(parts) >= 2 and parts[0].startswith("PF") and parts[1].startswith("CL"):
                cmap[parts[0]] = parts[1]
    print(f"[CLAN] Loaded {len(cmap)} Pfam -> Clan mappings from {CLAN_GZ.name}.")
    return cmap


def backfill_interpro_batch(accs: list) -> dict:
    """通过 UniProt REST 批量回填 xref_interpro 与最新 xref_pfam（每批 50 个 accession）"""
    ipr_map = {}
    pfam_map = {}
    batch = 50
    for i in range(0, len(accs), batch):
        sub = accs[i:i + batch]
        q = " OR ".join(f"accession:{a}" for a in sub)
        url = "https://rest.uniprot.org/uniprotkb/search?" + urllib.parse.urlencode({
            "query": q, "format": "json", "size": str(batch),
            "fields": "accession,xref_interpro,xref_pfam"
        })
        js = http_get_json(url, retries=3)
        if not js:
            continue
        for r in js.get("results", []):
            a = r.get("primaryAccession")
            iprs, pfs = set(), set()
            for x in r.get("uniProtKBCrossReferences", []):
                db = x.get("database")
                if db == "InterPro":
                    iprs.add(x.get("id", ""))
                elif db == "Pfam":
                    pfs.add(x.get("id", ""))
            ipr_map[a] = ";".join(sorted(x for x in iprs if x))
            pfam_map[a] = ";".join(sorted(x for x in pfs if x))
    return ipr_map, pfam_map


def query_uniprot_tm_filtered(query: str, min_tm: int, max_tm: int, max_fetch: int = 500) -> list:
    url = "https://rest.uniprot.org/uniprotkb/search?" + urllib.parse.urlencode({
        "query": query, "format": "json", "size": str(min(max_fetch, 500)),
        "fields": "accession,id,organism_name,length,ft_transmem,sequence,xref_pfam,xref_interpro"
    })
    js = http_get_json(url)
    if not js:
        return []
    out = []
    for r in js.get("results", []):
        tm_feats = [f for f in r.get("features", []) if f.get("type") == "Transmembrane"]
        n_tm = len(tm_feats)
        if not (min_tm <= n_tm <= max_tm):
            continue
        seq = r.get("sequence", {}).get("value", "")
        if len(seq) < 40 or ("X" in seq):
            continue
        tm_aa = 0
        for f in tm_feats:
            loc = f.get("location", {})
            st, en = loc.get("start", {}).get("value"), loc.get("end", {}).get("value")
            if isinstance(st, int) and isinstance(en, int) and en >= st:
                tm_aa += (en - st + 1)
        pfs, iprs = set(), set()
        for x in r.get("uniProtKBCrossReferences", []):
            if x.get("database") == "Pfam":
                pfs.add(x.get("id", ""))
            elif x.get("database") == "InterPro":
                iprs.add(x.get("id", ""))
        out.append({
            "uniprot_acc": r.get("primaryAccession"),
            "entry_name": r.get("uniProtkbId", ""),
            "organism": r.get("organism", {}).get("scientificName", ""),
            "seq": seq,
            "seq_len": len(seq),
            "n_tm_uniprot": n_tm,
            "tm_aa_frac_uniprot": round(tm_aa / max(len(seq), 1), 4),
            "pfam_ids": ";".join(sorted(x for x in pfs if x)),
            "interpro_ids": ";".join(sorted(x for x in iprs if x)),
        })
    return out


def cluster_mmseqs_30(records_list: list, tag: str) -> list:
    if len(records_list) <= 1:
        return records_list
    tmp = OUT_DIR / f"tmp_clu30_{tag}"
    tmp.mkdir(parents=True, exist_ok=True)
    in_fa = tmp / "in.fasta"
    SeqIO.write([SeqRecord(Seq(r["seq"]), id=r["uniprot_acc"], description="") for r in records_list], in_fa, "fasta")
    prefix, work = tmp / "clu", tmp / "w"
    res = subprocess.run([
        MMSEQS_BIN, "easy-cluster", str(in_fa), str(prefix), str(work),
        "--min-seq-id", "0.30", "-c", "0.60", "--cov-mode", "0", "--threads", "16", "-v", "0"
    ], stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    rep_fa = Path(f"{prefix}_rep_seq.fasta")
    if res.returncode == 0 and rep_fa.exists():
        keep_ids = {r.id for r in SeqIO.parse(rep_fa, "fasta")}
        shutil.rmtree(tmp, ignore_errors=True)
        return [r for r in records_list if r["uniprot_acc"] in keep_ids]
    shutil.rmtree(tmp, ignore_errors=True)
    return records_list


def fetch_afdb_and_prep(row: dict):
    acc, tier = row["uniprot_acc"], row["tier"]
    rec_id = f"{tier}__{acc}"
    cif_p = CIF_DIR / f"AF-{acc}.cif"
    pdb_f = PDB_FULL_DIR / f"{rec_id}.pdb"
    pdb_t = PDB_TRIM_DIR / f"{rec_id}.pdb"
    if not (cif_p.exists() and cif_p.stat().st_size > 500):
        af_js = http_get_json(f"https://alphafold.ebi.ac.uk/api/prediction/{acc}", retries=2)
        if not (isinstance(af_js, list) and af_js and af_js[0].get("cifUrl")):
            return None
        try:
            req = urllib.request.Request(af_js[0]["cifUrl"], headers={"User-Agent": "duplornaviricota_v2_03c/1.0"})
            with urllib.request.urlopen(req, timeout=30) as resp:
                cif_p.write_bytes(resp.read())
        except Exception:
            return None
    try:
        struct = MMCIFParser(QUIET=True).get_structure(acc, str(cif_p))
        model = next(struct.get_models())
        ch = next(model.get_chains())
        res_list = [r for r in ch if r.id[0] == " " and "CA" in r]
        if len(res_list) < 40:
            return None
        plddts = np.array([float(r["CA"].get_bfactor()) for r in res_list], dtype=np.float64)
        if plddts.max() <= 1.05:
            plddts *= 100.0
        good = np.where(plddts >= 50.0)[0]
        if len(good) >= 35:
            lo, hi = int(good[0]), int(good[-1])
            keep_ids, n_trim = {res_list[i].id for i in range(lo, hi + 1)}, hi - lo + 1
        else:
            keep_ids, n_trim = {r.id for r in res_list}, len(res_list)

        class Sel:
            def __init__(self, allowed): self.allowed = allowed
            def accept_model(self, m): return m.id == model.id
            def accept_chain(self, c): return c.id == ch.id
            def accept_residue(self, r):
                if r.id[0] != " " or "CA" not in r: return False
                return True if self.allowed is None else (r.id in self.allowed)
            def accept_atom(self, a): return True

        io = PDBIO()
        io.set_structure(struct)
        if not pdb_f.exists():
            io.save(str(pdb_f), Sel(None))
        if not pdb_t.exists():
            io.save(str(pdb_t), Sel(keep_ids))

        out = dict(row)
        out.pop("seq", None)
        out.update({
            "record_id": rec_id,
            "n_res_full": len(res_list),
            "n_res_trim": n_trim,
            "trim_frac": round(1.0 - n_trim / len(res_list), 4),
            "mean_plddt": round(float(plddts.mean()), 2),
            "frac_plddt_lt50": round(float((plddts < 50.0).mean()), 4),
            "frac_plddt_ge70": round(float((plddts >= 70.0).mean()), 4),
            "pdb_full": str(pdb_f),
            "pdb_trim": str(pdb_t),
        })
        return out
    except Exception:
        return None


def map_clans(pfam_str: str, clan_map: dict) -> str:
    if not pfam_str or pfam_str == "nan":
        return ""
    clans = {clan_map[p] for p in str(pfam_str).split(";") if p in clan_map}
    return ";".join(sorted(clans))


def has_any_overlap(s1: str, s2: str) -> bool:
    if not s1 or not s2 or s1 == "nan" or s2 == "nan":
        return False
    a = {x for x in str(s1).split(";") if x}
    b = {x for x in str(s2).split(";") if x}
    return bool(a & b)


def is_leaked_pair(m1: dict, m2: dict) -> bool:
    if has_any_overlap(m1["pfam_ids"], m2["pfam_ids"]):
        return True
    if has_any_overlap(m1["pfam_clans"], m2["pfam_clans"]):
        return True
    if has_any_overlap(m1["interpro_ids"], m2["interpro_ids"]):
        return True
    return False


def extract_ca_seq(pdb_path: Path) -> str:
    aa, seen = [], set()
    for line in pdb_path.read_text(encoding="utf-8", errors="ignore").splitlines():
        if line.startswith("ATOM") and line[12:16].strip() == "CA":
            key = (line[21], line[22:27])
            if key not in seen:
                seen.add(key)
                aa.append(AA3_TO_1.get(line[17:20].strip().upper(), "X"))
    return "".join(aa)


def run_usalign_pair(args):
    id1, p1, id2, p2, pclass, mode = args
    res = subprocess.run(["USalign", str(p1), str(p2)], stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    if res.returncode != 0:
        return None
    out = res.stdout
    l1 = re.search(r"Length of Structure_1:\s+(\d+)", out)
    l2 = re.search(r"Length of Structure_2:\s+(\d+)", out)
    ali = re.search(r"Aligned length=\s*(\d+),\s*RMSD=\s*([\d.]+),\s*Seq_ID=n_identical/n_aligned=\s*([\d.]+)", out)
    tm1 = re.search(r"TM-score=\s*([\d.]+)\s*\(normalized by length of Structure_1", out)
    tm2 = re.search(r"TM-score=\s*([\d.]+)\s*\(normalized by length of Structure_2", out)
    if not (l1 and l2 and ali and tm1 and tm2):
        return None
    L1, L2, Lali = int(l1.group(1)), int(l2.group(1)), int(ali.group(1))
    TM1, TM2 = float(tm1.group(1)), float(tm2.group(1))
    cov1, cov2 = Lali / max(L1, 1), Lali / max(L2, 1)
    return {
        "id1": id1, "id2": id2, "pair_class": pclass, "mode": mode,
        "L1": L1, "L2": L2, "L_ali": Lali,
        "len_ratio": min(L1, L2) / max(L1, L2, 1),
        "cov_min": min(cov1, cov2), "cov_max": max(cov1, cov2),
        "rmsd": float(ali.group(2)), "seq_id": float(ali.group(3)),
        "TM_1": TM1, "TM_2": TM2, "TM_min": min(TM1, TM2), "TM_max": max(TM1, TM2),
    }


def roc_auc_pure(y_true: np.ndarray, scores: np.ndarray) -> float:
    pos, neg = scores[y_true == 1], scores[y_true == 0]
    if len(pos) == 0 or len(neg) == 0:
        return float("nan")
    ranks = rankdata(np.concatenate([pos, neg]))
    u = ranks[:len(pos)].sum() - len(pos) * (len(pos) + 1) / 2.0
    return float(u / (len(pos) * len(neg)))


def pr_auc_pure(y_true: np.ndarray, scores: np.ndarray) -> float:
    if y_true.sum() == 0:
        return float("nan")
    order = np.argsort(-scores, kind="mergesort")
    y_sorted = y_true[order]
    prec = np.cumsum(y_sorted) / np.arange(1, len(y_sorted) + 1)
    return float(prec[y_sorted == 1].sum() / y_true.sum())


def cliffs_delta_fast(x: np.ndarray, y: np.ndarray) -> float:
    if len(x) == 0 or len(y) == 0:
        return float("nan")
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
        if ea.sum() == 0 or eb.sum() == 0:
            continue
        sa, sb = np.repeat(va, ea), np.repeat(vb, eb)
        boot_d.append(cliffs_delta_fast(sa, sb))
        boot_f.append(float(np.median(sa) - np.median(sb)))

    bd, bf = np.asarray(boot_d), np.asarray(boot_f)
    p2 = min(1.0, float(2.0 * min((np.sum(bd <= 0.0) + 1) / (len(bd) + 1), (np.sum(bd >= 0.0) + 1) / (len(bd) + 1))))
    return {
        "obs_delta": obs_delta, "delta_ci_lo": float(np.quantile(bd, 0.025)), "delta_ci_hi": float(np.quantile(bd, 0.975)),
        "obs_med_diff": obs_diff, "diff_ci_lo": float(np.quantile(bf, 0.025)), "diff_ci_hi": float(np.quantile(bf, 0.975)),
        "boot_p_two_sided": p2, "n_clusters_a": na, "n_clusters_b": nb,
    }


def canon_pair(a: str, b: str):
    return (a, b) if a <= b else (b, a)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def main():
    rng = np.random.default_rng(SEED)
    for d in [OUT_DIR, ALL_TRIM_DIR, ALL_FULL_DIR]:
        d.mkdir(parents=True, exist_ok=True)
    for p in list(ALL_TRIM_DIR.glob("*.pdb")) + list(ALL_FULL_DIR.glob("*.pdb")):
        p.unlink()

    # [1/6] 官方 Pfam Clan 映射 + 既有 385 个结构回填 InterPro
    print("[1/6] Loading official Pfam Clan mapping & backfilling InterPro annotations...")
    clan_map = load_pfam_clan_map()
    base_df = pd.read_csv(V2_02_MAN)
    ipr_map, pfam_map = backfill_interpro_batch(base_df["uniprot_acc"].tolist())
    base_df["interpro_ids"] = base_df["uniprot_acc"].map(lambda a: ipr_map.get(a, ""))
    base_df["pfam_ids"] = [pfam_map.get(a) or str(old) for a, old in zip(base_df["uniprot_acc"], base_df["pfam_ids"])]
    base_df["pfam_clans"] = base_df["pfam_ids"].map(lambda x: map_clans(x, clan_map))
    base_df["pos_subarch"] = np.where(
        base_df["role"] == "Known_Homolog_Positive",
        np.where(base_df["topo_class"] == "1-TM", "1TM_Helical", base_df["topo_class"]),
        "NONE"
    )
    base_df["domain_origin"] = "V2_02_SwissProt"
    seen_acc = set(base_df["uniprot_acc"].tolist())

    # [2/6] 增量拉取原核非病毒对照 + 5 个新增独立 1-TM 阳性家族（全部重用现有 CIF 缓存）
    print("[2/6] Expanding prokaryotic non-viral controls (+50/tier) & 5 new 1-TM positive families...")
    added = []
    for tier_name, q, min_tm, max_tm in PROK_NONVIRAL_TIERS:
        raw = [r for r in query_uniprot_tm_filtered(q, min_tm, max_tm, 400) if r["uniprot_acc"] not in seen_acc]
        nr30 = cluster_mmseqs_30(raw, f"prok_{tier_name}")
        cands = [{**r, "role": "NonViral_Reference", "tier": tier_name,
                  "topo_class": tier_name.replace("NonViral_", ""), "pos_family": "NONE",
                  "pos_subarch": "NONE", "domain_origin": "Prokaryote_Exp"} for r in nr30[:90]]
        got = []
        with ProcessPoolExecutor(max_workers=12) as ex:
            for res in ex.map(fetch_afdb_and_prep, cands):
                if res and res["uniprot_acc"] not in seen_acc:
                    seen_acc.add(res["uniprot_acc"])
                    res["pfam_clans"] = map_clans(res["pfam_ids"], clan_map)
                    got.append(res)
                if len(got) >= PROK_ADD_PER_TIER:
                    break
        print(f"  [PROK] {tier_name:<24}: added={len(got):2d}/{PROK_ADD_PER_TIER}")
        added.extend(got)

    for fam_name, topo_cls, subarch, q, min_tm, max_tm, target_k in NEW_1TM_POSITIVE_FAMS:
        raw = [r for r in query_uniprot_tm_filtered(q, min_tm, max_tm, 300) if r["uniprot_acc"] not in seen_acc]
        nr30 = cluster_mmseqs_30(raw, fam_name)
        cands = [{**r, "role": "Known_Homolog_Positive", "tier": fam_name,
                  "topo_class": topo_cls, "pos_family": fam_name,
                  "pos_subarch": subarch, "domain_origin": "New_1TM_Pos"} for r in nr30[:45]]
        got = []
        with ProcessPoolExecutor(max_workers=10) as ex:
            for res in ex.map(fetch_afdb_and_prep, cands):
                if res and res["uniprot_acc"] not in seen_acc:
                    seen_acc.add(res["uniprot_acc"])
                    res["pfam_clans"] = map_clans(res["pfam_ids"], clan_map)
                    got.append(res)
                if len(got) >= target_k:
                    break
        print(f"  [POS1TM] {fam_name:<20} ({subarch:<12}): nr30={len(nr30):3d} -> added={len(got):2d}")
        added.extend(got)

    mdf = pd.concat([base_df, pd.DataFrame(added)], ignore_index=True)
    assert mdf["record_id"].nunique() == len(mdf) and mdf["uniprot_acc"].nunique() == len(mdf), "Unique invariant failed!"
    man_csv = OUT_DIR / "V2_03c_master_manifest.csv"
    mdf.to_csv(man_csv, index=False)

    # 汇总 1-TM 阳性家族与总结构
    print("\n--- Expanded Benchmark Inventory ---")
    print(mdf.groupby(["role", "topo_class", "pos_subarch"], as_index=False)["record_id"].count().to_string(index=False))

    # 合并 29 个病毒膜/融合结构
    v_mem = pd.read_csv(VIRAL_INV)
    v_mem = v_mem[v_mem["protein_key"].isin(MEM_KEYS)].copy()
    all_meta, seq_recs = {}, []
    for _, r in mdf.iterrows():
        rid = r["record_id"]
        pt, pf = Path(r["pdb_trim"]), Path(r["pdb_full"])
        (ALL_TRIM_DIR / f"{rid}.pdb").symlink_to(pt)
        if pf.exists():
            (ALL_FULL_DIR / f"{rid}.pdb").symlink_to(pf)
        seq_recs.append(SeqRecord(Seq(extract_ca_seq(pt)), id=rid, description=""))
        all_meta[rid] = {
            "role": r["role"], "tier": r["tier"], "topo_class": r["topo_class"],
            "pos_family": str(r["pos_family"]), "pos_subarch": str(r["pos_subarch"]),
            "pfam_ids": str(r["pfam_ids"]), "pfam_clans": str(r["pfam_clans"]),
            "interpro_ids": str(r["interpro_ids"]), "mean_plddt": float(r["mean_plddt"]),
            "pdb_trim": str(pt), "pdb_full": str(pf),
        }
    for _, r in v_mem.iterrows():
        rid = r["short_tag"]
        pt, pf = Path(r["pdb_trim"]), Path(r["pdb_full"])
        (ALL_TRIM_DIR / f"{rid}.pdb").symlink_to(pt)
        if pf.exists():
            (ALL_FULL_DIR / f"{rid}.pdb").symlink_to(pf)
        seq_recs.append(SeqRecord(Seq(extract_ca_seq(pt)), id=rid, description=""))
        all_meta[rid] = {
            "role": "Viral", "tier": r["protein_key"], "topo_class": r["protein_key"],
            "pos_family": r["protein_key"], "pos_subarch": "Viral",
            "pfam_ids": "", "pfam_clans": "", "interpro_ids": "", "mean_plddt": float(r["mean_plddt"]),
            "pdb_trim": str(pt), "pdb_full": str(pf),
        }
    all_fa = OUT_DIR / "all_expanded_trimmed.fasta"
    SeqIO.write(seq_recs, all_fa, "fasta")
    print(f"\n[3/6] Total unique structures unified: {len(all_meta)} ({len(mdf)} AFDB + {len(v_mem)} viral).")

    # [3/6] 生成严格 Clan/Pfam/InterPro 零泄漏配对 + 记录被过滤泄漏对数
    us_tasks = []
    leak_stats = []
    tier_specs = [
        ("NonViral_1TM_Bitopic",  "NonViral_1TM_Bitopic",  "NEG_1TM_vs_1TM", 3000),
        ("NonViral_2TM",          "NonViral_2TM",          "NEG_2TM_vs_2TM", 2400),
        ("NonViral_Polytopic4TM", "NonViral_Polytopic4TM", "NEG_4TM_vs_4TM", 3000),
        ("NonViral_Soluble_0TM",  "NonViral_Soluble_0TM",  "NEG_0TM_vs_0TM", 2400),
        ("NonViral_1TM_Bitopic",  "NonViral_Polytopic4TM", "NEG_1TM_vs_4TM", 2000),
    ]
    for t1, t2, pcls, max_n in tier_specs:
        l1 = mdf[mdf["tier"] == t1]["record_id"].tolist()
        l2 = mdf[mdf["tier"] == t2]["record_id"].tolist()
        clean_cands, n_leaked = [], 0
        pairs_raw = ([(l1[i], l1[j]) for i in range(len(l1)) for j in range(i + 1, len(l1))]
                     if t1 == t2 else [(a, b) for a in l1 for b in l2])
        for a, b in pairs_raw:
            if is_leaked_pair(all_meta[a], all_meta[b]):
                n_leaked += 1
            else:
                clean_cands.append((a, b))
        leak_stats.append({"pair_class": pcls, "raw_pairs": len(pairs_raw), "leaked_removed": n_leaked, "clean_pool": len(clean_cands)})
        if len(clean_cands) > max_n:
            idx = rng.choice(len(clean_cands), size=max_n, replace=False)
            clean_cands = [clean_cands[k] for k in idx]
        for a, b in clean_cands:
            us_tasks.append((a, ALL_TRIM_DIR / f"{a}.pdb", b, ALL_TRIM_DIR / f"{b}.pdb", pcls, "trim"))

    # 阳性同源对（全部 12 个独立 Pfam 家族，nr30 暮光区）
    pos_tasks_for_full = []
    for fam, sub in mdf[mdf["role"] == "Known_Homolog_Positive"].groupby("pos_family"):
        ids = sub["record_id"].tolist()
        subarch = sub["pos_subarch"].iloc[0]
        pcls = f"POS_{subarch}__{fam}"
        for i in range(len(ids)):
            for j in range(i + 1, len(ids)):
                a, b = ids[i], ids[j]
                us_tasks.append((a, ALL_TRIM_DIR / f"{a}.pdb", b, ALL_TRIM_DIR / f"{b}.pdb", pcls, "trim"))
                if (ALL_FULL_DIR / f"{a}.pdb").exists() and (ALL_FULL_DIR / f"{b}.pdb").exists():
                    pos_tasks_for_full.append((a, ALL_FULL_DIR / f"{a}.pdb", b, ALL_FULL_DIR / f"{b}.pdb", pcls, "full"))

    # 病毒跨原核-真核 190 对
    vp = pd.read_csv(VIRAL_PAIRS)
    v_cross = vp[(vp["cross_prok_euk"] == 1) & vp["protein_key1"].isin(MEM_KEYS) & vp["protein_key2"].isin(MEM_KEYS)]
    for _, r in v_cross.iterrows():
        us_tasks.append((r["id1"], ALL_TRIM_DIR / f"{r['id1']}.pdb", r["id2"], ALL_TRIM_DIR / f"{r['id2']}.pdb", "VIRAL_Cross_ProkEuk", "trim"))

    # Full vs Trim 敏感性子集（阳性全部 + 1-TM 阴性抽 500 + 4-TM 阴性抽 500）
    sens_tasks = list(pos_tasks_for_full)
    for nc in ["NEG_1TM_vs_1TM", "NEG_4TM_vs_4TM"]:
        nc_trim = [t for t in us_tasks if t[4] == nc]
        pick_n = min(500, len(nc_trim))
        for k in rng.choice(len(nc_trim), size=pick_n, replace=False):
            a, _, b, _, pcls, _ = nc_trim[k]
            if (ALL_FULL_DIR / f"{a}.pdb").exists() and (ALL_FULL_DIR / f"{b}.pdb").exists():
                sens_tasks.append((a, ALL_FULL_DIR / f"{a}.pdb", b, ALL_FULL_DIR / f"{b}.pdb", pcls, "full"))

    print("\n--- Pfam + Pfam Clan + InterPro Leakage Removal Audit ---")
    print(pd.DataFrame(leak_stats).to_string(index=False))

    print(f"\n[4/6] Running US-align on {len(us_tasks)} trim pairs + {len(sens_tasks)} full sensitivity pairs (32 workers)...")
    rows_all = []
    with ProcessPoolExecutor(max_workers=32) as ex:
        for f in as_completed([ex.submit(run_usalign_pair, t) for t in (us_tasks + sens_tasks)]):
            res = f.result()
            if res:
                rows_all.append(res)
    us_all = pd.DataFrame(rows_all)
    us_df = us_all[us_all["mode"] == "trim"].copy().reset_index(drop=True)
    us_full = us_all[us_all["mode"] == "full"].copy().reset_index(drop=True)

    # Foldseek & MMseqs2 全对全
    print("[5/6] Running Foldseek (--exhaustive-search 1) & MMseqs2 (-s 7.5) on all unified structures...")
    fs_out, fs_tmp = OUT_DIR / "V2_03c_foldseek.tsv", OUT_DIR / "tmp_fs"
    subprocess.run([
        "foldseek", "easy-search", str(ALL_TRIM_DIR), str(ALL_TRIM_DIR), str(fs_out), str(fs_tmp),
        "--exhaustive-search", "1", "-e", "1000", "--threads", "32",
        "--format-output", "query,target,alntmscore,qtmscore,ttmscore,rmsd,alnlen,evalue,bits", "-v", "0"
    ], check=True)
    fs_raw = pd.read_csv(fs_out, sep="\t", names=["q", "t", "alntm", "qtm", "ttm", "rmsd", "alnlen", "evalue", "bits"])
    fs_raw["q"] = fs_raw["q"].str.replace(r"\.pdb$", "", regex=True)
    fs_raw["t"] = fs_raw["t"].str.replace(r"\.pdb$", "", regex=True)
    fs_raw = fs_raw[fs_raw["q"] != fs_raw["t"]]
    fs_map = {}
    for row in fs_raw.itertuples(index=False):
        cp = canon_pair(row.q, row.t)
        prev = fs_map.get(cp)
        if (prev is None) or (float(row.bits) > prev[0]):
            fs_map[cp] = (float(row.bits), float(row.alntm), min(float(row.qtm), float(row.ttm)), float(row.evalue))

    mm_out, mm_tmp = OUT_DIR / "V2_03c_mmseqs.tsv", OUT_DIR / "tmp_mm"
    subprocess.run([
        MMSEQS_BIN, "easy-search", str(all_fa), str(all_fa), str(mm_out), str(mm_tmp),
        "-s", "7.5", "-e", "1000", "--threads", "32",
        "--format-output", "query,target,pident,alnlen,evalue,bits", "-v", "0"
    ], check=True)
    shutil.rmtree(mm_tmp, ignore_errors=True)
    mm_raw = pd.read_csv(mm_out, sep="\t", names=["q", "t", "pident", "alnlen", "evalue", "bits"]) if mm_out.stat().st_size > 0 else pd.DataFrame(columns=["q","t","pident","alnlen","evalue","bits"])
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
    pairs_csv = OUT_DIR / "V2_03c_all_pairs_clean.csv"
    us_df.to_csv(pairs_csv, index=False)

    # [6/6] 统计总结
    print("\n================ [A] CLAN- & INTERPRO-CLEAN 4-TIER NULLS ================")
    null_rows = []
    for nc in ["NEG_0TM_vs_0TM", "NEG_4TM_vs_4TM", "NEG_2TM_vs_2TM", "NEG_1TM_vs_1TM", "NEG_1TM_vs_4TM", "VIRAL_Cross_ProkEuk"]:
        s = us_df[us_df["pair_class"] == nc]
        if len(s) == 0:
            continue
        null_rows.append({
            "pair_class": nc, "n_pairs": len(s),
            "TM_min_med": s["TM_min"].median(), "TM_min_p95": s["TM_min"].quantile(0.95),
            "TM_min_p99": s["TM_min"].quantile(0.99), "TM_min_max": s["TM_min"].max(),
            "TM_max_p95": s["TM_max"].quantile(0.95), "TM_max_p99": s["TM_max"].quantile(0.99),
            "fs_bits_p95": s["fs_bits"].quantile(0.95), "fs_bits_p99": s["fs_bits"].quantile(0.99),
            "fs_bits_max": s["fs_bits"].max(), "mm_ge30_frac": float((s["mm_bits"] >= 30.0).mean()),
        })
    null_tbl = pd.DataFrame(null_rows)
    null_tbl.to_csv(OUT_DIR / "V2_03c_clan_clean_nulls.csv", index=False)
    print(null_tbl.to_string(index=False, float_format=lambda x: f"{x:.3f}"))

    # 严格按蛋白节点 50/50 隔离 Train/Test 阴性集 + 按家族或家族内节点切分阳性集
    print("\n================ [B] FAMILY-ISOLATED TRAIN/TEST BENCHMARK (Calibrated on Train, Evaluated on Test) ================")
    def split_nodes_50_50(df_sub):
        nds = sorted(set(df_sub["id1"]).union(set(df_sub["id2"])))
        rng.shuffle(nds)
        mid = len(nds) // 2
        tr_set, te_set = set(nds[:mid]), set(nds[mid:])
        tr = df_sub[df_sub["id1"].isin(tr_set) & df_sub["id2"].isin(tr_set)]
        te = df_sub[df_sub["id1"].isin(te_set) & df_sub["id2"].isin(te_set)]
        return tr, te

    tt_rows = []
    strata_defs = [
        ("1TM_Helical",  "NEG_1TM_vs_1TM", "POS_1TM_Helical__"),
        ("1TM_Globular", "NEG_1TM_vs_1TM", "POS_1TM_Globular__"),
        ("2TM",          "NEG_2TM_vs_2TM", "POS_2-TM__"),
        ("Polytopic4TM", "NEG_4TM_vs_4TM", "POS_Polytopic__"),
    ]
    engines = [("USalign_TM_min", "TM_min"), ("USalign_TM_max", "TM_max"), ("Foldseek_bits", "fs_bits"), ("Foldseek_alntm", "fs_alntm"), ("MMseqs2_bits", "mm_bits"), ("Length_ratio", "len_ratio")]
    macro_rows = []

    for st_name, neg_cls, pos_pref in strata_defs:
        neg_all = us_df[us_df["pair_class"] == neg_cls]
        pos_all = us_df[us_df["pair_class"].str.startswith(pos_pref)]
        if len(pos_all) == 0 or len(neg_all) == 0:
            continue
        neg_tr, neg_te = split_nodes_50_50(neg_all)
        pos_fams = sorted(pos_all["pair_class"].unique())
        # 若有 >=2 个阳性家族，严格按整个 Pfam 家族 50/50 隔离 Train/Test；否则仅报全量 AUROC/macro
        if len(pos_fams) >= 2:
            fams_shuf = list(pos_fams)
            rng.shuffle(fams_shuf)
            # 确保至少 1 家族在 Train、1 家族在 Test
            split_k = max(1, len(fams_shuf) // 2)
            tr_fams, te_fams = set(fams_shuf[:split_k]), set(fams_shuf[split_k:])
            pos_tr = pos_all[pos_all["pair_class"].isin(tr_fams)]
            pos_te = pos_all[pos_all["pair_class"].isin(te_fams)]
        else:
            pos_tr, pos_te = pos_all, pos_all

        for eng_label, col in engines:
            # 1) 全量指标（含 Macro 家族等权 TPR at full FPR=5%/1%）
            y_all = np.concatenate([np.ones(len(pos_all), dtype=np.int32), np.zeros(len(neg_all), dtype=np.int32)])
            sc_all = np.concatenate([pos_all[col].to_numpy(), neg_all[col].to_numpy()])
            auroc_all = roc_auc_pure(y_all, sc_all)
            ap_all = pr_auc_pure(y_all, sc_all)

            # 2) Train 校准 -> 独立 Test 评估（严防过拟合）
            thr5 = float(np.quantile(neg_tr[col].to_numpy(), 0.95, method="higher"))
            thr1 = float(np.quantile(neg_tr[col].to_numpy(), 0.99, method="higher"))
            te_fpr5 = float(np.mean(neg_te[col].to_numpy() > thr5))
            te_tpr5 = float(np.mean(pos_te[col].to_numpy() > thr5))
            te_fpr1 = float(np.mean(neg_te[col].to_numpy() > thr1))
            te_tpr1 = float(np.mean(pos_te[col].to_numpy() > thr1))

            # 3) 全量家族等权 Macro TPR（FPR=1% 与 5% 阈值取 neg_all）
            g_thr5 = float(np.quantile(neg_all[col].to_numpy(), 0.95, method="higher"))
            g_thr1 = float(np.quantile(neg_all[col].to_numpy(), 0.99, method="higher"))
            fam_tprs_5, fam_tprs_1 = [], []
            for fc in pos_fams:
                fs_sub = pos_all[pos_all["pair_class"] == fc][col].to_numpy()
                fam_tprs_5.append(float(np.mean(fs_sub > g_thr5)))
                fam_tprs_1.append(float(np.mean(fs_sub > g_thr1)))
                macro_rows.append({"stratum": st_name, "family": fc, "n_pairs": len(fs_sub), "engine": eng_label,
                                   "TPR_at_FPR5": fam_tprs_5[-1], "TPR_at_FPR1": fam_tprs_1[-1]})

            tt_rows.append({
                "stratum": st_name, "n_fams": len(pos_fams), "n_pos_all": len(pos_all), "n_neg_all": len(neg_all),
                "n_pos_test": len(pos_te), "n_neg_test": len(neg_te), "engine": eng_label,
                "AUROC_all": auroc_all, "AUPRC_all": ap_all,
                "Macro_TPR_FPR5": float(np.mean(fam_tprs_5)), "Macro_TPR_FPR1": float(np.mean(fam_tprs_1)),
                "TrainThr_FPR5": thr5, "Test_FPR5": te_fpr5, "Test_TPR5": te_tpr5,
                "TrainThr_FPR1": thr1, "Test_FPR1": te_fpr1, "Test_TPR1": te_tpr1,
            })

    tt_df = pd.DataFrame(tt_rows)
    tt_df.to_csv(OUT_DIR / "V2_03c_train_test_benchmark.csv", index=False)
    pd.DataFrame(macro_rows).to_csv(OUT_DIR / "V2_03c_macro_family_recall.csv", index=False)
    print(tt_df[["stratum", "n_fams", "n_pos_all", "engine", "AUROC_all", "Macro_TPR_FPR5", "Macro_TPR_FPR1", "Test_FPR1", "Test_TPR1"]].to_string(
        index=False, float_format=lambda x: f"{x:.3f}"
    ))

    # Full vs Trim 裁剪敏感性
    sens_rows = []
    for grp_lbl, filt in [
        ("NEG_1TM_vs_1TM", us_full["pair_class"] == "NEG_1TM_vs_1TM"),
        ("NEG_4TM_vs_4TM", us_full["pair_class"] == "NEG_4TM_vs_4TM"),
        ("POS_1TM_Helical", us_full["pair_class"].str.startswith("POS_1TM_Helical__")),
        ("POS_1TM_Globular", us_full["pair_class"].str.startswith("POS_1TM_Globular__")),
    ]:
        sf = us_full[filt][["id1", "id2", "TM_min"]].rename(columns={"TM_min": "TM_min_full"})
        st = us_df[["id1", "id2", "TM_min"]].rename(columns={"TM_min": "TM_min_trim"})
        mg = sf.merge(st, on=["id1", "id2"])
        if len(mg) > 0:
            diff = (mg["TM_min_trim"] - mg["TM_min_full"]).abs()
            sens_rows.append({"subset": grp_lbl, "n_matched": len(mg), "med_full": mg["TM_min_full"].median(),
                              "med_trim": mg["TM_min_trim"].median(), "med_abs_diff": diff.median(), "p95_abs_diff": diff.quantile(0.95)})
    sens_df = pd.DataFrame(sens_rows)
    sens_df.to_csv(OUT_DIR / "V2_03c_full_vs_trim_sensitivity.csv", index=False)
    print("\n================ [C] FULL (UNTRIMMED) vs TRIMMED (pLDDT>=50) SENSITIVITY ================")
    print(sens_df.to_string(index=False, float_format=lambda x: f"{x:.4f}"))

    # 整簇自助法（2,000 次，双侧）与 190 对病毒 max-stat FWER
    print("\n================ [D] CLAN-CLEAN CLUSTER-BOOTSTRAP (2000 reps, TWO-SIDED) ================")
    boot_rows = []
    for label, ca, cb, col in [
        ("1TM_vs_4TM_ClanClean (TM_min)",     "NEG_1TM_vs_1TM",      "NEG_4TM_vs_4TM", "TM_min"),
        ("1TM_vs_0TM_ClanClean (TM_min)",     "NEG_1TM_vs_1TM",      "NEG_0TM_vs_0TM", "TM_min"),
        ("1TM_vs_CrossTopo4TM (TM_min)",      "NEG_1TM_vs_1TM",      "NEG_1TM_vs_4TM", "TM_min"),
        ("ViralCross_vs_Clean1TM (TM_min)",   "VIRAL_Cross_ProkEuk", "NEG_1TM_vs_1TM", "TM_min"),
        ("ViralCross_vs_Clean1TM (fs_bits)",  "VIRAL_Cross_ProkEuk", "NEG_1TM_vs_1TM", "fs_bits"),
        ("ViralCross_vs_Clean4TM (TM_min)",   "VIRAL_Cross_ProkEuk", "NEG_4TM_vs_4TM", "TM_min"),
    ]:
        da, db = us_df[us_df["pair_class"] == ca], us_df[us_df["pair_class"] == cb]
        if len(da) > 0 and len(db) > 0:
            boot_rows.append({"comparison": label, **cluster_bootstrap_compare(da, db, col, rng, n_boot=N_BOOT)})
    boot_df = pd.DataFrame(boot_rows)
    boot_df.to_csv(OUT_DIR / "V2_03c_cluster_bootstrap.csv", index=False)
    print(boot_df[["comparison", "obs_delta", "delta_ci_lo", "delta_ci_hi", "obs_med_diff", "boot_p_two_sided"]].to_string(
        index=False, float_format=lambda x: f"{x:.4f}"
    ))

    vc = us_df[us_df["pair_class"] == "VIRAL_Cross_ProkEuk"]
    nv1 = us_df[us_df["pair_class"] == "NEG_1TM_vs_1TM"]["TM_min"].to_numpy()
    top_tm, n_vc = float(vc["TM_min"].max()), len(vc)
    max1 = np.array([rng.choice(nv1, size=n_vc, replace=True).max() for _ in range(N_MAXSTAT_REPS)])
    print(f"\n================ [E] CLAN-CLEAN FWER MAX-STAT (n={n_vc} viral cross pairs) ================")
    print(f"Top viral TM_min={top_tm:.4f} vs Clean 1-TM Null {n_vc}-pair max: med={np.median(max1):.4f}, p95={np.quantile(max1, 0.95):.4f}, FWER_P={(np.sum(max1>=top_tm)+1)/(N_MAXSTAT_REPS+1):.4f}")

    with (OUT_DIR / "V2_03c_SHA256.tsv").open("w", encoding="utf-8") as fh:
        for p in sorted([man_csv, pairs_csv, OUT_DIR / "V2_03c_clan_clean_nulls.csv", OUT_DIR / "V2_03c_train_test_benchmark.csv",
                         OUT_DIR / "V2_03c_macro_family_recall.csv", OUT_DIR / "V2_03c_full_vs_trim_sensitivity.csv",
                         OUT_DIR / "V2_03c_cluster_bootstrap.csv"]):
            fh.write(f"{sha256_file(p)}\t{p.relative_to(NEW_ROOT)}\n")
    print(f"\nSaved all V2.03c clan-clean outputs & SHA-256 to: {OUT_DIR}")


if __name__ == "__main__":
    main()
