#!/usr/bin/env python3
"""
V2_03d_01_build_length_balanced_benchmark.py
Stage B Step 1: Definitive Part I Benchmark Dataset Builder (closes expert P0-1, P0-2, P0-4, P0-5, P0-7)

Key upgrades over V2.03c:
1. Immutable full-universe UniProt Swiss-Prot snapshots (saved to disk; zero silent HTTP drops).
2. 5-layer homology annotations for every protein:
   Pfam IDs, Pfam Clans (official Pfam-A.clans.tsv.gz), InterPro IDs, Gene3D/CATH (H-group & T-fold), SUPFAM.
3. Global cross-universe MMseqs2 30% sequence-identity clustering (-c 0.8 --cov-mode 0) per topology pool
   (eliminates cross-batch redundancy; hard-fails if mmseqs exits non-zero).
4. Strict length-bin balancing (45-95 / 96-155 / 156-250 aa) and ~60% Eukaryota / 40% Bacteria+Archaea
   for annotated-only negative controls (NEG_0TM, NEG_1TM, NEG_2TM, NEG_4TM).
5. Expanded, mutually independent Within-Pfam positives (>=6 nr30 members per family, independent Clans)
   stratified objectively into 1TM_Helical, 1TM_ExtDomain, 2TM, and Polytopic4TM.
6. Remote Cross-Pfam Superfamily positives (POS_REMOTE: shared Pfam Clan / Gene3D H-group / SUPFAM,
   STRICTLY primary_pfam_1 != primary_pfam_2) for true twilight-zone / dark-matter recall evaluation.
7. Exact UniProt TRANSMEM span retention check after pLDDT>=50 terminal trimming (flags tail-anchored losses).
8. Independent per-step RNG seeds, zero silent failures, and full SHA-256 manifest including this script
   and both UniProt snapshots.
"""

import csv
import gzip
import hashlib
import json
import re
import shutil
import subprocess
import sys
import time
import urllib.parse
import urllib.request
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import pandas as pd
from Bio import SeqIO
from Bio.PDB import MMCIFParser, PDBIO
from Bio.Seq import Seq
from Bio.SeqRecord import SeqRecord

# Increase CSV field size limit safely for large annotation/sequence columns
csv.field_size_limit(min(sys.maxsize, 10_000_000))

# ----------------------------- PATHS & CONSTANTS -----------------------------
NEW_ROOT = Path("/data/em_bioinfo/duplornaviricota_cross_order")
OLD_CIF_CACHE = NEW_ROOT / "v2_01_benchmark_sets/raw_afdb_cifs"
CLAN_GZ = NEW_ROOT / "v2_01_benchmark_sets/Pfam-A.clans.tsv.gz"

OUT_DIR = NEW_ROOT / "v2_03_definitive_benchmark"
SNAP_DIR = OUT_DIR / "snapshots"
CIF_DIR = OUT_DIR / "raw_afdb_cifs"
PDB_FULL_DIR = OUT_DIR / "pdb_full"
PDB_TRIM_DIR = OUT_DIR / "pdb_trim_plddt50"
CLU_DIR = OUT_DIR / "mmseqs_clusters"

MMSEQS_BIN = shutil.which("mmseqs") or "/data/em_bioinfo/struct_evo_env/localcolabfold/colabfold-conda/bin/mmseqs"
VALID_AA = set("ACDEFGHIKLMNPQRSTVWY")
USER_AGENT = "duplornaviricota_v2_03d_01/1.0"

SEED_BASE = 4200
LENGTH_BINS = [
    ("Bin1_45_95", 45, 95),
    ("Bin2_96_155", 96, 155),
    ("Bin3_156_250", 156, 250),
]

# Negative targets per length bin
NEG_TARGETS = {
    "NEG_0TM": 60,
    "NEG_1TM": 60,
    "NEG_2TM": 50,
    "NEG_4TM": 60,
}

# Within-Pfam positive targets
WITHIN_MIN_NR30 = 6
WITHIN_MAX_FAMS_PER_STRATUM = 10
WITHIN_MAX_PER_FAM = 10

# Remote cross-Pfam superfamily positive targets
REMOTE_MAX_SFAMS_PER_TOPO = 10
REMOTE_MAX_PFAMS_PER_SFAM = 4
REMOTE_MAX_PROTS_PER_PFAM = 4

# Soluble pagination cap per (superkingdom x length_bin) cell (9 cells * 1500 = up to 13,500)
SOL_CAP_PER_CELL = 1500
UNIPROT_FIELDS = (
    "accession,id,organism_name,lineage_ids,length,ft_transmem,"
    "xref_pfam,xref_interpro,xref_gene3d,xref_supfam,sequence"
)


# ----------------------------- HELPERS -----------------------------
def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def assign_len_bin(length: int) -> str:
    for name, lo, hi in LENGTH_BINS:
        if lo <= length <= hi:
            return name
    return "OUT_OF_RANGE"


def step_rng(offset: int) -> np.random.Generator:
    return np.random.default_rng(SEED_BASE + offset)


def http_get_bytes(url: str, timeout: int = 120, retries: int = 4) -> bytes:
    last_err = None
    for attempt in range(1, retries + 1):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                return resp.read()
        except Exception as exc:
            last_err = exc
            time.sleep(1.5 * attempt)
    raise RuntimeError(f"HTTP GET failed after {retries} retries: {url} | last error: {last_err}")


def http_get_with_headers(url: str, timeout: int = 60, retries: int = 4):
    last_err = None
    for attempt in range(1, retries + 1):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                return resp.read(), dict(resp.headers.items())
        except Exception as exc:
            last_err = exc
            time.sleep(1.5 * attempt)
    raise RuntimeError(f"HTTP GET failed after {retries} retries: {url} | last error: {last_err}")


def ensure_pfam_clan_map() -> tuple[dict, int, int]:
    """Load official Pfam-A.clans.tsv.gz; fail hard if unavailable."""
    if not (CLAN_GZ.exists() and CLAN_GZ.stat().st_size > 10_000):
        url = "https://ftp.ebi.ac.uk/pub/databases/Pfam/current_release/Pfam-A.clans.tsv.gz"
        print(f"[CLAN] Downloading {url} ...")
        data = http_get_bytes(url, timeout=90, retries=4)
        CLAN_GZ.parent.mkdir(parents=True, exist_ok=True)
        CLAN_GZ.write_bytes(data)

    total_pfam = 0
    clan_map = {}
    with gzip.open(CLAN_GZ, "rt", encoding="utf-8", errors="ignore") as fh:
        for line in fh:
            parts = line.rstrip("\n").split("\t")
            if parts and re.fullmatch(r"PF\d{5}", parts[0]):
                total_pfam += 1
                if len(parts) >= 2 and re.fullmatch(r"CL\d{4}", parts[1]):
                    clan_map[parts[0]] = parts[1]
    print(
        f"[CLAN] {CLAN_GZ.name}: total_pfam_rows={total_pfam} | "
        f"rows_with_CL_clan={len(clan_map)} ({100.0 * len(clan_map) / max(total_pfam, 1):.1f}%)"
    )
    return clan_map, total_pfam, len(clan_map)


# ----------------------------- [1] UNIPROT SNAPSHOTS -----------------------------
def fetch_tm_snapshot() -> Path:
    out_tsv = SNAP_DIR / "uniprot_sp_tm_45_250.tsv"
    if out_tsv.exists() and out_tsv.stat().st_size > 100_000:
        print(f"[SNAP] Reusing cached TM snapshot: {out_tsv} ({out_tsv.stat().st_size / 1e6:.2f} MB)")
        return out_tsv

    query = "reviewed:true AND length:[45 TO 250] AND database:alphafolddb AND ft_transmem:*"
    url = "https://rest.uniprot.org/uniprotkb/stream?" + urllib.parse.urlencode({
        "format": "tsv",
        "query": query,
        "fields": UNIPROT_FIELDS,
    })
    print("[SNAP] Streaming complete Swiss-Prot TM universe (45-250 aa, AFDB)...")
    data = http_get_bytes(url, timeout=300, retries=4)
    text = data.decode("utf-8")
    n_lines = text.count("\n")
    if n_lines < 5000:
        raise RuntimeError(f"TM snapshot unexpectedly small ({n_lines} lines) — aborting!")
    out_tsv.write_bytes(data)
    print(f"[SNAP] Saved TM snapshot: {out_tsv} ({n_lines - 1} data rows, {len(data) / 1e6:.2f} MB)")
    return out_tsv


def fetch_soluble_snapshot() -> Path:
    out_tsv = SNAP_DIR / "uniprot_sp_sol_45_250.tsv"
    if out_tsv.exists() and out_tsv.stat().st_size > 100_000:
        print(f"[SNAP] Reusing cached soluble snapshot: {out_tsv} ({out_tsv.stat().st_size / 1e6:.2f} MB)")
        return out_tsv

    print("[SNAP] Fetching stratified Swiss-Prot 0-TM soluble snapshot (3 superkingdoms x 3 length bins)...")
    header_line = None
    all_lines = []
    seen_acc = set()

    domains = [
        ("Eukaryota", "taxonomy_id:2759"),
        ("Bacteria", "taxonomy_id:2"),
        ("Archaea", "taxonomy_id:2157"),
    ]
    for dom_name, dom_q in domains:
        for bin_name, lo, hi in LENGTH_BINS:
            q = (
                f"reviewed:true AND database:alphafolddb AND database:pfam "
                f"AND NOT (ft_transmem:*) AND NOT (keyword:KW-0472) "
                f"AND {dom_q} AND length:[{lo} TO {hi}]"
            )
            url = "https://rest.uniprot.org/uniprotkb/search?" + urllib.parse.urlencode({
                "format": "tsv",
                "size": "500",
                "query": q,
                "fields": UNIPROT_FIELDS,
            })
            cell_count = 0
            while url and cell_count < SOL_CAP_PER_CELL:
                raw, headers = http_get_with_headers(url, timeout=90, retries=4)
                txt = raw.decode("utf-8").splitlines()
                if not txt:
                    break
                if header_line is None:
                    header_line = txt[0]
                for ln in txt[1:]:
                    acc = ln.split("\t", 1)[0].strip()
                    if acc and acc not in seen_acc:
                        seen_acc.add(acc)
                        all_lines.append(ln)
                        cell_count += 1
                        if cell_count >= SOL_CAP_PER_CELL:
                            break
                # Follow Link: <next_url>; rel="next"
                link_hdr = headers.get("Link") or headers.get("link") or ""
                m_next = re.search(r'<([^>]+)>;\s*rel="next"', link_hdr)
                url = m_next.group(1) if m_next else None
                time.sleep(0.15)
            print(f"  [SOL] {dom_name:<10} {bin_name:<13} -> fetched={cell_count}")

    if header_line is None or len(all_lines) < 2000:
        raise RuntimeError(f"Soluble snapshot unexpectedly small ({len(all_lines)} rows) — aborting!")
    out_tsv.write_text(header_line + "\n" + "\n".join(all_lines) + "\n", encoding="utf-8")
    print(f"[SNAP] Saved soluble snapshot: {out_tsv} ({len(all_lines)} unique rows)")
    return out_tsv


# ----------------------------- [2] PARSING -----------------------------
def parse_superkingdom(lineage_str: str) -> str:
    tokens = set(re.findall(r"\d+", str(lineage_str)))
    if "2759" in tokens:
        return "Eukaryota"
    if "2" in tokens:
        return "Bacteria"
    if "2157" in tokens:
        return "Archaea"
    return "Other"


def parse_tm_spans(ft_str: str) -> tuple[bool, list[tuple[int, int]]]:
    """Strictly parse TRANSMEM spans; return (is_certain, [(start, end), ...])."""
    s = str(ft_str or "").strip()
    if not s:
        return True, []
    # Split each feature starting at TRANSMEM
    chunks = re.split(r"(?=TRANSMEM\s+)", s)
    spans = []
    for ch in chunks:
        ch = ch.strip()
        if not ch.startswith("TRANSMEM"):
            continue
        # Reject uncertain coordinates (?, <, >) inside the coordinate header
        head = ch.split(";", 1)[0]
        if any(tok in head for tok in ("?", "<", ">")):
            return False, []
        m = re.match(r"TRANSMEM\s+(\d+)\.\.(\d+)", head)
        if not m:
            return False, []
        st, en = int(m.group(1)), int(m.group(2))
        if en < st:
            return False, []
        spans.append((st, en))
    return True, spans


def parse_uniprot_tsv(tsv_path: Path, expect_tm: bool, clan_map: dict) -> tuple[pd.DataFrame, dict]:
    """Parse UniProt TSV snapshot strictly into structured rows + rejection counts."""
    rej = Counter()
    rows = []
    seen = set()

    with tsv_path.open("r", encoding="utf-8", errors="replace") as fh:
        reader = csv.DictReader(fh, delimiter="\t")
        for r in reader:
            acc = (r.get("Entry") or "").strip()
            if not acc or acc in seen:
                rej["dup_or_empty_acc"] += 1
                continue
            seen.add(acc)

            seq = (r.get("Sequence") or "").strip().upper()
            seq_len = len(seq)
            if not (45 <= seq_len <= 250):
                rej["len_out_of_range"] += 1
                continue
            if not (set(seq) <= VALID_AA):
                rej["non_standard_aa"] += 1
                continue

            is_cert, spans = parse_tm_spans(r.get("Transmembrane", ""))
            if not is_cert:
                rej["uncertain_tm_bounds"] += 1
                continue
            n_tm = len(spans)
            if expect_tm and n_tm == 0:
                rej["tm_zero_in_tm_pool"] += 1
                continue
            if (not expect_tm) and n_tm > 0:
                rej["tm_nonzero_in_sol_pool"] += 1
                continue

            superk = parse_superkingdom(r.get("Taxonomic lineage (Ids)", ""))
            if superk not in {"Eukaryota", "Bacteria", "Archaea"}:
                rej["other_taxonomy"] += 1
                continue

            pfs = sorted(set(re.findall(r"PF\d{5}", r.get("Pfam", "") or "")))
            clans = sorted({clan_map[p] for p in pfs if p in clan_map})
            iprs = sorted(set(re.findall(r"IPR\d{6}", r.get("InterPro", "") or "")))
            g3d_h = sorted(set(re.findall(r"G3DSA:\d+\.\d+\.\d+\.\d+", r.get("Gene3D", "") or "")))
            g3d_t = sorted({".".join(h.split(":")[1].split(".")[:3]) for h in g3d_h})
            supfams = sorted(set(re.findall(r"SSF\d+", r.get("SUPFAM", "") or "")))

            tm_aa = sum(en - st + 1 for st, en in spans)
            spans_str = ";".join(f"{st}-{en}" for st, en in spans)

            rows.append({
                "uniprot_acc": acc,
                "entry_name": (r.get("Entry Name") or "").strip(),
                "organism": (r.get("Organism") or "").strip(),
                "superkingdom": superk,
                "seq_len": seq_len,
                "len_bin": assign_len_bin(seq_len),
                "n_tm": n_tm,
                "tm_spans": spans_str,
                "tm_aa_frac": round(tm_aa / max(seq_len, 1), 4),
                "pfam_ids": ";".join(pfs),
                "pfam_clans": ";".join(clans),
                "interpro_ids": ";".join(iprs),
                "gene3d_h": ";".join(g3d_h),
                "gene3d_t": ";".join(g3d_t),
                "supfam_ids": ";".join(supfams),
                "has_annot": int(bool(pfs or iprs)),
                "seq": seq,
            })

    df = pd.DataFrame(rows)
    return df, dict(rej)


# ----------------------------- [3] GLOBAL MMSEQS2 CLUSTERING -----------------------------
def cluster_pool_global(df: pd.DataFrame, pool_name: str) -> pd.DataFrame:
    """Cluster entire topology pool once at 30% seq id, 80% bidirectional coverage (hard fail on error)."""
    if len(df) == 0:
        raise RuntimeError(f"Empty pool {pool_name} — aborting!")
    CLU_DIR.mkdir(parents=True, exist_ok=True)
    in_fa = CLU_DIR / f"{pool_name}.fasta"
    prefix = CLU_DIR / f"{pool_name}_clu30"
    work = CLU_DIR / f"tmp_{pool_name}"
    tsv_out = Path(f"{prefix}_cluster.tsv")

    if not (tsv_out.exists() and tsv_out.stat().st_size > 0):
        SeqIO.write(
            [SeqRecord(Seq(r.seq), id=r.uniprot_acc, description="") for r in df.itertuples(index=False)],
            in_fa, "fasta"
        )
        shutil.rmtree(work, ignore_errors=True)
        print(f"[CLU30] Clustering {pool_name} (n={len(df)}) with MMseqs2 (-id 0.30 -c 0.80 --cov-mode 0)...")
        subprocess.run([
            MMSEQS_BIN, "easy-cluster", str(in_fa), str(prefix), str(work),
            "--min-seq-id", "0.30", "-c", "0.80", "--cov-mode", "0",
            "--threads", "24", "-v", "0"
        ], check=True)
        shutil.rmtree(work, ignore_errors=True)

    # Parse cluster.tsv: col0=rep_acc, col1=member_acc
    mem2rep = {}
    with tsv_out.open("r", encoding="utf-8") as fh:
        for line in fh:
            parts = line.rstrip("\n").split("\t")
            if len(parts) >= 2:
                mem2rep[parts[1].strip()] = parts[0].strip()

    out = df.copy()
    out["mmseqs_cluster_id"] = out["uniprot_acc"].map(lambda a: f"{pool_name}__{mem2rep.get(a, a)}")
    out["is_cluster_rep"] = (out["uniprot_acc"] == out["uniprot_acc"].map(lambda a: mem2rep.get(a, a))).astype(int)
    n_clu = out["mmseqs_cluster_id"].nunique()
    print(f"  [CLU30] {pool_name}: {len(out)} proteins -> {n_clu} global nr30 clusters")
    return out


# ----------------------------- [4] SELECTION LOGIC -----------------------------
def build_nr30_rep_table(pool_df: pd.DataFrame, seed_offset: int) -> pd.DataFrame:
    """Pick 1 deterministic best-annotated representative per global MMseqs2 cluster."""
    rng = step_rng(seed_offset)
    df = pool_df.copy()
    # Prefer annotated representatives (has Pfam + Gene3D/SUPFAM/InterPro), break ties deterministically via rng
    df["_annot_score"] = (
        (df["pfam_ids"] != "").astype(int) * 4
        + (df["gene3d_h"] != "").astype(int) * 2
        + (df["supfam_ids"] != "").astype(int) * 2
        + (df["interpro_ids"] != "").astype(int) * 1
    )
    df["_tie"] = rng.random(len(df))
    reps = (
        df.sort_values(["mmseqs_cluster_id", "_annot_score", "_tie"], ascending=[True, False, True])
        .drop_duplicates(subset=["mmseqs_cluster_id"], keep="first")
        .drop(columns=["_annot_score", "_tie"])
        .reset_index(drop=True)
    )
    return reps


def get_primary_pfam(pfam_str: str) -> str:
    toks = [x for x in str(pfam_str).split(";") if x]
    return toks[0] if toks else ""


def get_superfam_keys(row) -> list[str]:
    keys = []
    for x in str(row["pfam_clans"]).split(";"):
        if x:
            keys.append(x)
    for x in str(row["gene3d_h"]).split(";"):
        if x:
            keys.append(x)
    for x in str(row["supfam_ids"]).split(";"):
        if x:
            keys.append(x)
    return sorted(set(keys))


def select_remote_cross_pfam(reps: pd.DataFrame, topo_label: str, used_acc: set[str], seed_offset: int) -> tuple[list[dict], set[str]]:
    """
    Select remote cross-Pfam superfamily positives:
    shared Pfam Clan / Gene3D H-group / SUPFAM, >=2 distinct primary Pfams, >=2 nr30 members each.
    """
    rng = step_rng(seed_offset)
    # Build superfamily -> primary_pfam -> list of row indices (single-Pfam proteins preferred for clean pairing)
    sub = reps[reps["pfam_ids"] != ""].copy()
    sub["_primary_pfam"] = sub["pfam_ids"].map(get_primary_pfam)

    sf_to_pfam = defaultdict(lambda: defaultdict(list))
    for idx, row in sub.iterrows():
        pf = row["_primary_pfam"]
        # Use single primary Pfam proteins to avoid multi-domain Pfam overlap ambiguity
        if len([x for x in str(row["pfam_ids"]).split(";") if x]) != 1:
            continue
        for sk in get_superfam_keys(row):
            sf_to_pfam[sk][pf].append(idx)

    # Candidate superfamilies with >=2 distinct Pfams having >=2 nr30 members
    cands = []
    for sk, pdict in sf_to_pfam.items():
        elig_pfams = {pf: idxs for pf, idxs in pdict.items() if len(idxs) >= 2}
        if len(elig_pfams) >= 2:
            # Score: prioritize Gene3D/SUPFAM (structural superfamilies) + breadth of Pfams
            sf_prio = 2 if (sk.startswith("G3DSA:") or sk.startswith("SSF")) else 1
            n_total = sum(min(len(v), REMOTE_MAX_PROTS_PER_PFAM) for v in elig_pfams.values())
            cands.append((sf_prio, len(elig_pfams), n_total, sk, elig_pfams))

    cands.sort(key=lambda x: (x[0], x[1], x[2], x[3]), reverse=True)
    used_pfams = set()
    selected = []
    n_sf_kept = 0

    for _, _, _, sk, elig_pfams in cands:
        if n_sf_kept >= REMOTE_MAX_SFAMS_PER_TOPO:
            break
        # Pick Pfams not yet consumed by earlier superfamilies so superfamilies remain independent
        avail_pfs = [pf for pf in sorted(elig_pfams.keys()) if pf not in used_pfams]
        # Filter unused accessions
        avail_pfs_clean = []
        for pf in avail_pfs:
            clean_idxs = [i for i in elig_pfams[pf] if sub.loc[i, "uniprot_acc"] not in used_acc]
            if len(clean_idxs) >= 2:
                avail_pfs_clean.append((pf, clean_idxs))
        if len(avail_pfs_clean) < 2:
            continue

        # Sort by available size descending (tie-break randomized)
        avail_pfs_clean.sort(key=lambda kv: (-len(kv[1]), rng.random()))
        picked_pfs = avail_pfs_clean[:REMOTE_MAX_PFAMS_PER_SFAM]
        n_sf_kept += 1
        for pf, idxs in picked_pfs:
            used_pfams.add(pf)
            idxs_shuf = list(idxs)
            rng.shuffle(idxs_shuf)
            for i in idxs_shuf[:REMOTE_MAX_PROTS_PER_PFAM]:
                row_d = sub.loc[i].drop(labels=["_primary_pfam"]).to_dict()
                acc = row_d["uniprot_acc"]
                used_acc.add(acc)
                row_d.update({
                    "role": "POS_REMOTE",
                    "tier": f"POS_REMOTE_{topo_label}",
                    "topo_class": topo_label,
                    "pos_subarch": topo_label,
                    "pos_family": pf,
                    "remote_superfam": sk,
                    "primary_pfam": pf,
                })
                selected.append(row_d)

    print(f"  [POS_REMOTE] {topo_label:<12}: superfamilies={n_sf_kept:2d} | proteins={len(selected):3d} | unique_pfams={len(used_pfams):2d}")
    return selected, used_acc


def select_within_pfam_positives(
    reps: pd.DataFrame,
    topo_label: str,
    used_acc: set[str],
    clan_map: dict,
    seed_offset: int,
    arch_filter: str = "ALL",
) -> tuple[list[dict], set[str]]:
    """
    Select mutually independent-Clan Pfam families with >= WITHIN_MIN_NR30 unused nr30 members.
    For 1-TM, arch_filter splits families objectively into '1TM_Helical' vs '1TM_ExtDomain'.
    """
    rng = step_rng(seed_offset)
    sub = reps[(reps["pfam_ids"] != "") & (~reps["uniprot_acc"].isin(used_acc))].copy()
    sub["_primary_pfam"] = sub["pfam_ids"].map(get_primary_pfam)

    pfam_groups = []
    for pf, g in sub.groupby("_primary_pfam"):
        if len(g) < WITHIN_MIN_NR30:
            continue
        med_len = float(g["seq_len"].median())
        med_tmf = float(g["tm_aa_frac"].median())
        if arch_filter == "1TM_Helical":
            if not (med_len <= 145.0 or med_tmf >= 0.16):
                continue
        elif arch_filter == "1TM_ExtDomain":
            if not (med_len > 145.0 and med_tmf < 0.16):
                continue
        cl = clan_map.get(pf, f"NOCLAN_{pf}")
        pfam_groups.append((len(g), pf, cl, med_len, med_tmf, g))

    # Prioritize larger independent families (more pairs/power, lower single-pair distortion)
    pfam_groups.sort(key=lambda x: (-x[0], x[1]))
    used_clans = set()
    selected = []
    n_fams = 0
    subarch = arch_filter if arch_filter != "ALL" else topo_label

    for _, pf, cl, med_len, med_tmf, g in pfam_groups:
        if n_fams >= WITHIN_MAX_FAMS_PER_STRATUM:
            break
        if cl in used_clans:
            continue
        # Ensure all picked members remain unused
        g_clean = g[~g["uniprot_acc"].isin(used_acc)]
        if len(g_clean) < WITHIN_MIN_NR30:
            continue
        used_clans.add(cl)
        n_fams += 1
        pick_n = min(len(g_clean), WITHIN_MAX_PER_FAM)
        idxs = rng.choice(len(g_clean), size=pick_n, replace=False)
        for idx in idxs:
            row_d = g_clean.iloc[idx].drop(labels=["_primary_pfam"]).to_dict()
            used_acc.add(row_d["uniprot_acc"])
            row_d.update({
                "role": "POS_WITHIN",
                "tier": f"POS_WITHIN_{subarch}",
                "topo_class": topo_label,
                "pos_subarch": subarch,
                "pos_family": pf,
                "remote_superfam": cl if cl.startswith("CL") else "",
                "primary_pfam": pf,
            })
            selected.append(row_d)

    print(
        f"  [POS_WITHIN] {subarch:<13}: eligible={len(pfam_groups):3d} -> "
        f"selected_fams={n_fams:2d} | proteins={len(selected):3d}"
    )
    return selected, used_acc


def select_length_balanced_negatives(
    reps: pd.DataFrame,
    neg_tier: str,
    topo_label: str,
    target_per_bin: int,
    used_acc: set[str],
    seed_offset: int,
) -> tuple[list[dict], set[str]]:
    """
    Select annotated-only negative controls balanced across 3 length bins and ~60% Eukaryota / 40% Prok.
    Prefers distinct Pfam/Clan/Gene3D/SUPFAM annotation keys to minimize intra-negative redundancy.
    """
    rng = step_rng(seed_offset)
    pool = reps[(reps["has_annot"] == 1) & (~reps["uniprot_acc"].isin(used_acc))].copy()
    selected = []
    seen_super = set()

    for bname, _, _ in LENGTH_BINS:
        bp = pool[pool["len_bin"] == bname].copy()
        if len(bp) == 0:
            print(f"  [NEG] {neg_tier:<8} {bname:<13}: pool=  0 -> picked=  0")
            continue

        target_euk = int(round(target_per_bin * 0.60))
        target_prok = target_per_bin - target_euk

        def pick_from_sub(df_sub: pd.DataFrame, need: int) -> list[dict]:
            if need <= 0 or len(df_sub) == 0:
                return []
            order = rng.permutation(len(df_sub))
            pass1, pass2 = [], []
            for pos in order:
                rd = df_sub.iloc[pos].to_dict()
                if rd["uniprot_acc"] in used_acc:
                    continue
                keys = get_superfam_keys(rd)
                if not keys:
                    keys = [get_primary_pfam(rd["pfam_ids"]) or rd["interpro_ids"]]
                if all(k not in seen_super for k in keys):
                    pass1.append((rd, keys))
                else:
                    pass2.append((rd, keys))
            chosen = []
            for rd, keys in (pass1 + pass2):
                if len(chosen) >= need:
                    break
                if rd["uniprot_acc"] in used_acc:
                    continue
                used_acc.add(rd["uniprot_acc"])
                seen_super.update(k for k in keys if k)
                chosen.append(rd)
            return chosen

        euk_sub = bp[bp["superkingdom"] == "Eukaryota"]
        prok_sub = bp[bp["superkingdom"].isin(["Bacteria", "Archaea"])]
        got_euk = pick_from_sub(euk_sub, target_euk)
        got_prok = pick_from_sub(prok_sub, target_prok)
        got = got_euk + got_prok
        # Backfill within same length bin if one kingdom ran short
        if len(got) < target_per_bin:
            got += pick_from_sub(bp, target_per_bin - len(got))

        for rd in got:
            rd.update({
                "role": "NEG_REF",
                "tier": neg_tier,
                "topo_class": topo_label,
                "pos_subarch": "NONE",
                "pos_family": "NONE",
                "remote_superfam": "",
                "primary_pfam": get_primary_pfam(rd["pfam_ids"]),
            })
            selected.append(rd)
        print(
            f"  [NEG] {neg_tier:<8} {bname:<13}: pool={len(bp):4d} -> "
            f"picked={len(got):3d} (Euk={sum(1 for x in got if x['superkingdom']=='Eukaryota')}, "
            f"Prok={sum(1 for x in got if x['superkingdom']!='Eukaryota')})"
        )
    return selected, used_acc


# ----------------------------- [5] AFDB FETCH & TM-SPAN RETENTION -----------------------------
def parse_spans_str(spans_str: str) -> list[tuple[int, int]]:
    out = []
    for tok in str(spans_str or "").split(";"):
        if "-" in tok:
            a, b = tok.split("-", 1)
            out.append((int(a), int(b)))
    return out


def fetch_and_prep_afdb(row: dict) -> tuple[str, dict | None, str]:
    acc = row["uniprot_acc"]
    rec_id = f"{row['tier']}__{acc}"
    cif_p = CIF_DIR / f"AF-{acc}.cif"
    old_cif = OLD_CIF_CACHE / f"AF-{acc}.cif"
    status = "reused_local"

    if not (cif_p.exists() and cif_p.stat().st_size > 500):
        if old_cif.exists() and old_cif.stat().st_size > 500:
            shutil.copy2(old_cif, cif_p)
            status = "copied_old_cache"
        else:
            # Try AFDB v6 direct URL first, then v4, then prediction API fallback (polite jitter)
            fetched = False
            for ver in ("v6", "v4"):
                ver_url = f"https://alphafold.ebi.ac.uk/files/AF-{acc}-F1-model_{ver}.cif"
                try:
                    time.sleep(0.15)
                    req = urllib.request.Request(ver_url, headers={"User-Agent": USER_AGENT})
                    with urllib.request.urlopen(req, timeout=30) as resp:
                        cif_p.write_bytes(resp.read())
                    fetched = True
                    status = f"downloaded_{ver}"
                    break
                except Exception:
                    pass
            if not fetched:
                try:
                    time.sleep(0.15)
                    api_raw = http_get_bytes(f"https://alphafold.ebi.ac.uk/api/prediction/{acc}", timeout=30, retries=4)
                    js = json.loads(api_raw.decode("utf-8"))
                    if isinstance(js, list) and js and js[0].get("cifUrl"):
                        cif_bytes = http_get_bytes(js[0]["cifUrl"], timeout=30, retries=4)
                        cif_p.write_bytes(cif_bytes)
                        fetched = True
                        status = "downloaded_api"
                except Exception as exc:
                    return ("miss_afdb", None, f"{acc}: {exc}")
            if not fetched:
                return ("miss_afdb", None, f"{acc}: no cifUrl")

    try:
        struct = MMCIFParser(QUIET=True).get_structure(acc, str(cif_p))
        model = next(struct.get_models())
        ch = next(model.get_chains())
        res_list = [r for r in ch if r.id[0] == " " and "CA" in r]
        if len(res_list) < 40:
            return ("too_short_cif", None, f"{acc}: n_res={len(res_list)}")

        plddts = np.array([float(r["CA"].get_bfactor()) for r in res_list], dtype=np.float64)
        if plddts.max() <= 1.05:
            plddts *= 100.0
        good = np.where(plddts >= 50.0)[0]
        if len(good) >= 35:
            lo_idx, hi_idx = int(good[0]), int(good[-1])
            trim_applied = 1
        else:
            lo_idx, hi_idx = 0, len(res_list) - 1
            trim_applied = 0

        kept_res = res_list[lo_idx:hi_idx + 1]
        keep_ids = {r.id for r in kept_res}
        trim_nums = [int(r.id[1]) for r in kept_res]
        trim_start_res, trim_end_res = min(trim_nums), max(trim_nums)
        trim_num_set = set(trim_nums)
        trim_plddts = plddts[lo_idx:hi_idx + 1]

        # Exact UniProt TRANSMEM span retention check
        spans = parse_spans_str(row["tm_spans"])
        if spans:
            tm_set = set()
            for st, en in spans:
                tm_set.update(range(st, en + 1))
            tm_total = len(tm_set)
            tm_kept = len(tm_set.intersection(trim_num_set))
            tm_ret_frac = round(tm_kept / max(tm_total, 1), 4)
            tm_intact = int(tm_ret_frac >= 0.80)
        else:
            tm_total, tm_kept, tm_ret_frac, tm_intact = 0, 0, 1.0, 1

        pdb_f = PDB_FULL_DIR / f"{rec_id}.pdb"
        pdb_t = PDB_TRIM_DIR / f"{rec_id}.pdb"

        class Sel:
            def __init__(self, allowed):
                self.allowed = allowed
            def accept_model(self, m):
                return m.id == model.id
            def accept_chain(self, c):
                return c.id == ch.id
            def accept_residue(self, r):
                if r.id[0] != " " or "CA" not in r:
                    return False
                return True if self.allowed is None else (r.id in self.allowed)
            def accept_atom(self, a):
                return True

        io = PDBIO()
        io.set_structure(struct)
        if not pdb_f.exists():
            io.save(str(pdb_f), Sel(None))
        if not pdb_t.exists():
            io.save(str(pdb_t), Sel(keep_ids))

        n_full, n_trim = len(res_list), len(kept_res)
        out = dict(row)
        out.update({
            "record_id": rec_id,
            "cif_path": str(cif_p),
            "pdb_full": str(pdb_f),
            "pdb_trim": str(pdb_t),
            "n_res_full": n_full,
            "n_res_trim": n_trim,
            "trim_applied": trim_applied,
            "trim_frac": round(1.0 - n_trim / max(n_full, 1), 4),
            "trim_start_res": trim_start_res,
            "trim_end_res": trim_end_res,
            "mean_plddt_full": round(float(plddts.mean()), 2),
            "mean_plddt_trim": round(float(trim_plddts.mean()), 2),
            "frac_plddt_lt50_full": round(float((plddts < 50.0).mean()), 4),
            "frac_plddt_ge70_trim": round(float((trim_plddts >= 70.0).mean()), 4),
            "tm_res_total": tm_total,
            "tm_res_retained": tm_kept,
            "tm_retained_frac": tm_ret_frac,
            "tm_intact": tm_intact,
            "fetch_status": status,
        })
        return (status, out, "")
    except Exception as exc:
        return ("parse_error", None, f"{acc}: {exc}")


# ----------------------------- MAIN -----------------------------
def main():
    for d in [OUT_DIR, SNAP_DIR, CIF_DIR, PDB_FULL_DIR, PDB_TRIM_DIR, CLU_DIR]:
        d.mkdir(parents=True, exist_ok=True)

    print("=== [0/5] ENVIRONMENT & PFAM CLAN MAP ===")
    mm_ver = subprocess.check_output([MMSEQS_BIN, "version"], text=True).strip()
    print(f"Python={sys.version.split()[0]} | MMseqs2={mm_ver} | SEED_BASE={SEED_BASE}")
    clan_map, total_pfam_rows, cl_pfam_rows = ensure_pfam_clan_map()

    print("\n=== [1/5] IMMUTABLE UNIPROT SWISS-PROT SNAPSHOTS (45-250 aa, AFDB) ===")
    tm_tsv = fetch_tm_snapshot()
    sol_tsv = fetch_soluble_snapshot()

    print("\n=== [2/5] STRICT PARSING & 5-LAYER ANNOTATION EXTRACTION ===")
    tm_df, tm_rej = parse_uniprot_tsv(tm_tsv, expect_tm=True, clan_map=clan_map)
    sol_df, sol_rej = parse_uniprot_tsv(sol_tsv, expect_tm=False, clan_map=clan_map)
    print(f"TM parsed={len(tm_df)} | rejected={tm_rej}")
    print(f"0-TM parsed={len(sol_df)} | rejected={sol_rej}")

    pools = {
        "0TM": sol_df.copy().reset_index(drop=True),
        "1TM": tm_df[tm_df["n_tm"] == 1].copy().reset_index(drop=True),
        "2TM": tm_df[tm_df["n_tm"] == 2].copy().reset_index(drop=True),
        "4TM": tm_df[tm_df["n_tm"] >= 4].copy().reset_index(drop=True),
    }
    print("\n--- Raw Pool Breakdown (topology x length_bin x superkingdom) ---")
    for pname, pdf in pools.items():
        ct = pd.crosstab(pdf["len_bin"], pdf["superkingdom"])
        print(f"Pool {pname} (n={len(pdf)}):\n{ct.to_string()}")

    print("\n=== [3/5] GLOBAL CROSS-UNIVERSE MMSEQS2 30% CLUSTERING ===")
    rep_tables = {}
    for idx_p, pname in enumerate(["0TM", "1TM", "2TM", "4TM"]):
        clu_df = cluster_pool_global(pools[pname], pname)
        rep_tables[pname] = build_nr30_rep_table(clu_df, seed_offset=10 + idx_p)

    print("\n=== [4/5] SELECTION (POS_REMOTE -> POS_WITHIN -> LENGTH-BALANCED NEG) ===")
    used_acc: set[str] = set()
    all_selected = []

    # 4a) Remote cross-Pfam superfamily positives (first, to maximize twilight-zone superfamily coverage)
    for idx_p, (pname, tlbl) in enumerate([("1TM", "1TM"), ("2TM", "2TM"), ("4TM", "Polytopic4TM")]):
        sel_r, used_acc = select_remote_cross_pfam(rep_tables[pname], tlbl, used_acc, seed_offset=100 + idx_p)
        all_selected.extend(sel_r)

    # 4b) Within-Pfam independent-Clan positives (>=6 nr30 members/family)
    sel_w, used_acc = select_within_pfam_positives(rep_tables["1TM"], "1TM", used_acc, clan_map, 201, "1TM_Helical")
    all_selected.extend(sel_w)
    sel_w, used_acc = select_within_pfam_positives(rep_tables["1TM"], "1TM", used_acc, clan_map, 202, "1TM_ExtDomain")
    all_selected.extend(sel_w)
    sel_w, used_acc = select_within_pfam_positives(rep_tables["2TM"], "2TM", used_acc, clan_map, 203, "ALL")
    all_selected.extend(sel_w)
    sel_w, used_acc = select_within_pfam_positives(rep_tables["4TM"], "Polytopic4TM", used_acc, clan_map, 204, "ALL")
    all_selected.extend(sel_w)

    # 4c) Annotated-only, length-balanced negative controls
    for idx_p, (neg_tier, pname, tlbl) in enumerate([
        ("NEG_0TM", "0TM", "0TM"),
        ("NEG_1TM", "1TM", "1TM"),
        ("NEG_2TM", "2TM", "2TM"),
        ("NEG_4TM", "4TM", "Polytopic4TM"),
    ]):
        sel_n, used_acc = select_length_balanced_negatives(
            rep_tables[pname], neg_tier, tlbl, NEG_TARGETS[neg_tier], used_acc, seed_offset=300 + idx_p
        )
        all_selected.extend(sel_n)

    print(f"\nTotal candidates queued for AFDB CIF acquisition: {len(all_selected)}")
    # Assert uniqueness before download
    accs_check = [r["uniprot_acc"] for r in all_selected]
    assert len(accs_check) == len(set(accs_check)), "Duplicate UniProt accession in selection!"

    print("\n=== [5/5] PARALLEL AFDB CIF FETCH, TRIMMING & TM-SPAN RETENTION AUDIT ===")
    status_counts = Counter()
    failures = []
    prepped = []
    with ThreadPoolExecutor(max_workers=4) as ex:
        futs = [ex.submit(fetch_and_prep_afdb, r) for r in all_selected]
        for k, fut in enumerate(as_completed(futs), 1):
            st, rec, err = fut.result()
            status_counts[st] += 1
            if rec is not None:
                prepped.append(rec)
            elif err:
                failures.append((st, err))
            if k % 200 == 0 or k == len(all_selected):
                print(f"  Progress: {k}/{len(all_selected)} | ok={len(prepped)} | miss/err={len(failures)}")

    print("Fetch status breakdown:", dict(status_counts))
    if failures:
        print(f"First {min(5, len(failures))} failure samples:")
        for st, err in failures[:5]:
            print(f"  [{st}] {err}")
    fail_log = OUT_DIR / "V2_03d_01_fetch_failures.tsv"
    with fail_log.open("w", encoding="utf-8") as fh:
        fh.write("status\tdetail\n")
        for st, err in failures:
            fh.write(f"{st}\t{err}\n")

    mdf = pd.DataFrame(prepped).sort_values(["role", "tier", "uniprot_acc"]).reset_index(drop=True)
    # Drop full amino-acid sequence from main manifest to keep it tidy (exact seq is in snapshot TSV)
    mdf_save = mdf.drop(columns=["seq"])
    assert mdf_save["record_id"].nunique() == len(mdf_save), "Duplicate record_id!"
    assert mdf_save["uniprot_acc"].nunique() == len(mdf_save), "Duplicate uniprot_acc!"
    man_csv = OUT_DIR / "V2_03d_master_manifest.csv"
    mdf_save.to_csv(man_csv, index=False)

    print("\n================ V2.03d_01 FINAL INVENTORY SUMMARY ================")
    inv = mdf_save.groupby(["role", "tier", "pos_subarch"], as_index=False).agg(
        n_prots=("uniprot_acc", "count"),
        n_fams=("pos_family", "nunique"),
        med_len_trim=("n_res_trim", "median"),
        med_plddt_trim=("mean_plddt_trim", "median"),
        tm_intact_n=("tm_intact", "sum"),
        tm_lost_n=("tm_intact", lambda s: int((s == 0).sum())),
    )
    print(inv.to_string(index=False))

    print("\n--- Negative Controls Length-Bin Balance ---")
    neg_only = mdf_save[mdf_save["role"] == "NEG_REF"]
    print(pd.crosstab(neg_only["tier"], neg_only["len_bin"]).to_string())

    print("\n--- Remote Superfamily Coverage (Strict Cross-Pfam Eligible) ---")
    rem = mdf_save[mdf_save["role"] == "POS_REMOTE"]
    rem_elig = 0
    for (tc, sf), g in rem.groupby(["topo_class", "remote_superfam"]):
        pf_counts = g["primary_pfam"].value_counts()
        if len(pf_counts) >= 2:
            n_cross = sum(
                int(pf_counts.iloc[i] * pf_counts.iloc[j])
                for i in range(len(pf_counts)) for j in range(i + 1, len(pf_counts))
            )
            rem_elig += n_cross
            print(f"  {tc:<12} {sf:<18} | pfams={len(pf_counts)} | prots={len(g):2d} | cross_pfam_pairs={n_cross:3d}")
    print(f"Total ready POS_REMOTE cross-Pfam pairs: {rem_elig}")

    # Write full reproducibility metadata + SHA-256 (INCLUDING this script and both snapshots!)
    meta_json = OUT_DIR / "V2_03d_01_run_metadata.json"
    meta_json.write_text(json.dumps({
        "python": sys.version,
        "mmseqs_version": mm_ver,
        "seed_base": SEED_BASE,
        "pfam_total_rows": total_pfam_rows,
        "pfam_with_clan_rows": cl_pfam_rows,
        "tm_rejections": tm_rej,
        "sol_rejections": sol_rej,
        "fetch_status_counts": dict(status_counts),
        "total_ready_structures": int(len(mdf_save)),
        "total_tm_intact": int(mdf_save["tm_intact"].sum()),
        "total_tm_lost_after_trim": int((mdf_save["tm_intact"] == 0).sum()),
    }, indent=2), encoding="utf-8")

    sha_tsv = OUT_DIR / "V2_03d_01_SHA256.tsv"
    to_hash = [Path(__file__).resolve(), CLAN_GZ, tm_tsv, sol_tsv, man_csv, fail_log, meta_json]
    with sha_tsv.open("w", encoding="utf-8") as fh:
        for p in to_hash:
            if p.exists():
                rel = p.relative_to(NEW_ROOT) if NEW_ROOT in p.parents else p
                fh.write(f"{sha256_file(p)}\t{rel}\n")

    print(f"\n[DONE] Manifest: {man_csv}")
    print(f"[DONE] SHA-256 (incl. script + snapshots): {sha_tsv}")


if __name__ == "__main__":
    main()
