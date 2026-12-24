#!/usr/bin/env python3
"""
V2_04_03_build_frozen_spikein_and_decoy_manifests.py
Strictly NON-INFERENTIAL E5 spike-in manifest builder (ZERO Foldseek/MMseqs similarity searches!).

Builds and hashes before the public GitHub Release / Zenodo DOI tag (SAP v3.1.3, E5):
  Part 1 (Viral Spike-In, BFVD v3 confirmatory 99% nr30 pool):
    - Curates up to 12 ICTV/literature-documented viral superfamilies (assert >=10 sfams, >=50 pairs)
      strictly from pLDDT >= 70.0 & ColabFold models, excluding pilot 1% reps and 'polyprotein' entries,
      within tight length bounds, enforcing distinct taxid + distinct genus token (<=6 reps/sfam, seed=20260405).
    - Outputs:
        * V2_04_spikein_viral_manifest.csv
        * V2_04_spikein_viral_pairs.csv
        * V2_04_spikein_exclude_from_decoys.txt
  Part 2 (Tier-B Cellular 4-TM Calibration Spike-In, frozen Part I POS_REMOTE_Polytopic4TM):
    - Selects >=5 cross-Pfam 4-TM superfamilies and >=25 cross-Pfam pairs (tm_intact==1, length<=220 aa,
      primary_pfam_1 != primary_pfam_2), extracting full-length sequences for local A4000 colabfold_batch.
    - Outputs:
        * V2_04_spikein_tierB_cellular_manifest.csv
        * V2_04_spikein_tierB_cellular.fasta
  Part 3 (SHA-256 & Version Manifest Update):
    - Writes V2_04_03_spikein_SHA256.tsv and updates V2_04_version_manifest.json.
"""

import csv
import hashlib
import itertools
import json
import re
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

# ----------------------------- PATHS & CONSTANTS -----------------------------
NEW_ROOT = Path("/data/em_bioinfo/duplornaviricota_cross_order")
UNPACK_DIR = Path("/data/em_bioinfo/databases/bfvd/unpacked")
META_TSV = UNPACK_DIR / "bfvd_v3_metadata.tsv"

OUT_ROOT = NEW_ROOT / "v2_04_bfvd_preregistered"
PREP_DIR = OUT_ROOT / "prep"
CLU_TSV = PREP_DIR / "bfvd_v3_nr30_cascaded_clusters.tsv"
PILOT_TSV = PREP_DIR / "V2_04_pilot_1pct_nr30.tsv"
MANIFEST_JSON = OUT_ROOT / "V2_04_version_manifest.json"

PART1_BASE = NEW_ROOT / "v2_03_definitive_benchmark"
PAIRS_CSV = PART1_BASE / "eval_ablation/V2_03d_02_all_pairs_ablation.csv"
MAN_R4 = PART1_BASE / "eval_r1_r7/V2_03e_manifest_r4_audited.csv"

SEED = 20260405
MAX_REPS_PER_SFAM = 6
MIN_REPS_PER_SFAM = 3
MIN_SFAMS = 10
MIN_VIRAL_PAIRS = 50

TIERB_MAX_LEN = 220
TIERB_MIN_SFAMS = 5
TIERB_MIN_PAIRS = 25
TIERB_MAX_PAIRS_PER_SFAM = 10

AA3_TO_1 = {
    "ALA": "A", "ARG": "R", "ASN": "N", "ASP": "D", "CYS": "C",
    "GLN": "Q", "GLU": "E", "GLY": "G", "HIS": "H", "ILE": "I",
    "LEU": "L", "LYS": "K", "MET": "M", "PHE": "F", "PRO": "P",
    "SER": "S", "THR": "T", "TRP": "W", "TYR": "Y", "VAL": "V",
}

EXCLUDE_NAME_KW = ("polyprotein", "fragment", "partial", "hypothetical", "uncharacterized", "putative non-structural", "fusion of")

# 12 ICTV / literature-documented viral hallmark superfamilies
VIRAL_SFAM_SPECS = [
    {
        "sfam_id": "SF01_RdRp",
        "label": "Right-handed RNA-dependent RNA polymerase (Riboviria)",
        "len_min": 400, "len_max": 1200,
        "include_re": r"\b(rna[- ]directed rna polymerase|rna[- ]dependent rna polymerase|rdrp)\b",
        "exclude_re": r"\b(subunit|pb1-f2|pb2|pa|cap-binding|methyltransferase|capping|helicase|vp3|matrix)\b",
        "truth_source": "Koonin et al., MMBR 2020 (doi:10.1128/MMBR.00061-19); ICTV VMR",
        "is_membrane_class": False,
    },
    {
        "sfam_id": "SF02_ClassII_Fusion",
        "label": "Class II membrane fusion glycoprotein (Flavi/Alpha/Bunya)",
        "len_min": 380, "len_max": 580,
        "include_re": r"\b(envelope glycoprotein e1|glycoprotein e1|envelope protein e|envelope glycoprotein g[nc])\b",
        "exclude_re": r"\b(e2|ns1|ns2|precursor|peplomer|matrix|spike|neuraminidase|hemagglutinin)\b",
        "truth_source": "Modis, Annu Rev Virol 2014 (doi:10.1146/annurev-virology-031413-085432); ICTV VMR",
        "is_membrane_class": True,
    },
    {
        "sfam_id": "SF03_HK97_MCP",
        "label": "HK97-fold major capsid protein (Duplodnaviria)",
        "len_min": 270, "len_max": 480,
        "include_re": r"\b(major capsid protein|capsid protein gp[0-9]+|hk97|head protein)\b",
        "exclude_re": r"\b(scaffold|portal|minor|tail|baseplate|decoration|fiber|terminase|double jelly)\b",
        "truth_source": "Krupovic & Koonin, PNAS 2017 (doi:10.1073/pnas.1621061114); Koonin et al., MMBR 2020",
        "is_membrane_class": False,
    },
    {
        "sfam_id": "SF04_DJR_MCP",
        "label": "Double jelly-roll major capsid protein (Varidnaviria)",
        "len_min": 180, "len_max": 520,
        "include_re": r"\b(hexon|major coat protein p3|double jelly[- ]roll|major capsid protein p3|vp54|capsid protein v52)\b",
        "exclude_re": r"\b(hexon-associated|penton|fiber|minor|scaffold|protease|assembly)\b",
        "truth_source": "Krupovic & Koonin, PNAS 2017 (doi:10.1073/pnas.1621061114); ICTV VMR",
        "is_membrane_class": False,
    },
    {
        "sfam_id": "SF05_SJR_Capsid",
        "label": "Single jelly-roll capsid protein (Monodnaviria / Riboviria)",
        "len_min": 150, "len_max": 360,
        "include_re": r"\b(coat protein|capsid protein vp1|capsid protein cp|vp1)\b",
        "exclude_re": r"\b(replicase|replication|movement|minor|l1|l2|vp1u|polymerase|rdrp|matrix|precursor|p1-p2)\b",
        "truth_source": "Krupovic & Koonin, PNAS 2017 (doi:10.1073/pnas.1621061114); Koonin et al., MMBR 2020",
        "is_membrane_class": False,
    },
    {
        "sfam_id": "SF06_SF3_Helicase",
        "label": "Superfamily 3 helicase / AAA+ replicase domain",
        "len_min": 250, "len_max": 680,
        "include_re": r"\b(helicase|ns3 helicase|replication protein e1|large t antigen|rep protein|ns1)\b",
        "exclude_re": r"\b(protease|methyltransferase|rdrp|polymerase|capsid|coat|vp1|spike|glycoprotein|peptidase)\b",
        "truth_source": "Koonin et al., MMBR 2020 (doi:10.1128/MMBR.00061-19); ICTV VMR",
        "is_membrane_class": False,
    },
    {
        "sfam_id": "SF07_Chymo_Protease",
        "label": "Chymotrypsin-like / 3C-like viral protease",
        "len_min": 160, "len_max": 360,
        "include_re": r"\b(3c[- ]like proteinase|3c proteinase|3c protease|main protease|mpro|chymotrypsin[- ]like protease|nsp5)\b",
        "exclude_re": r"\b(helicase|polymerase|rdrp|papain|plpro|capsid|matrix)\b",
        "truth_source": "Koonin et al., MMBR 2020 (doi:10.1128/MMBR.00061-19); Gorbalenya et al., Virology 1989",
        "is_membrane_class": False,
    },
    {
        "sfam_id": "SF08_DNA_Pol_B",
        "label": "Family B DNA polymerase",
        "len_min": 600, "len_max": 1300,
        "include_re": r"\b(dna polymerase|family b dna polymerase|dna-directed dna polymerase)\b",
        "exclude_re": r"\b(rna|subunit|processivity|accessory|helicase|primase|polymerase a|family a|pol i)\b",
        "truth_source": "Koonin et al., MMBR 2020 (doi:10.1128/MMBR.00061-19); ICTV VMR",
        "is_membrane_class": False,
    },
    {
        "sfam_id": "SF09_Integrase_RNaseH",
        "label": "DDE integrase / retroviral-like RNase H fold",
        "len_min": 200, "len_max": 450,
        "include_re": r"\b(integrase|ribonuclease h|rnase h)\b",
        "exclude_re": r"\b(reverse transcriptase|pol|gag|helicase|protease|excisionase|recombinase)\b",
        "truth_source": "Koonin et al., MMBR 2020 (doi:10.1128/MMBR.00061-19); ICTV VMR",
        "is_membrane_class": False,
    },
    {
        "sfam_id": "SF10_Capping_MTase",
        "label": "SAM-dependent viral mRNA capping methyltransferase",
        "len_min": 200, "len_max": 450,
        "include_re": r"\b(methyltransferase|2'-o-methyltransferase|guanylyltransferase|capping enzyme|nsp16)\b",
        "exclude_re": r"\b(rdrp|polymerase|helicase|protease|dna methyltransferase|cytosine|adenine|dam|dcm)\b",
        "truth_source": "Koonin et al., MMBR 2020 (doi:10.1128/MMBR.00061-19); ICTV VMR",
        "is_membrane_class": False,
    },
    {
        "sfam_id": "SF11_ClassI_Fusion",
        "label": "Class I membrane fusion protein (hemagglutinin / fusion F / envelope GP)",
        "len_min": 420, "len_max": 700,
        "include_re": r"\b(hemagglutinin|fusion glycoprotein|fusion protein f|envelope glycoprotein gp)\b",
        "exclude_re": r"\b(neuraminidase|esterase|matrix|nucleoprotein|polymerase|ns1|non-structural|receptor-binding|vp4)\b",
        "truth_source": "Modis, Annu Rev Virol 2014 (doi:10.1146/annurev-virology-031413-085432); ICTV VMR",
        "is_membrane_class": True,
    },
    {
        "sfam_id": "SF12_dUTPase_Trimer",
        "label": "Trimeric viral dUTPase (jelly-roll / beta-barrel fold)",
        "len_min": 120, "len_max": 260,
        "include_re": r"\b(dutpase|deoxyuridine 5'-triphosphate nucleotidohydrolase|dutp pyrophosphatase|dutp diphosphatase)\b",
        "exclude_re": r"\b(helicase|polymerase|kinase|synthetase|reductase)\b",
        "truth_source": "Koonin et al., MMBR 2020 (doi:10.1128/MMBR.00061-19); Baldo & McClure, J Virol 1999",
        "is_membrane_class": False,
    },
]


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 22), b""):
            h.update(chunk)
    return h.hexdigest()


def genus_token(taxname: str, taxid: str) -> str:
    tn = (taxname or "").strip()
    if tn and tn.upper() != "NA":
        tok = re.split(r"[\s_\-/]+", tn)[0].lower()
        tok = re.sub(r"[^a-z0-9]", "", tok)
        if len(tok) >= 3 and tok not in ("virus", "phage", "unclassified", "uncultured", "synthetic"):
            return tok
    return f"taxid_{taxid or 'unknown'}"


def load_pdb_ca_seq(pdb_path: Path) -> str:
    seq = []
    with pdb_path.open("r", encoding="utf-8", errors="ignore") as fh:
        for line in fh:
            if line.startswith("ATOM") and line[12:16].strip() == "CA":
                seq.append(AA3_TO_1.get(line[17:20].strip(), "A"))
    return "".join(seq)


def load_rep_set_and_pilot() -> tuple[set[str], set[str]]:
    if not CLU_TSV.exists():
        raise FileNotFoundError(
            f"Missing E3 cascaded cluster file: {CLU_TSV}. Run upgraded V2_04_02 first!"
        )
    if not PILOT_TSV.exists():
        raise FileNotFoundError(
            f"Missing pilot split file: {PILOT_TSV}. Run upgraded V2_04_02 first!"
        )
    pilot_reps = set()
    with PILOT_TSV.open("r", encoding="utf-8") as fh:
        next(fh, None)  # header
        for line in fh:
            ps = line.rstrip("\r\n").split("\t")
            if ps and ps[0]:
                pilot_reps.add(ps[0])

    # Load all unique nr30 cluster representatives from cascaded TSV
    nr30_reps = set()
    with CLU_TSV.open("r", encoding="utf-8", errors="replace") as fh:
        for line in fh:
            ps = line.rstrip("\r\n").split("\t")
            if len(ps) >= 2 and ps[0]:
                nr30_reps.add(ps[0])
    conf_reps = nr30_reps - pilot_reps
    print(f"  Loaded nr30 reps: total={len(nr30_reps):,} | pilot(1%)={len(pilot_reps):,} | confirmatory(99%)={len(conf_reps):,}")
    return conf_reps, pilot_reps


def build_viral_spikein(conf_reps: set[str], rng: np.random.Generator) -> tuple[pd.DataFrame, pd.DataFrame]:
    print("\n=== [1/3] CURATING E5 VIRAL SPIKE-IN (CONFIRMATORY 99%, HC COLABFOLD, NR30) ===")
    compiled = []
    for sp in VIRAL_SFAM_SPECS:
        compiled.append((
            sp,
            re.compile(sp["include_re"], re.IGNORECASE),
            re.compile(sp["exclude_re"], re.IGNORECASE),
        ))

    candidates: dict[str, list[dict]] = defaultdict(list)
    n_scanned, n_elig = 0, 0
    with META_TSV.open("r", encoding="utf-8", errors="replace") as fh:
        reader = csv.DictReader(fh, delimiter="\t")
        for r in reader:
            n_scanned += 1
            acc = (r.get("accession") or "").strip()
            if acc not in conf_reps:
                continue
            mdl = (r.get("model") or "").strip()
            if "colabfold" not in mdl.lower():
                continue
            try:
                plddt = float(r.get("plddt") or 0.0)
                length = int(float(r.get("length") or 0))
            except ValueError:
                continue
            if plddt < 70.0 or length <= 0:
                continue
            pname = (r.get("protein_name") or "").strip()
            if not pname or pname.upper() == "NA":
                continue
            p_lo = pname.lower()
            if any(kw in p_lo for kw in EXCLUDE_NAME_KW):
                continue
            n_elig += 1
            taxid = (r.get("taxid") or "").strip()
            taxname = (r.get("taxname") or "").strip()
            ictv_id = (r.get("ictv_id") or "").strip()
            hcat = (r.get("ictv_host_category") or "").strip()
            ptm = (r.get("ptm") or "").strip()
            basemsa = (r.get("basemsa") or "").strip()
            loganmsa = (r.get("loganmsa") or "").strip()

            for sp, inc_re, exc_re in compiled:
                if not (sp["len_min"] <= length <= sp["len_max"]):
                    continue
                if inc_re.search(pname) and not exc_re.search(pname):
                    candidates[sp["sfam_id"]].append({
                        "sfam_id": sp["sfam_id"],
                        "sfam_label": sp["label"],
                        "is_membrane_class": int(sp["is_membrane_class"]),
                        "truth_source": sp["truth_source"],
                        "accession": acc,
                        "protein_name": pname,
                        "length": length,
                        "plddt": round(plddt, 3),
                        "ptm": ptm,
                        "model": mdl,
                        "basemsa": basemsa,
                        "loganmsa": loganmsa,
                        "taxid": taxid,
                        "taxname": taxname,
                        "genus_token": genus_token(taxname, taxid),
                        "ictv_id": ictv_id,
                        "ictv_host_category": hcat,
                    })

    print(f"  Scanned {n_scanned:,} BFVD v3 rows | eligible HC ColabFold confirmatory nr30 named reps: {n_elig:,}")

    selected_rows = []
    pair_rows = []
    used_accs = set()
    sfam_summary = []

    for sp in VIRAL_SFAM_SPECS:
        sid = sp["sfam_id"]
        pool = [c for c in candidates[sid] if c["accession"] not in used_accs]
        # Deterministic sort before seeded sampling for full reproducibility
        pool.sort(key=lambda x: (-x["plddt"], x["accession"]))

        # Deduplicate to one highest-pLDDT rep per (genus_token) while ensuring unique taxid
        by_genus: dict[str, dict] = {}
        seen_taxid = set()
        # Shuffle deterministically using a seeded order after sorting so selection is diverse yet reproducible
        idx_order = rng.permutation(len(pool)).tolist() if pool else []
        for idx in idx_order:
            item = pool[idx]
            gt = item["genus_token"]
            tx = item["taxid"]
            if tx and tx != "NA" and tx in seen_taxid:
                continue
            if gt in by_genus:
                continue
            by_genus[gt] = item
            if tx and tx != "NA":
                seen_taxid.add(tx)

        uniq_pool = sorted(by_genus.values(), key=lambda x: x["accession"])
        # Prioritize entries with ICTV IDs when abundant, while keeping randomness reproducible
        with_ictv = [x for x in uniq_pool if x["ictv_id"] and x["ictv_id"] != "NA"]
        no_ictv = [x for x in uniq_pool if not (x["ictv_id"] and x["ictv_id"] != "NA")]
        chosen = []
        for bucket in (with_ictv, no_ictv):
            if len(chosen) >= MAX_REPS_PER_SFAM:
                break
            b_idx = rng.permutation(len(bucket)).tolist() if bucket else []
            for bi in b_idx:
                if len(chosen) >= MAX_REPS_PER_SFAM:
                    break
                chosen.append(bucket[bi])

        n_c = len(chosen)
        n_cand = len(pool)
        n_uniq_genus = len(uniq_pool)
        if n_c >= MIN_REPS_PER_SFAM:
            for item in chosen:
                used_accs.add(item["accession"])
                selected_rows.append(item)
            n_p = 0
            for a, b in itertools.combinations(sorted(chosen, key=lambda x: x["accession"]), 2):
                pair_rows.append({
                    "sfam_id": sid,
                    "is_membrane_class": int(sp["is_membrane_class"]),
                    "acc_1": a["accession"],
                    "acc_2": b["accession"],
                    "len_1": a["length"],
                    "len_2": b["length"],
                    "plddt_1": a["plddt"],
                    "plddt_2": b["plddt"],
                    "taxid_1": a["taxid"],
                    "taxid_2": b["taxid"],
                    "genus_1": a["genus_token"],
                    "genus_2": b["genus_token"],
                    "truth_source": sp["truth_source"],
                })
                n_p += 1
            status = "INCLUDED"
        else:
            n_p = 0
            status = "SKIPPED_LOW_DIVERSITY"

        sfam_summary.append((sid, n_cand, n_uniq_genus, n_c if status == "INCLUDED" else 0, n_p, status))
        print(f"  {sid:22s} | cand={n_cand:5d} | uniq_genus={n_uniq_genus:4d} | selected={n_c if status=='INCLUDED' else 0:2d} | pairs={n_p:2d} | {status}")

    spike_df = pd.DataFrame(selected_rows)
    pairs_df = pd.DataFrame(pair_rows)
    n_sfams = int(spike_df["sfam_id"].nunique()) if not spike_df.empty else 0
    n_pairs = len(pairs_df)
    assert n_sfams >= MIN_SFAMS, f"E5 assertion failed: only {n_sfams} viral superfamilies (< {MIN_SFAMS})"
    assert n_pairs >= MIN_VIRAL_PAIRS, f"E5 assertion failed: only {n_pairs} viral spike-in pairs (< {MIN_VIRAL_PAIRS})"
    print(f"  [PASS] E5 Viral Spike-In: {n_sfams} superfamilies, {len(spike_df)} unique nr30 reps, {n_pairs} pairs.")
    return spike_df, pairs_df


def build_tierB_cellular_spikein() -> tuple[pd.DataFrame, dict[str, str]]:
    print("\n=== [2/3] CURATING E5 TIER-B CELLULAR 4-TM CALIBRATION SPIKE-IN (FROZEN PART I) ===")
    mdf_all = pd.read_csv(MAN_R4)
    mdf = mdf_all[mdf_all["tm_intact"] == 1].copy()
    meta = mdf.set_index("record_id").to_dict("index")
    pairs_all = pd.read_csv(PAIRS_CSV)

    p4 = pairs_all[pairs_all["pair_class"].astype(str).str.startswith("POS_REMOTE_Polytopic4TM__")].copy()
    kept_by_sfam: dict[str, list[dict]] = defaultdict(list)

    for r in p4.itertuples(index=False):
        id1, id2 = str(r.id1), str(r.id2)
        if id1 not in meta or id2 not in meta:
            continue
        m1, m2 = meta[id1], meta[id2]
        pf1 = str(m1.get("primary_pfam", "")).strip()
        pf2 = str(m2.get("primary_pfam", "")).strip()
        if not pf1 or not pf2 or pf1 == "nan" or pf2 == "nan" or pf1 == pf2:
            continue
        seq1 = load_pdb_ca_seq(Path(str(m1["pdb_full"])))
        seq2 = load_pdb_ca_seq(Path(str(m2["pdb_full"])))
        if not seq1 or not seq2 or len(seq1) > TIERB_MAX_LEN or len(seq2) > TIERB_MAX_LEN:
            continue
        sfam = str(r.pair_class).replace("POS_REMOTE_Polytopic4TM__", "", 1)
        kept_by_sfam[sfam].append({
            "sfam_id": sfam,
            "id1": id1, "id2": id2,
            "pfam_1": pf1, "pfam_2": pf2,
            "len_full_1": len(seq1), "len_full_2": len(seq2),
            "pdb_full_1": str(m1["pdb_full"]), "pdb_full_2": str(m2["pdb_full"]),
            "seq_1": seq1, "seq_2": seq2,
            "truth_source": "Part I frozen POS_REMOTE_Polytopic4TM (Pfam Clan / Gene3D / SUPFAM verified, tm_intact=1)",
        })

    rows = []
    fasta_seqs: dict[str, str] = {}
    for sfam in sorted(kept_by_sfam.keys()):
        lst = sorted(kept_by_sfam[sfam], key=lambda x: (x["id1"], x["id2"]))
        # Deterministically cap pairs per superfamily so local A4000 colabfold_batch finishes cleanly
        if len(lst) > TIERB_MAX_PAIRS_PER_SFAM:
            step = max(1, len(lst) // TIERB_MAX_PAIRS_PER_SFAM)
            lst = lst[::step][:TIERB_MAX_PAIRS_PER_SFAM]
        for item in lst:
            fasta_seqs[item["id1"]] = item["seq_1"]
            fasta_seqs[item["id2"]] = item["seq_2"]
            rows.append({k: v for k, v in item.items() if not k.startswith("seq_")})
        print(f"  {sfam:28s} | selected_pairs={len(lst):2d} | raw_avail={len(kept_by_sfam[sfam]):3d}")

    tb_df = pd.DataFrame(rows)
    n_sfams = int(tb_df["sfam_id"].nunique()) if not tb_df.empty else 0
    n_pairs = len(tb_df)
    assert n_sfams >= TIERB_MIN_SFAMS, f"E5 Tier-B assertion failed: only {n_sfams} 4-TM sfams (< {TIERB_MIN_SFAMS})"
    assert n_pairs >= TIERB_MIN_PAIRS, f"E5 Tier-B assertion failed: only {n_pairs} 4-TM pairs (< {TIERB_MIN_PAIRS})"
    print(f"  [PASS] E5 Tier-B Cellular 4-TM Spike-In: {n_sfams} sfams, {len(fasta_seqs)} unique proteins (<= {TIERB_MAX_LEN} aa), {n_pairs} cross-Pfam pairs.")
    return tb_df, fasta_seqs


def main():
    PREP_DIR.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(SEED)

    print("=== [0/3] LOADING FROZEN E3 CASCADED NR30 & PILOT SPLIT (ZERO SIMILARITY SEARCH) ===")
    conf_reps, _ = load_rep_set_and_pilot()

    # Part 1: Viral Spike-In
    viral_df, viral_pairs_df = build_viral_spikein(conf_reps, rng)
    viral_csv = PREP_DIR / "V2_04_spikein_viral_manifest.csv"
    viral_pairs_csv = PREP_DIR / "V2_04_spikein_viral_pairs.csv"
    excl_txt = PREP_DIR / "V2_04_spikein_exclude_from_decoys.txt"
    viral_df.to_csv(viral_csv, index=False)
    viral_pairs_df.to_csv(viral_pairs_csv, index=False)
    with excl_txt.open("w", encoding="utf-8") as fh:
        for acc in sorted(viral_df["accession"].unique()):
            fh.write(f"{acc}\n")

    # Part 2: Tier-B Cellular 4-TM Calibration Spike-In
    tierB_df, tierB_seqs = build_tierB_cellular_spikein()
    tierB_csv = PREP_DIR / "V2_04_spikein_tierB_cellular_manifest.csv"
    tierB_fa = PREP_DIR / "V2_04_spikein_tierB_cellular.fasta"
    tierB_df.to_csv(tierB_csv, index=False)
    with tierB_fa.open("w", encoding="utf-8") as fh:
        for rid in sorted(tierB_seqs.keys()):
            fh.write(f">{rid}\n{tierB_seqs[rid]}\n")

    # Part 3: SHA-256 manifest + update V2_04_version_manifest.json
    print("\n=== [3/3] WRITING E5 SHA-256 MANIFEST & UPDATING V2_04_version_manifest.json ===")
    sha_map = {
        "viral_manifest": sha256_file(viral_csv),
        "viral_pairs": sha256_file(viral_pairs_csv),
        "exclude_from_decoys": sha256_file(excl_txt),
        "tierB_manifest": sha256_file(tierB_csv),
        "tierB_fasta": sha256_file(tierB_fa),
    }

    sha_tsv = PREP_DIR / "V2_04_03_spikein_SHA256.tsv"
    if MANIFEST_JSON.exists():
        man = json.loads(MANIFEST_JSON.read_text(encoding="utf-8"))
        man["spikein_manifest_sha256"] = sha_map["viral_manifest"]
        man["spikein_viral_manifest_sha256"] = sha_map["viral_manifest"]
        man["spikein_viral_pairs_sha256"] = sha_map["viral_pairs"]
        man["spikein_exclude_from_decoys_sha256"] = sha_map["exclude_from_decoys"]
        man["spikein_tierB_manifest_sha256"] = sha_map["tierB_manifest"]
        man["spikein_tierB_fasta_sha256"] = sha_map["tierB_fasta"]
        man["spikein_summary"] = {
            "seed": SEED,
            "updated_utc": datetime.now(timezone.utc).isoformat(),
            "viral_n_sfams": int(viral_df["sfam_id"].nunique()),
            "viral_n_reps": int(len(viral_df)),
            "viral_n_pairs": int(len(viral_pairs_df)),
            "viral_membrane_sfams": int(viral_df[viral_df["is_membrane_class"] == 1]["sfam_id"].nunique()),
            "tierB_n_sfams": int(tierB_df["sfam_id"].nunique()),
            "tierB_n_unique_proteins": int(len(tierB_seqs)),
            "tierB_n_pairs": int(len(tierB_df)),
            "tierB_colabfold_status": "PENDING_LOCAL_A4000_COLABFOLD_BATCH",
        }
        MANIFEST_JSON.write_text(json.dumps(man, indent=2, ensure_ascii=False), encoding="utf-8")
        print(f"  [PASS] Updated {MANIFEST_JSON.name} with E5 spike-in SHA-256 hashes.")
    else:
        print(f"  [WARN] {MANIFEST_JSON} not found; run V2_04_02 before finalizing pre-registration!")

    files_to_hash = [Path(__file__).resolve(), viral_csv, viral_pairs_csv, excl_txt, tierB_csv, tierB_fa]
    if MANIFEST_JSON.exists():
        files_to_hash.append(MANIFEST_JSON)
    with sha_tsv.open("w", encoding="utf-8") as fh:
        for p in files_to_hash:
            rel = p.relative_to(NEW_ROOT) if NEW_ROOT in p.parents else p
            fh.write(f"{sha256_file(p)}\t{rel}\n")

    print(f"  [PASS] Wrote {sha_tsv.name}")
    print("  NOTE: Zero BFVD similarity searches were executed.")


if __name__ == "__main__":
    main()
