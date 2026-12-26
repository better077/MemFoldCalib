#!/usr/bin/env python3
"""
V2_04_04_bfvd_confirmatory_search_and_decoys.py
SAP v3.1.3 Confirmatory BFVD v3 Execution Stage 1 (Gates 1-4a, 6, 7, 9; E3, E5, E6, E8).
Requires verified Release GO record (Zenodo DOI: 10.5281/zenodo.25607272).

Pipeline:
  [1/6] Extract exact NCBI/ICTV taxonomy lineages via `foldseek lca --tax-lineage 1`
        for every unique taxid in confirmatory HC nr30 + queries + spike-ins.
  [2/6] Build frozen confirmatory HC ColabFold nr30 target sub-DB (`target_hc_nr30_conf_db`).
  [3/6] Sample stratified Dual-Realm viral decoy pool (<=2,000/Realm, excluding spike-ins,
        dsRNA queries, and Duplornaviricota), extract full-length AA sequences from `bfvd`,
        run offline RTX A4000 GPU `tmbed`, split 50/50 Fit/Holdout (protein-disjoint),
        and compute exact analytical pair denominators.
  [4/6] Build unified query DB (686 dsRNA + 63 viral spike-ins + ~8,000 decoys) and run
        ONE Foldseek search under EXACT frozen E6 parameters:
        `--alignment-type 2 -s 7.5 -e 1000 --max-seqs 60000 --exhaustive-search 0 --threads 32`.
  [5/6] Quantify E6 prefilter sensitivity loss via exhaustive 63x63 viral spike-in search.
  [6/6] Stream-split hits into gzipped TSVs (decoys / spike-ins / dsRNA queries),
        clean temporary alignment files, and write V2_04_04_run_SHA256.tsv.
"""

import csv
import gzip
import hashlib
import json
import os
import re
import shutil
import struct
import subprocess
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import pandas as pd

from memfoldcalib.calibration import parse_tmbed_pred, pred_to_tm_spans

# ----------------------------- PATHS & CONSTANTS -----------------------------
NEW_ROOT = Path("/data/em_bioinfo/duplornaviricota_cross_order")
BFVD_DIR = Path("/data/em_bioinfo/databases/bfvd/unpacked/bfvd_foldseekdb")
BFVD_DB = BFVD_DIR / "bfvd"
META_TSV = Path("/data/em_bioinfo/databases/bfvd/unpacked/bfvd_v3_metadata.tsv")
HF_CACHE = Path("/data/em_bioinfo/struct_evo_env/cache/huggingface")

OUT_ROOT = NEW_ROOT / "v2_04_bfvd_preregistered"
PREP_DIR = OUT_ROOT / "prep"
RUN_DIR = OUT_ROOT / "confirmatory_run"
DB_DIR = RUN_DIR / "dbs"
GO_JSON = OUT_ROOT / "V2_04_release_go_record.json"

CONF_TSV = PREP_DIR / "V2_04_confirmatory_99pct_nr30.tsv"
QUERY_CSV = PREP_DIR / "V2_04_query_manifest.csv"
SPIKE_CSV = PREP_DIR / "V2_04_spikein_viral_manifest.csv"
SPIKE_PAIRS_CSV = PREP_DIR / "V2_04_spikein_viral_pairs.csv"
EXCL_TXT = PREP_DIR / "V2_04_spikein_exclude_from_decoys.txt"

EXPECTED_DOI = "10.5281/zenodo.25607272"
KNOWN_REALMS = (
    "Riboviria",
    "Duplodnaviria",
    "Varidnaviria",
    "Monodnaviria",
    "Adnaviria",
    "Ribozyviria",
    "Singelaviria",
)
TARGET_DECOY_REALMS = ("Riboviria", "Duplodnaviria", "Varidnaviria", "Monodnaviria")
LEN_BINS = ("Bin1_le95", "Bin2_96_155", "Bin3_156_250", "Bin4_gt250")
DECOY_MAX_PER_REALM = 2000
DECOY_TARGET_PER_BIN = 500
DECOY_MAX_PER_TAXID = 3
SAMPLE_SEED = 20260410
SPLIT_SEED = 20260411
THREADS = 32
MAX_SEQS_E6 = 60000

FOLDSEEK_BIN = shutil.which("foldseek") or "foldseek"
TMBED_BIN = shutil.which("tmbed") or "tmbed"
FMT_COLS = "query,target,qstart,qend,qlen,tstart,tend,tlen,alnlen,bits,evalue,prob"
FMT_LIST = FMT_COLS.split(",")


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 22), b""):
            h.update(chunk)
    return h.hexdigest()


def assign_len_bin(length: int) -> str:
    if length <= 95:
        return "Bin1_le95"
    if length <= 155:
        return "Bin2_96_155"
    if length <= 250:
        return "Bin3_156_250"
    return "Bin4_gt250"


def assign_tm_class(n_tmh: int) -> str:
    if n_tmh <= 0:
        return "0TM"
    if n_tmh == 1:
        return "1TM"
    if n_tmh == 2:
        return "2TM"
    return "Polytopic_ge3TM"


def verify_go_record() -> None:
    if not GO_JSON.exists():
        raise RuntimeError(f"Missing GO record: {GO_JSON}. Cannot execute V2.04 confirmatory search!")
    rec = json.loads(GO_JSON.read_text(encoding="utf-8"))
    assert rec.get("status") == "V2_04_AUTO_GO_ACTIVATED", f"Invalid GO status: {rec.get('status')}"
    assert rec.get("zenodo_doi") == EXPECTED_DOI, f"Unexpected DOI: {rec.get('zenodo_doi')}"
    print(f"[PASS] Verified Release GO record: tag={rec.get('release_tag')} | DOI={rec.get('zenodo_doi')}")


def load_bfvd_lookup_and_mapping() -> tuple[dict[str, str], dict[str, str], dict[str, str]]:
    """Return (key_to_acc, acc_to_key, key_to_taxid)."""
    key_to_acc: dict[str, str] = {}
    acc_to_key: dict[str, str] = {}
    with (BFVD_DIR / "bfvd.lookup").open("r", encoding="utf-8", errors="replace") as fh:
        for line in fh:
            ps = line.rstrip("\r\n").split("\t")
            if len(ps) >= 2:
                k, acc = ps[0], ps[1].split()[0]
                key_to_acc[k] = acc
                acc_to_key[acc] = k
    key_to_taxid: dict[str, str] = {}
    with (BFVD_DIR / "bfvd_mapping").open("r", encoding="utf-8", errors="replace") as fh:
        for line in fh:
            ps = line.rstrip("\r\n").split("\t")
            if len(ps) >= 2:
                key_to_taxid[ps[0]] = ps[1]
    print(f"  Loaded bfvd.lookup ({len(key_to_acc):,}) & bfvd_mapping ({len(key_to_taxid):,})")
    assert len(key_to_acc) == 5776417 and len(key_to_taxid) == 5776417, (
        f"bfvd.lookup ({len(key_to_acc):,}) or bfvd_mapping ({len(key_to_taxid):,}) != 5,776,417! "
        "Restore both files from /data/em_bioinfo/databases/bfvd/bfvd_foldseekdb.tar.gz first."
    )
    return key_to_acc, acc_to_key, key_to_taxid


def parse_lineage(lineage: str) -> tuple[str, str, str]:
    """Extract (realm, phylum, family) from Foldseek semicolon-delimited tax lineage."""
    realm, phylum, family = "", "", ""
    if not lineage:
        return realm, phylum, family
    toks = [t.strip() for t in lineage.split(";") if t.strip()]
    for tok in toks:
        name = tok[2:] if (len(tok) > 2 and tok[1] == "_") else tok
        if not realm:
            for r in KNOWN_REALMS:
                if name == r:
                    realm = r
                    break
        if not phylum and tok.startswith("p_"):
            phylum = tok[2:]
        if not family and tok.startswith("f_"):
            family = tok[2:]
    if not family:
        for tok in toks:
            name = tok[2:] if (len(tok) > 2 and tok[1] == "_") else tok
            if name.endswith("viridae"):
                family = name
                break
    return realm, phylum, family


def step1_extract_taxid_lineages(
    needed_taxid_to_key: dict[str, str],
) -> dict[str, dict[str, str]]:
    out_tsv = RUN_DIR / "taxid_lineages.tsv"
    if out_tsv.exists() and out_tsv.stat().st_size > 1000:
        print(f"\n[1/6] Reusing cached taxonomy lineages: {out_tsv.name}")
        tax_info = {}
        with out_tsv.open("r", encoding="utf-8") as fh:
            rdr = csv.DictReader(fh, delimiter="\t")
            for r in rdr:
                tax_info[r["taxid"]] = r
        print(f"  Loaded {len(tax_info):,} cached taxid lineages.")
        return tax_info

    print(f"\n[1/6] Extracting exact taxonomy lineages for {len(needed_taxid_to_key):,} unique taxids via foldseek lca...")
    wdir = RUN_DIR / "tmp_lca"
    shutil.rmtree(wdir, ignore_errors=True)
    wdir.mkdir(parents=True, exist_ok=True)
    pref_db = wdir / "pref_db"
    lca_db = wdir / "lca_db"

    key_to_taxid_req = {}
    items_sorted = sorted(
        ((k, tid) for tid, k in needed_taxid_to_key.items()),
        key=lambda x: int(x[0]) if x[0].isdigit() else x[0],
    )
    with pref_db.open("wb") as fdat, Path(str(pref_db) + ".index").open("w", encoding="utf-8") as fidx:
        off = 0
        for k, tid in items_sorted:
            key_to_taxid_req[k] = tid
            payload = f"{k}\t0\t0\n\x00".encode("ascii")
            fdat.write(payload)
            fidx.write(f"{k}\t{off}\t{len(payload)}\n")
            off += len(payload)
    # MMseqs2 / Foldseek DBTYPE_PREFILTER_RES = 7
    Path(str(pref_db) + ".dbtype").write_bytes(struct.pack("<I", 7))

    res = subprocess.run(
        [
            FOLDSEEK_BIN, "lca", str(BFVD_DB), str(pref_db), str(lca_db),
            "--tax-lineage", "1", "--threads", "1", "-v", "1"
        ],
        text=True, capture_output=True,
    )
    if res.returncode != 0:
        raise RuntimeError(
            f"foldseek lca failed (rc={res.returncode}):\nSTDOUT:\n{res.stdout}\nSTDERR:\n{res.stderr}"
        )

    lca_data = lca_db if lca_db.exists() else Path(str(lca_db) + ".0")
    lca_idx = Path(str(lca_db) + ".index")
    if not lca_data.exists() or not lca_idx.exists():
        found = [p.name for p in sorted(wdir.iterdir())]
        raise FileNotFoundError(
            f"Expected foldseek lca output {lca_data.name} & {lca_idx.name}; found={found}\n"
            f"STDOUT:\n{res.stdout}\nSTDERR:\n{res.stderr}"
        )

    tax_info: dict[str, dict[str, str]] = {}
    with lca_data.open("rb") as fdat, lca_idx.open("r", encoding="utf-8") as fidx:
        for line in fidx:
            ps = line.rstrip("\r\n").split("\t")
            if len(ps) < 3:
                continue
            k, off_i, len_i = ps[0], int(ps[1]), int(ps[2])
            fdat.seek(off_i)
            raw = fdat.read(len_i).rstrip(b"\x00\r\n").decode("utf-8", errors="replace")
            cols = raw.split("\t")
            tid = key_to_taxid_req.get(k, cols[0] if cols else "")
            lineage = next((c for c in reversed(cols) if ";" in c), cols[-1] if len(cols) >= 2 else "")
            realm, phylum, family = parse_lineage(lineage)
            tax_info[tid] = {
                "taxid": tid, "realm": realm, "phylum": phylum,
                "family": family, "lineage": lineage,
            }

    if tax_info:
        sample = next(iter(tax_info.values()))
        print(f"  [SANITY] sample taxid={sample['taxid']} | realm={sample['realm']!r} | family={sample['family']!r}")

    with out_tsv.open("w", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=["taxid", "realm", "phylum", "family", "lineage"], delimiter="\t")
        w.writeheader()
        for tid in sorted(tax_info.keys()):
            w.writerow(tax_info[tid])

    shutil.rmtree(wdir, ignore_errors=True)
    n_realm = sum(1 for v in tax_info.values() if v["realm"])
    n_fam = sum(1 for v in tax_info.values() if v["family"])
    rc = Counter(v["realm"] or "UNASSIGNED" for v in tax_info.values())
    print(f"  [PASS] Extracted {len(tax_info):,} taxids | with_realm={n_realm:,} ({100*n_realm/max(len(tax_info),1):.1f}%) | with_family={n_fam:,}")
    print(f"  Realm taxid counts: {dict(rc.most_common(10))}")
    return tax_info


def _write_subdb_meta_no_symlink(
    out_prefix: Path,
    uniq_keys: list[str],
    key_to_acc: dict[str, str],
    key_to_taxid: dict[str, str],
) -> None:
    """Always unlink symlinks before writing .lookup / _mapping so createsubdb symlinks never overwrite source DB!"""
    lookup_p = Path(str(out_prefix) + ".lookup")
    mapping_p = Path(str(out_prefix) + "_mapping")
    if lookup_p.is_symlink() or lookup_p.exists():
        lookup_p.unlink()
    with lookup_p.open("w", encoding="utf-8") as fh:
        for k in uniq_keys:
            fh.write(f"{k}\t{key_to_acc[k]}\t0\n")
    if mapping_p.is_symlink() or mapping_p.exists():
        mapping_p.unlink()
    with mapping_p.open("w", encoding="utf-8") as fh:
        for k in uniq_keys:
            if k in key_to_taxid:
                fh.write(f"{k}\t{key_to_taxid[k]}\n")
    tax_lnk = Path(str(out_prefix) + "_taxonomy")
    if not tax_lnk.exists():
        tax_lnk.symlink_to(BFVD_DIR / "bfvd_taxonomy")


def build_foldseek_subdb(
    keys: list[str],
    out_prefix: Path,
    key_to_acc: dict[str, str],
    key_to_taxid: dict[str, str],
    label: str,
) -> None:
    uniq_keys = sorted(set(keys), key=lambda x: int(x) if x.isdigit() else x)
    lookup_p = Path(str(out_prefix) + ".lookup")
    mapping_p = Path(str(out_prefix) + "_mapping")
    if Path(str(out_prefix) + ".index").exists() and Path(str(out_prefix) + "_ca.index").exists():
        if lookup_p.is_symlink() or not lookup_p.exists() or mapping_p.is_symlink() or not mapping_p.exists():
            print(f"  [FIX] Replacing symlinked/missing .lookup/_mapping with standalone files for `{out_prefix.name}`...")
            _write_subdb_meta_no_symlink(out_prefix, uniq_keys, key_to_acc, key_to_taxid)
        print(f"  Reusing cached sub-DB: {out_prefix.name}")
        return
    DB_DIR.mkdir(parents=True, exist_ok=True)
    key_file = out_prefix.parent / f"{out_prefix.name}.keys.txt"
    key_file.write_text("\n".join(uniq_keys) + "\n", encoding="utf-8")

    print(f"  Building sub-DB `{out_prefix.name}` ({label}, n={len(uniq_keys):,})...")
    for sfx in ("", "_ss", "_ca", "_h"):
        src = Path(str(BFVD_DB) + sfx)
        dst = Path(str(out_prefix) + sfx)
        subprocess.run([FOLDSEEK_BIN, "createsubdb", str(key_file), str(src), str(dst), "--subdb-mode", "0", "-v", "0"], check=True)

    _write_subdb_meta_no_symlink(out_prefix, uniq_keys, key_to_acc, key_to_taxid)
    key_file.unlink(missing_ok=True)


def extract_aa_sequences(keys: list[str]) -> dict[str, str]:
    want = set(keys)
    offsets: dict[str, tuple[int, int]] = {}
    with Path(str(BFVD_DB) + ".index").open("r", encoding="utf-8") as fh:
        for line in fh:
            ps = line.rstrip("\r\n").split("\t")
            if len(ps) >= 3 and ps[0] in want:
                offsets[ps[0]] = (int(ps[1]), int(ps[2]))
    seqs: dict[str, str] = {}
    with BFVD_DB.open("rb") as fh:
        for k in keys:
            if k not in offsets:
                continue
            off, ln = offsets[k]
            fh.seek(off)
            raw = fh.read(ln).rstrip(b"\x00\r\n ").decode("ascii", errors="ignore").upper()
            clean = re.sub(r"[^ACDEFGHIKLMNPQRSTVWYX]", "", raw)
            if clean:
                seqs[k] = clean
    return seqs


def compute_analytical_denominators(decoy_df: pd.DataFrame) -> pd.DataFrame:
    """Exact directed pair counts N_total_pairs per (split, track, q_stratum, t_stratum)."""
    rows = []
    for split_name in ("Decoy_Fit", "Decoy_Holdout"):
        sub = decoy_df[decoy_df["split"] == split_name]
        strata = sorted(sub["stratum"].unique())
        # Counts by (realm, stratum) and (realm, family, stratum)
        c_rs = sub.groupby(["realm", "stratum"]).size().to_dict()
        c_rfs = sub.groupby(["realm", "family", "stratum"]).size().to_dict()
        realms = sorted(sub["realm"].unique())
        r_to_fams = {r: sorted(sub[sub["realm"] == r]["family"].unique()) for r in realms}

        # Track 1: Cross-Realm directed pairs (r1 != r2)
        for qs in strata:
            for ts in strata:
                tot1 = 0
                for r1 in realms:
                    n1 = c_rs.get((r1, qs), 0)
                    if n1 == 0:
                        continue
                    n2 = sum(c_rs.get((r2, ts), 0) for r2 in realms if r2 != r1)
                    tot1 += n1 * n2
                if tot1 > 0:
                    rows.append({
                        "split": split_name, "track": "Track1_CrossRealm",
                        "q_stratum": qs, "t_stratum": ts, "n_total_directed_pairs": int(tot1),
                    })

        # Track 2: Within-Realm Cross-Family directed pairs (r1 == r2, f1 != f2)
        for qs in strata:
            for ts in strata:
                tot2 = 0
                for r in realms:
                    s_q = c_rs.get((r, qs), 0)
                    s_t = c_rs.get((r, ts), 0)
                    if s_q == 0 or s_t == 0:
                        continue
                    same_fam = sum(c_rfs.get((r, f, qs), 0) * c_rfs.get((r, f, ts), 0) for f in r_to_fams[r])
                    tot2 += (s_q * s_t - same_fam)
                if tot2 > 0:
                    rows.append({
                        "split": split_name, "track": "Track2_WithinRealm_CrossFamily",
                        "q_stratum": qs, "t_stratum": ts, "n_total_directed_pairs": int(tot2),
                    })
    return pd.DataFrame(rows)


def step3_build_decoy_pool(
    conf_hc_accs: set[str],
    acc_to_key: dict[str, str],
    tax_info: dict[str, dict[str, str]],
    excl_accs: set[str],
    excl_taxids: set[str],
    dsrna_accs: set[str],
) -> tuple[pd.DataFrame, pd.DataFrame]:
    man_csv = RUN_DIR / "decoy_pool_manifest.csv"
    den_csv = RUN_DIR / "decoy_stratum_denominators.csv"
    if man_csv.exists() and den_csv.exists():
        print(f"\n[3/6] Reusing cached Dual-Realm decoy pool: {man_csv.name}")
        return pd.read_csv(man_csv), pd.read_csv(den_csv)

    print("\n[3/6] Sampling stratified Dual-Realm viral decoy pool & running GPU tmbed...")
    rng = np.random.default_rng(SAMPLE_SEED)
    buckets: dict[tuple[str, str], list[dict]] = defaultdict(list)

    with META_TSV.open("r", encoding="utf-8", errors="replace") as fh:
        reader = csv.DictReader(fh, delimiter="\t")
        for r in reader:
            acc = (r.get("accession") or "").strip()
            if acc not in conf_hc_accs:
                continue
            if acc in excl_accs or acc in dsrna_accs:
                continue
            tid = (r.get("taxid") or "").strip()
            if tid in excl_taxids:
                continue
            ti = tax_info.get(tid)
            if not ti:
                continue
            realm, fam, lin = ti["realm"], ti["family"], ti["lineage"]
            if realm not in TARGET_DECOY_REALMS or not fam:
                continue
            if "duplornaviricota" in lin.lower():
                continue
            try:
                length = int(float(r.get("length") or 0))
                plddt = float(r.get("plddt") or 0.0)
            except ValueError:
                continue
            if length < 35 or plddt < 70.0:
                continue
            lb = assign_len_bin(length)
            buckets[(realm, lb)].append({
                "accession": acc,
                "int_key": acc_to_key[acc],
                "taxid": tid,
                "realm": realm,
                "phylum": ti["phylum"],
                "family": fam,
                "length": length,
                "len_bin": lb,
                "plddt": round(plddt, 3),
                "basemsa": r.get("basemsa", ""),
                "loganmsa": r.get("loganmsa", ""),
                "ictv_id": r.get("ictv_id", ""),
            })

    selected: list[dict] = []
    for realm in TARGET_DECOY_REALMS:
        r_chosen: list[dict] = []
        tax_used: Counter = Counter()
        leftovers: list[dict] = []
        for lb in LEN_BINS:
            pool = buckets[(realm, lb)]
            pool.sort(key=lambda x: x["accession"])
            perm = rng.permutation(len(pool)).tolist() if pool else []
            bin_picked = 0
            for idx in perm:
                it = pool[idx]
                if tax_used[it["taxid"]] >= DECOY_MAX_PER_TAXID:
                    continue
                if bin_picked < DECOY_TARGET_PER_BIN:
                    r_chosen.append(it)
                    tax_used[it["taxid"]] += 1
                    bin_picked += 1
                else:
                    leftovers.append(it)
        # Top up realm up to DECOY_MAX_PER_REALM if any length bin was short
        if len(r_chosen) < DECOY_MAX_PER_REALM and leftovers:
            l_perm = rng.permutation(len(leftovers)).tolist()
            for idx in l_perm:
                if len(r_chosen) >= DECOY_MAX_PER_REALM:
                    break
                it = leftovers[idx]
                if tax_used[it["taxid"]] < DECOY_MAX_PER_TAXID:
                    r_chosen.append(it)
                    tax_used[it["taxid"]] += 1
        selected.extend(r_chosen)
        print(f"  Realm {realm:14s}: sampled {len(r_chosen):4d} decoys (unique taxids={len(tax_used):4d})")

    decoy_df = pd.DataFrame(selected)
    assert len(decoy_df) >= 2000, f"Too few decoys sampled: {len(decoy_df)}"

    # Extract full-length AA sequences from `bfvd` and run offline GPU tmbed (E8)
    print(f"  Extracting {len(decoy_df):,} full-length AA sequences from bfvd...")
    seqs = extract_aa_sequences(decoy_df["int_key"].tolist())
    decoy_df = decoy_df[decoy_df["int_key"].isin(seqs)].copy().reset_index(drop=True)
    fa_path = RUN_DIR / "decoy_pool_full.fasta"
    with fa_path.open("w", encoding="utf-8") as fh:
        for r in decoy_df.itertuples(index=False):
            fh.write(f">{r.accession}\n{seqs[r.int_key]}\n")

    pred_path = RUN_DIR / "decoy_pool_full_tmbed.pred"
    if not (pred_path.exists() and pred_path.stat().st_size > 10000):
        env = os.environ.copy()
        if HF_CACHE.exists():
            env["HF_HOME"] = str(HF_CACHE)
        env["HF_HUB_OFFLINE"] = "1"
        env["TRANSFORMERS_OFFLINE"] = "1"
        env["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"
        print(f"  Running offline RTX A4000 GPU tmbed (--batch-size 500 --no-cpu-fallback) on {len(decoy_df):,} decoys...")
        subprocess.run([
            TMBED_BIN, "predict", "-f", str(fa_path), "-p", str(pred_path),
            "--use-gpu", "--no-cpu-fallback", "--batch-size", "500"
        ], env=env, check=True)
    else:
        print(f"  Reusing cached decoy tmbed predictions: {pred_path.name}")

    tb_raw = parse_tmbed_pred(pred_path)
    n_tmh_list, tm_cls_list, tm_spans_list = [], [], []
    for acc in decoy_df["accession"]:
        _, pred = tb_raw[acc]
        spans = pred_to_tm_spans(pred)
        n_tmh_list.append(len(spans))
        tm_cls_list.append(assign_tm_class(len(spans)))
        tm_spans_list.append(";".join(f"{s}-{e}" for s, e in spans))
    decoy_df["n_tmh"] = n_tmh_list
    decoy_df["tm_class"] = tm_cls_list
    decoy_df["tm_spans"] = tm_spans_list
    decoy_df["stratum"] = decoy_df["tm_class"] + "__" + decoy_df["len_bin"]

    # Protein-disjoint 50/50 split stratified by (realm, tm_class, len_bin)
    rng_sp = np.random.default_rng(SPLIT_SEED)
    splits = np.empty(len(decoy_df), dtype=object)
    for _, grp in decoy_df.groupby(["realm", "tm_class", "len_bin"]):
        idxs = grp.index.to_numpy().copy()
        rng_sp.shuffle(idxs)
        half = len(idxs) // 2
        splits[idxs[:half]] = "Decoy_Fit"
        splits[idxs[half:]] = "Decoy_Holdout"
    decoy_df["split"] = splits

    decoy_df.to_csv(man_csv, index=False)
    den_df = compute_analytical_denominators(decoy_df)
    den_df.to_csv(den_csv, index=False)

    print("\n--- Dual-Realm Decoy Pool Breakdown (Realm x tm_class) ---")
    print(pd.crosstab(decoy_df["realm"], decoy_df["tm_class"], margins=True).to_string())
    print("\n--- Dual-Realm Decoy Pool Breakdown (tm_class x len_bin) ---")
    print(pd.crosstab(decoy_df["tm_class"], decoy_df["len_bin"], margins=True).to_string())
    print(f"  [PASS] Analytical pair denominators saved ({len(den_df):,} rows) -> {den_csv.name}")
    print(f"  Total directed Fit pairs    : {den_df[den_df['split']=='Decoy_Fit']['n_total_directed_pairs'].sum():,}")
    print(f"  Total directed Holdout pairs: {den_df[den_df['split']=='Decoy_Holdout']['n_total_directed_pairs'].sum():,}")
    return decoy_df, den_df


def step5_e6_prefilter_audit(
    spike_keys: list[str],
    key_to_acc: dict[str, str],
    key_to_taxid: dict[str, str],
    main_aln_tsv: Path,
    spike_accs: set[str],
) -> None:
    print("\n[5/6] E6 Prefilter sensitivity loss audit (exhaustive 63x63 vs main -s 7.5 --max-seqs 60000)...")
    sp_db = DB_DIR / "query_spikein_viral_db"
    build_foldseek_subdb(spike_keys, sp_db, key_to_acc, key_to_taxid, "E5 viral spike-in 63")
    sp_res = RUN_DIR / "aln_sp_exh"
    sp_tmp = RUN_DIR / "tmp_sp_exh"
    sp_tsv = RUN_DIR / "aln_sp_exh.tsv"
    shutil.rmtree(sp_tmp, ignore_errors=True)
    subprocess.run([
        FOLDSEEK_BIN, "search", str(sp_db), str(sp_db), str(sp_res), str(sp_tmp),
        "--alignment-type", "2", "-e", "1000", "--exhaustive-search", "1", "-a",
        "--threads", str(THREADS), "-v", "1"
    ], check=True)
    subprocess.run([
        FOLDSEEK_BIN, "convertalis", str(sp_db), str(sp_db), str(sp_res), str(sp_tsv),
        "--format-output", FMT_COLS, "--format-mode", "0", "-v", "1"
    ], check=True)

    exh_hits: dict[tuple[str, str], tuple[float, float]] = {}
    with sp_tsv.open("r", encoding="utf-8") as fh:
        for line in fh:
            ps = line.rstrip("\r\n").split("\t")
            if len(ps) < 11:
                continue
            q, t, bits, ev = ps[0], ps[1], float(ps[9]), float(ps[10])
            if q != t:
                prev = exh_hits.get((q, t))
                if prev is None or bits > prev[0]:
                    exh_hits[(q, t)] = (bits, ev)

    # Gather spike-in x spike-in directed hits from the main E6 search
    main_hits: dict[tuple[str, str], tuple[float, float]] = {}
    with main_aln_tsv.open("r", encoding="utf-8") as fh:
        for line in fh:
            ps = line.rstrip("\r\n").split("\t")
            if len(ps) < 11:
                continue
            q, t = ps[0], ps[1]
            if q != t and q in spike_accs and t in spike_accs:
                bits, ev = float(ps[9]), float(ps[10])
                prev = main_hits.get((q, t))
                if prev is None or bits > prev[0]:
                    main_hits[(q, t)] = (bits, ev)

    sp_pairs = pd.read_csv(SPIKE_PAIRS_CSV)
    rows = []
    for r in sp_pairs.itertuples(index=False):
        a, b = str(r.acc_1), str(r.acc_2)
        for q, t in ((a, b), (b, a)):
            eh = exh_hits.get((q, t))
            mh = main_hits.get((q, t))
            rows.append({
                "sfam_id": r.sfam_id, "query": q, "target": t,
                "exh_hit": int(eh is not None), "exh_bits": eh[0] if eh else np.nan, "exh_evalue": eh[1] if eh else np.nan,
                "main_hit": int(mh is not None), "main_bits": mh[0] if mh else np.nan, "main_evalue": mh[1] if mh else np.nan,
            })
    aud_df = pd.DataFrame(rows)
    aud_csv = RUN_DIR / "V2_04_04_E6_prefilter_loss_audit.csv"
    aud_df.to_csv(aud_csv, index=False)

    n_dir = len(aud_df)
    n_exh = int(aud_df["exh_hit"].sum())
    n_main = int(aud_df["main_hit"].sum())
    n_exh_e3 = int(((aud_df["exh_hit"] == 1) & (aud_df["exh_evalue"] <= 1e-3)).sum())
    n_main_e3 = int(((aud_df["main_hit"] == 1) & (aud_df["main_evalue"] <= 1e-3)).sum())
    print(f"  Directed spike-in pairs (n={n_dir}):")
    print(f"    Any hit (e<=1000): exhaustive={n_exh}/{n_dir} ({100*n_exh/n_dir:.1f}%) | main_E6={n_main}/{n_dir} ({100*n_main/n_dir:.1f}%) | prefilter_loss={100*(n_exh-n_main)/max(n_exh,1):.1f}%")
    print(f"    Hits (e<=1e-3)   : exhaustive={n_exh_e3}/{n_dir} ({100*n_exh_e3/n_dir:.1f}%) | main_E6={n_main_e3}/{n_dir} ({100*n_main_e3/n_dir:.1f}%) | prefilter_loss={100*(n_exh_e3-n_main_e3)/max(n_exh_e3,1):.1f}%")

    # Cleanup small temp alignment artifacts
    shutil.rmtree(sp_tmp, ignore_errors=True)
    for fp in RUN_DIR.glob("aln_sp_exh*"):
        if fp != aud_csv and fp.is_file():
            fp.unlink(missing_ok=True)


def main():
    RUN_DIR.mkdir(parents=True, exist_ok=True)
    DB_DIR.mkdir(parents=True, exist_ok=True)
    verify_go_record()

    # Load frozen manifests
    conf_df = pd.read_csv(CONF_TSV, sep="\t")
    conf_hc_accs = set(conf_df[conf_df["is_hc_af2"] == 1]["rep_accession"].astype(str))
    q_df = pd.read_csv(QUERY_CSV)
    dsrna_accs = set(q_df["accession"].astype(str))
    sp_df = pd.read_csv(SPIKE_CSV)
    spike_accs = set(sp_df["accession"].astype(str))
    excl_accs = {ln.strip() for ln in EXCL_TXT.read_text(encoding="utf-8").splitlines() if ln.strip()}
    excl_taxids = {str(x).strip() for x in sp_df["taxid"].astype(str) if str(x).strip() not in ("", "NA")}
    print(f"  Confirmatory HC nr30 targets: {len(conf_hc_accs):,} | dsRNA queries: {len(dsrna_accs):,} | viral spike-ins: {len(spike_accs):,}")

    key_to_acc, acc_to_key, key_to_taxid = load_bfvd_lookup_and_mapping()
    target_keys = [acc_to_key[a] for a in sorted(conf_hc_accs) if a in acc_to_key]
    assert len(target_keys) == len(conf_hc_accs), f"Target key mapping mismatch: {len(target_keys)} != {len(conf_hc_accs)}"
    dsrna_keys = [acc_to_key[a] for a in sorted(dsrna_accs) if a in acc_to_key]
    spike_keys = [acc_to_key[a] for a in sorted(spike_accs) if a in acc_to_key]

    # [1/6] Taxonomy lineages
    needed_taxid_to_key: dict[str, str] = {}
    for k in set(target_keys).union(dsrna_keys).union(spike_keys):
        tid = key_to_taxid.get(k)
        if tid and tid not in needed_taxid_to_key:
            needed_taxid_to_key[tid] = k
    tax_info = step1_extract_taxid_lineages(needed_taxid_to_key)

    # [2/6] Confirmatory HC nr30 target sub-DB
    print(f"\n[2/6] Preparing confirmatory HC ColabFold nr30 target sub-DB ({len(target_keys):,} entries)...")
    tgt_db = DB_DIR / "target_hc_nr30_conf_db"
    build_foldseek_subdb(target_keys, tgt_db, key_to_acc, key_to_taxid, "confirmatory HC nr30")

    # [3/6] Dual-Realm decoy pool + GPU tmbed + 50/50 split + exact denominators
    decoy_df, _ = step3_build_decoy_pool(conf_hc_accs, acc_to_key, tax_info, excl_accs, excl_taxids, dsrna_accs)
    decoy_accs = set(decoy_df["accession"].astype(str))
    decoy_meta = decoy_df.set_index("accession")[["split", "realm", "family", "stratum"]].to_dict("index")
    decoy_keys = decoy_df["int_key"].astype(str).tolist()

    # [4/6] Unified query sub-DB & EXACT frozen E6 Foldseek search
    all_q_keys = sorted(set(dsrna_keys).union(spike_keys).union(decoy_keys), key=lambda x: int(x))
    q_db = DB_DIR / "query_all_conf_db"
    print(f"\n[4/6] Building unified query DB (n={len(all_q_keys):,}) & running frozen E6 Foldseek search...")
    build_foldseek_subdb(all_q_keys, q_db, key_to_acc, key_to_taxid, "dsRNA + spike-ins + decoys")

    aln_res = RUN_DIR / "aln_all"
    aln_tmp = RUN_DIR / "tmp_fs"
    aln_tsv = RUN_DIR / "aln_all.tsv"
    aln_tsv_done = RUN_DIR / "aln_all.tsv.done"
    if not (aln_tsv_done.exists() and aln_tsv.exists() and aln_tsv.stat().st_size > 1_000_000):
        shutil.rmtree(aln_tmp, ignore_errors=True)
        # Remove any incomplete/partial aln_all.tsv left behind by an interrupted convertalis
        aln_tsv.unlink(missing_ok=True)
        aln_tsv_done.unlink(missing_ok=True)

        if Path(str(aln_res) + ".index").exists():
            print("  [RESUME] Directly reusing completed `aln_all` DB (skipping foldseek search)...")
        else:
            for old in RUN_DIR.glob("aln_all*"):
                if old.is_file():
                    old.unlink(missing_ok=True)
            cmd = [
                FOLDSEEK_BIN, "search", str(q_db), str(tgt_db), str(aln_res), str(aln_tmp),
                "--alignment-type", "2", "-s", "7.5", "-e", "1000",
                "--max-seqs", str(MAX_SEQS_E6), "--exhaustive-search", "0", "-a",
                "--threads", str(THREADS), "-v", "3"
            ]
            print("  CMD:", " ".join(cmd))
            subprocess.run(cmd, check=True)

        # Fast scalar convertalis (no 3D Kabsch TM-score/LDDT superposition on ~100M+ -e 1000 raw hits!)
        conv_cmd = [
            FOLDSEEK_BIN, "convertalis", str(q_db), str(tgt_db), str(aln_res), str(aln_tsv),
            "--format-output", FMT_COLS, "--format-mode", "0", "--threads", str(THREADS), "-v", "3"
        ]
        print("  CMD:", " ".join(conv_cmd))
        subprocess.run(conv_cmd, check=True)
        aln_tsv_done.write_text("ok\n", encoding="utf-8")
    else:
        print(f"  Reusing completed aln_all.tsv ({aln_tsv.stat().st_size / (1024**3):.2f} GiB)")

    # [5/6] E6 prefilter sensitivity loss audit
    step5_e6_prefilter_audit(spike_keys, key_to_acc, key_to_taxid, aln_tsv, spike_accs)

    # [6/6] Stream-split aln_all.tsv into 3 clean gzipped TSVs
    print("\n[6/6] Stream-splitting aln_all.tsv into gzipped analysis tables...")
    out_decoy = RUN_DIR / "hits_decoys_dual_realm.tsv.gz"
    out_spike = RUN_DIR / "hits_spikein_viral.tsv.gz"
    out_dsrna = RUN_DIR / "hits_dsrna_queries.tsv.gz"
    n_tot, n_dec, n_dec_t1, n_dec_t2, n_spk, n_ds = 0, 0, 0, 0, 0, 0

    with (
        aln_tsv.open("r", encoding="utf-8") as fin,
        gzip.open(out_decoy, "wt", encoding="utf-8") as fdec,
        gzip.open(out_spike, "wt", encoding="utf-8") as fspk,
        gzip.open(out_dsrna, "wt", encoding="utf-8") as fds,
    ):
        hdr_12 = "\t".join(FMT_LIST)
        fdec.write(hdr_12 + "\tsplit\ttrack\tq_realm\tt_realm\tq_family\tt_family\tq_stratum\tt_stratum\n")
        fspk.write(hdr_12 + "\n")
        fds.write(hdr_12 + "\n")
        for line in fin:
            n_tot += 1
            ps = line.rstrip("\r\n").split("\t")
            if len(ps) < len(FMT_LIST):
                continue
            q, t = ps[0], ps[1]
            if q == t:
                continue
            if q in dsrna_accs:
                fds.write(line)
                n_ds += 1
            if q in spike_accs:
                fspk.write(line)
                n_spk += 1
            if q in decoy_accs and t in decoy_accs:
                qm, tm = decoy_meta[q], decoy_meta[t]
                if qm["split"] == tm["split"]:
                    if qm["realm"] != tm["realm"]:
                        trk = "Track1_CrossRealm"
                        n_dec_t1 += 1
                    elif qm["family"] != tm["family"]:
                        trk = "Track2_WithinRealm_CrossFamily"
                        n_dec_t2 += 1
                    else:
                        continue
                    fdec.write(
                        f"{line.rstrip()}\t{qm['split']}\t{trk}\t{qm['realm']}\t{tm['realm']}\t"
                        f"{qm['family']}\t{tm['family']}\t{qm['stratum']}\t{tm['stratum']}\n"
                    )
                    n_dec += 1

    print(f"  Streamed {n_tot:,} raw alignments:")
    print(f"    hits_decoys_dual_realm.tsv.gz : {n_dec:,} (Track1={n_dec_t1:,}, Track2={n_dec_t2:,})")
    print(f"    hits_spikein_viral.tsv.gz     : {n_spk:,}")
    print(f"    hits_dsrna_queries.tsv.gz     : {n_ds:,}")

    # Clean large scratch alignment files after gzipped outputs are verified
    assert out_decoy.stat().st_size > 1000 and out_dsrna.stat().st_size > 1000
    shutil.rmtree(aln_tmp, ignore_errors=True)
    for fp in [aln_tsv, aln_tsv_done, *RUN_DIR.glob("aln_all*"), *RUN_DIR.glob("aln_all_bt*")]:
        if fp.is_file():
            fp.unlink(missing_ok=True)

    # Write SHA-256 ledger
    sha_tsv = RUN_DIR / "V2_04_04_run_SHA256.tsv"
    to_hash = [
        Path(__file__).resolve(),
        RUN_DIR / "taxid_lineages.tsv",
        RUN_DIR / "decoy_pool_manifest.csv",
        RUN_DIR / "decoy_stratum_denominators.csv",
        RUN_DIR / "V2_04_04_E6_prefilter_loss_audit.csv",
        out_decoy, out_spike, out_dsrna,
    ]
    with sha_tsv.open("w", encoding="utf-8") as fh:
        for p in to_hash:
            if p.exists():
                rel = p.relative_to(NEW_ROOT) if NEW_ROOT in p.parents else p
                fh.write(f"{sha256_file(p)}\t{rel}\n")

    print(f"\n[DONE] Stage 1 confirmatory BFVD v3 search finished! SHA-256 -> {sha_tsv}")


if __name__ == "__main__":
    main()
