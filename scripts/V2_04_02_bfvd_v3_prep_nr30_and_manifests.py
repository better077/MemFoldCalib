#!/usr/bin/env python3
"""
V2_04_02_bfvd_v3_prep_nr30_and_manifests.py
Strictly NON-INFERENTIAL BFVD v3 preparation (Closes Round-4 E3, E7, E10; ZERO Foldseek searches!).

1. E7: Verify archives + unpacked main DB files SHA-256, check official server HTTP HEAD metadata (S1),
       record complete tool versions (incl. USalign, hhblits, hhsearch, tmbed, memfoldcalib, DaliLite.v5)
       and reference database hashes (uniprot_sprot.fasta.gz, Part I manifests, SAP v3.1.3).
2. E10: Full metadata audit of bfvd_v3_metadata.tsv (model values, pLDDT bins/quantiles,
        ictv_id/host missing rates, Duplornaviricota/dsRNA counts).
3. E3: Two-stage cascaded 30% clustering (mmseqs linclust 90% -> mmseqs cluster 30%, -c 0.80),
       exact 5,776,417 member conservation assertion!
4. Permanent 1% Pilot vs 99% Confirmatory nr30 cluster split + frozen V2_04_query_manifest.csv.
"""

import csv
import hashlib
import importlib.metadata
import json
import platform
import shutil
import subprocess
import sys
import urllib.request
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

# ----------------------------- PATHS & CONSTANTS -----------------------------
NEW_ROOT = Path("/data/em_bioinfo/duplornaviricota_cross_order")
BFVD_DIR = Path("/data/em_bioinfo/databases/bfvd")
DB_TAR = BFVD_DIR / "bfvd_foldseekdb.tar.gz"
META_TAR = BFVD_DIR / "bfvd_v3_metadata.tsv.tar.gz"
UNPACK_DIR = BFVD_DIR / "unpacked"
META_TSV = UNPACK_DIR / "bfvd_v3_metadata.tsv"
BFVD_DB = UNPACK_DIR / "bfvd_foldseekdb/bfvd"
SPROT_GZ = Path("/data/em_bioinfo/databases/sprot/uniprot_sprot.fasta.gz")

OUT_ROOT = NEW_ROOT / "v2_04_bfvd_preregistered"
PREP_DIR = OUT_ROOT / "prep"
MANIFEST_JSON = OUT_ROOT / "V2_04_version_manifest.json"
SAP_FILE = NEW_ROOT / "SAP_v3.1.3_V204_prereg.md"

EXPECTED_DB_SHA256 = "bdaa674c10b30a9598c349f805b000f1ed18314eed9076e3292be001dafe3a84"
EXPECTED_META_SHA256 = "7e275b35f12f12340df4d665bf75de92ce67e2f9b643933b9af614edf2b9a5f2"
EXPECTED_N_ENTRIES = 5776417
PILOT_SEED = 20260401
PILOT_FRAC = 0.01
THREADS = 32
MMSEQS_BIN = shutil.which("mmseqs") or "mmseqs"


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 22), b""):
            h.update(chunk)
    return h.hexdigest()


def run_ver(cmd: list[str], first_line: bool = True) -> str:
    try:
        out = subprocess.check_output(cmd, stderr=subprocess.STDOUT, text=True, timeout=15).strip()
        return out.splitlines()[0] if (out and first_line) else out
    except Exception as exc:
        return f"unavailable ({exc.__class__.__name__})"


def pkg_ver(name: str) -> str:
    try:
        return importlib.metadata.version(name)
    except Exception:
        return "unavailable"


def http_head_info(url: str) -> dict:
    try:
        req = urllib.request.Request(url, method="HEAD", headers={"User-Agent": "MemFoldCalib-Audit/0.1"})
        with urllib.request.urlopen(req, timeout=15) as resp:
            return {
                "url": url, "status": resp.status,
                "content_length": resp.headers.get("Content-Length"),
                "etag": resp.headers.get("ETag"),
                "last_modified": resp.headers.get("Last-Modified"),
            }
    except Exception as exc:
        return {"url": url, "error": str(exc)}


def len_bin(length: int) -> str:
    if length <= 60:
        return "Bin0_le60"
    if length <= 95:
        return "Bin1_61_95"
    if length <= 155:
        return "Bin2_96_155"
    if length <= 250:
        return "Bin3_156_250"
    return "Bin4_gt250"


def load_lookup_map(lookup_path: Path) -> dict[str, str]:
    kmap = {}
    if not lookup_path.exists():
        return kmap
    with lookup_path.open("r", encoding="utf-8", errors="replace") as fh:
        for line in fh:
            parts = line.rstrip("\r\n").split("\t")
            if len(parts) >= 2:
                kmap[parts[0]] = parts[1].split()[0]
    return kmap


def main():
    PREP_DIR.mkdir(parents=True, exist_ok=True)
    print("=== [0/4] E7 VERIFICATION: ARCHIVES, UNPACKED FILES & OFFICIAL HEAD (NON-INFERENTIAL) ===")
    for req_p in (DB_TAR, META_TAR, Path(str(BFVD_DB) + ".index")):
        if not req_p.exists():
            raise FileNotFoundError(f"Missing required file: {req_p}")

    db_sha = sha256_file(DB_TAR)
    meta_sha = sha256_file(META_TAR)
    assert db_sha == EXPECTED_DB_SHA256, f"DB archive SHA-256 mismatch: {db_sha}"
    assert meta_sha == EXPECTED_META_SHA256, f"Metadata archive SHA-256 mismatch: {meta_sha}"
    print(f"  [PASS] Archive SHA-256 verified (DB={db_sha[:12]}..., META={meta_sha[:12]}...)")

    # S1: Official release HTTP HEAD metadata check (official directory publishes no checksum file)
    s1_db = http_head_info("https://bfvd.steineggerlab.workers.dev/bfvd_foldseekdb.tar.gz")
    s1_meta = http_head_info("https://bfvd.steineggerlab.workers.dev/bfvd_v3_metadata.tsv.tar.gz")
    print(f"  [S1] Official HEAD DB  : {s1_db}")
    print(f"  [S1] Official HEAD META: {s1_meta}")

    # Extract metadata TSV if needed
    if not (META_TSV.exists() and META_TSV.stat().st_size > 100_000_000):
        subprocess.run(["tar", "-xzf", str(META_TAR), "-C", str(UNPACK_DIR)], check=True)

    # Hash unpacked primary DB files (E7 item 3)
    unpacked_hashes = {}
    for fname in ("bfvd", "bfvd_ss", "bfvd_ca", "bfvd_taxonomy", "bfvd_mapping", "bfvd_h"):
        fp = BFVD_DB.parent / fname
        if fp.exists():
            print(f"  Hashing unpacked {fname} ({fp.stat().st_size / (1024**3):.2f} GiB)...")
            unpacked_hashes[fname] = {"bytes": fp.stat().st_size, "sha256": sha256_file(fp)}

    # [1/4] E10 Metadata Audit
    print("\n=== [1/4] E10 FULL METADATA AUDIT (5.78M ROWS) ===")
    model_cnt, host_cnt, lbin_cnt, plddt_cnt = Counter(), Counter(), Counter(), Counter()
    miss_ictv, miss_host, n_rows = 0, 0, 0
    plddt_sample = []
    hc_set = set()
    duplo_rows = []
    duplo_kw = ("rotavirus", "reovirus", "orbivirus", "phytoreovirus", "cypovirus",
                "seadornavirus", "coltivirus", "cystovir", "bacteriophage phi6",
                "bacteriophage phi8", "bacteriophage phi12", "bacteriophage phi13",
                "bacteriophage phi2954", "bacteriophage phiyy", "bluetongue virus",
                "african horse sickness", "epizootic hemorrhagic disease", "rice dwarf virus",
                "grass carp reovirus", "wound tumor virus")

    with META_TSV.open("r", encoding="utf-8", errors="replace") as fh:
        reader = csv.DictReader(fh, delimiter="\t")
        for r in reader:
            n_rows += 1
            acc = r["accession"].strip()
            mdl = r["model"].strip()
            model_cnt[mdl] += 1
            ictv = (r["ictv_id"] or "").strip()
            uhost = (r["uniprot_host"] or "").strip()
            hcat = (r["ictv_host_category"] or "").strip()
            if not ictv or ictv == "NA":
                miss_ictv += 1
            if (not uhost or uhost == "NA") and (not hcat or hcat == "NA"):
                miss_host += 1
            host_cnt[hcat or "NA"] += 1
            ln = int(float(r["length"])) if r["length"] not in ("", "NA") else 0
            pl = float(r["plddt"]) if r["plddt"] not in ("", "NA") else 0.0
            lb = len_bin(ln)
            lbin_cnt[lb] += 1
            if n_rows % 50 == 0:
                plddt_sample.append(pl)
            if pl >= 70.0:
                plddt_cnt["ge70"] += 1
                if "colabfold" in mdl.lower():
                    hc_set.add(acc)
            elif pl >= 50.0:
                plddt_cnt["50_69.9"] += 1
            else:
                plddt_cnt["lt50"] += 1
            tname_lo = (r["taxname"] or "").lower()
            if any(kw in tname_lo for kw in duplo_kw):
                duplo_rows.append((acc, ln, lb, round(pl, 2), mdl, r["basemsa"], r["loganmsa"], r["taxid"], ictv, hcat, r["taxname"]))

    qs = np.quantile(plddt_sample, [0.10, 0.25, 0.50, 0.75, 0.90]) if plddt_sample else []
    print(f"  Total metadata rows : {n_rows:,} (expected {EXPECTED_N_ENTRIES:,})")
    print(f"  model exact values  : {dict(model_cnt.most_common())}")
    print(f"  pLDDT bins          : {dict(plddt_cnt)} | q10/25/50/75/90 = {[round(float(x), 2) for x in qs]}")
    print(f"  ictv_id missing     : {miss_ictv:,} ({100.0 * miss_ictv / max(n_rows, 1):.2f}%)")
    print(f"  host both missing   : {miss_host:,} ({100.0 * miss_host / max(n_rows, 1):.2f}%)")
    print(f"  Length bins         : {dict(sorted(lbin_cnt.items()))}")
    print(f"  Host categories     : {dict(host_cnt.most_common(12))}")
    print(f"  High-conf ColabFold (>=70): {len(hc_set):,} ({100.0 * len(hc_set) / max(n_rows, 1):.2f}%)")

    # [2/4] E3 Two-Stage Cascaded Clustering: linclust 90% -> cluster 30% (-c 0.80)
    clu_final_tsv = PREP_DIR / "bfvd_v3_nr30_cascaded_clusters.tsv"
    if clu_final_tsv.exists() and clu_final_tsv.stat().st_size > 10_000_000:
        print(f"\n[2/4] Reusing cached E3 cascaded nr30 TSV: {clu_final_tsv.name}")
    else:
        print(f"\n[2/4] E3 Two-Stage Clustering: linclust 90% -> cluster 30% (-c 0.80, {THREADS} threads)...")
        wdir = PREP_DIR / "tmp_e3_clu"
        shutil.rmtree(wdir, ignore_errors=True)
        wdir.mkdir(parents=True, exist_ok=True)
        c90_db, r90_db, c30_db = wdir / "clu90", wdir / "rep90", wdir / "clu30"
        c90_tsv, c30_tsv = wdir / "clu90.tsv", wdir / "clu30.tsv"
        t90, t30 = wdir / "t90", wdir / "t30"

        subprocess.run([
            MMSEQS_BIN, "linclust", str(BFVD_DB), str(c90_db), str(t90),
            "--min-seq-id", "0.90", "-c", "0.80", "--cov-mode", "0",
            "--threads", str(THREADS), "-v", "0"
        ], check=True)
        subprocess.run([MMSEQS_BIN, "createtsv", str(BFVD_DB), str(BFVD_DB), str(c90_db), str(c90_tsv), "--threads", str(THREADS), "-v", "0"], check=True)
        subprocess.run([MMSEQS_BIN, "createsubdb", str(c90_db), str(BFVD_DB), str(r90_db), "-v", "0"], check=True)
        subprocess.run([
            MMSEQS_BIN, "cluster", str(r90_db), str(c30_db), str(t30),
            "--min-seq-id", "0.30", "-c", "0.80", "--cov-mode", "0",
            "--threads", str(THREADS), "-v", "0"
        ], check=True)
        subprocess.run([MMSEQS_BIN, "createtsv", str(r90_db), str(r90_db), str(c30_db), str(c30_tsv), "--threads", str(THREADS), "-v", "0"], check=True)

        # Compose rep90 -> rep30 and member -> rep90 -> rep30 cleanly
        kmap = load_lookup_map(Path(str(BFVD_DB) + ".lookup"))
        def norm_id(tok: str) -> str:
            return kmap.get(tok, tok) if tok.isdigit() else tok

        rep90_to_rep30 = {}
        with c30_tsv.open("r", encoding="utf-8", errors="replace") as f30:
            for line in f30:
                ps = line.rstrip("\r\n").split("\t")
                if len(ps) >= 2:
                    rep90_to_rep30[norm_id(ps[1])] = norm_id(ps[0])
        print(f"  Stage-1 nr90 reps: {len(rep90_to_rep30):,}")

        n_comp = 0
        with c90_tsv.open("r", encoding="utf-8", errors="replace") as f90, clu_final_tsv.open("w", encoding="utf-8") as fout:
            for line in f90:
                ps = line.rstrip("\r\n").split("\t")
                if len(ps) >= 2:
                    r90, mem = norm_id(ps[0]), norm_id(ps[1])
                    r30 = rep90_to_rep30.get(r90, r90)
                    fout.write(f"{r30}\t{mem}\n")
                    n_comp += 1
        assert n_comp == EXPECTED_N_ENTRIES, f"Member conservation failed: {n_comp} != {EXPECTED_N_ENTRIES}"
        shutil.rmtree(wdir, ignore_errors=True)
        print(f"  [PASS] Cascaded nr30 mapping saved ({n_comp:,} members conserved) -> {clu_final_tsv.name}")

    # Count clusters & split 1% Pilot / 99% Confirmatory
    rep_sizes = Counter()
    with clu_final_tsv.open("r", encoding="utf-8", errors="replace") as fh:
        for line in fh:
            ps = line.rstrip("\r\n").split("\t")
            if len(ps) >= 2:
                rep_sizes[ps[0]] += 1
    all_reps = sorted(rep_sizes.keys())
    n_clusters = len(all_reps)
    n_hc_clusters = sum(1 for r in all_reps if r in hc_set)
    print(f"  Unique cascaded nr30 clusters: {n_clusters:,} | HC ColabFold (>=70) clusters: {n_hc_clusters:,}")

    rng = np.random.default_rng(PILOT_SEED)
    perm = rng.permutation(n_clusters)
    pilot_idx = set(perm[:max(1, int(round(PILOT_FRAC * n_clusters)))].tolist())
    pilot_tsv = PREP_DIR / "V2_04_pilot_1pct_nr30.tsv"
    conf_tsv = PREP_DIR / "V2_04_confirmatory_99pct_nr30.tsv"
    with pilot_tsv.open("w", encoding="utf-8") as fp, conf_tsv.open("w", encoding="utf-8") as fc:
        fp.write("rep_accession\tcluster_size\tis_hc_af2\n")
        fc.write("rep_accession\tcluster_size\tis_hc_af2\n")
        for i, rep in enumerate(all_reps):
            ln_s = f"{rep}\t{rep_sizes[rep]}\t{1 if rep in hc_set else 0}\n"
            (fp if i in pilot_idx else fc).write(ln_s)

    # [3/4] E10 Freeze V2_04_query_manifest.csv (HC ColabFold nr30 reps in target dsRNA panel)
    q_df = pd.DataFrame(
        duplo_rows,
        columns=["accession", "length", "len_bin", "plddt", "model", "basemsa", "loganmsa", "taxid", "ictv_id", "host_cat", "taxname"]
    )
    q_df["is_nr30_rep"] = q_df["accession"].isin(rep_sizes).astype(int)
    q_df["is_hc_colabfold"] = q_df["accession"].isin(hc_set).astype(int)
    q_manifest_csv = PREP_DIR / "V2_04_query_manifest.csv"
    q_df[(q_df["is_nr30_rep"] == 1) & (q_df["is_hc_colabfold"] == 1)].to_csv(q_manifest_csv, index=False)
    print(f"\n[3/4] Frozen dsRNA/Duplornaviricota metadata query manifest: {int(((q_df['is_nr30_rep']==1)&(q_df['is_hc_colabfold']==1)).sum()):,} HC nr30 reps (total matched={len(q_df):,})")

    # [4/4] E7 Complete V2_04_version_manifest.json
    import numpy, scipy, pandas
    part1_shas = {}
    for sp in sorted((NEW_ROOT / "v2_03_definitive_benchmark").rglob("*_SHA256.tsv")):
        part1_shas[str(sp.relative_to(NEW_ROOT))] = sha256_file(sp)
    v204_shas = {sp.name: sha256_file(sp) for sp in sorted((NEW_ROOT / "scripts").glob("V2_04_*.py"))}

    manifest = {
        "manifest_type": "V2_04_E7_COMPLETE_NON_INFERENTIAL_VERSION_FREEZE",
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "hostname": platform.node(),
        "archives": {
            "bfvd_foldseekdb": {"bytes": DB_TAR.stat().st_size, "sha256": db_sha, "official_head": s1_db, "note": "Official workers.dev directory publishes no SHA-256/MD5 checksum file."},
            "bfvd_v3_metadata": {"bytes": META_TAR.stat().st_size, "sha256": meta_sha, "official_head": s1_meta},
            "uniprot_sprot_fasta_gz": {"bytes": SPROT_GZ.stat().st_size, "sha256": sha256_file(SPROT_GZ)} if SPROT_GZ.exists() else "MISSING",
        },
        "unpacked_primary_db_hashes": unpacked_hashes,
        "coordinates_plddt_rule": "bfvd_ca stores CA coords only (B-factor=0.00); candidate-level full PDB/CIF archived with per-file URL, bytes & SHA-256 upon Gate 3+6 pass.",
        "metadata_audit_E10": {
            "n_rows": n_rows, "model_counts": dict(model_cnt), "plddt_bins": dict(plddt_cnt),
            "plddt_q10_25_50_75_90": [round(float(x), 2) for x in qs],
            "ictv_id_missing": miss_ictv, "host_both_missing": miss_host,
            "length_bins": dict(sorted(lbin_cnt.items())),
            "n_dsrna_total": len(q_df),
            "n_dsrna_hc_nr30_queries": int(((q_df["is_nr30_rep"] == 1) & (q_df["is_hc_colabfold"] == 1)).sum()),
        },
        "nr30_cascaded_clustering_E3": {
            "method": "mmseqs linclust 90% (-c 0.80) -> mmseqs cluster 30% (-c 0.80)",
            "n_members": EXPECTED_N_ENTRIES, "n_unique_clusters": n_clusters,
            "n_hc_colabfold_clusters": n_hc_clusters,
            "pilot_seed": PILOT_SEED, "n_pilot_1pct": len(pilot_idx), "n_confirmatory_99pct": n_clusters - len(pilot_idx),
            "cluster_tsv_sha256": sha256_file(clu_final_tsv),
        },
        "software_versions": {
            "python": sys.version.split()[0], "numpy": numpy.__version__, "scipy": scipy.__version__, "pandas": pandas.__version__,
            "foldseek": run_ver([shutil.which("foldseek") or "foldseek", "version"]),
            "mmseqs": run_ver([MMSEQS_BIN, "version"]),
            "USalign": run_ver([shutil.which("USalign") or "USalign", "-h"]),
            "hhsearch": run_ver([shutil.which("hhsearch") or "hhsearch", "-h"]),
            "hhblits": run_ver([shutil.which("hhblits") or "hhblits", "-h"]),
            "tmbed": pkg_ver("tmbed"),
            "memfoldcalib": pkg_ver("memfoldcalib"),
            "dalilite_installed": Path("/data/em_bioinfo/tools/dalilite/DaliLite.v5/bin/dali.pl").exists(),
        },
        "sap_sha256": sha256_file(SAP_FILE) if SAP_FILE.exists() else "MISSING",
        "part1_sha256_manifests": part1_shas,
        "v2_04_scripts_sha256": v204_shas,
        "query_manifest_sha256": sha256_file(q_manifest_csv),
        "spikein_manifest_sha256": "PENDING_E5_FREEZE_BEFORE_TAG",
        "github_release_zenodo_doi": "PENDING_GITHUB_RELEASE_CREATION",
        "confirmatory_search_executed": False,
    }
    MANIFEST_JSON.write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")

    sha_p = PREP_DIR / "V2_04_02_prep_SHA256.tsv"
    with sha_p.open("w", encoding="utf-8") as fh:
        for p in [Path(__file__).resolve(), clu_final_tsv, pilot_tsv, conf_tsv, q_manifest_csv, MANIFEST_JSON]:
            if p.exists():
                rel = p.relative_to(NEW_ROOT) if NEW_ROOT in p.parents else p
                fh.write(f"{sha256_file(p)}\t{rel}\n")
    print(f"\n[DONE] E3/E7/E10 non-inferential manifest saved -> {MANIFEST_JSON}")
    print("  NOTE: Zero BFVD similarity searches were executed.")


if __name__ == "__main__":
    main()
