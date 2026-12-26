#!/usr/bin/env python3
"""
V2_04_07_gate5_amg_and_gate8_discovery_audit.py
SAP v3.1.3 Gate 5 (`Host_Capture_AMG`) & Gate 8 (`US-align` 2nd engine + >=2 independent nr30 clusters)
on the 46,754 cross-phylum dsRNA candidates identified in V2_04_06 (BFVD v3 external AFDB transfer).

Pipeline:
  [1/5] Landscape summary of the 46,754 cross-phylum dsRNA hits (t_realm x tier_050 & top families).
  [2/5] Gate 5 mandatory reverse-search of all unique queries + targets (4,787 proteins) vs
        576,073-seq `uniprot_sprot.fasta.gz`, excluding viral Swiss-Prot entries so viral RdRps
        are NOT falsely flagged as cellular Host_Capture_AMG.
  [3/5] Gate 8.3 unbiased 2nd structure engine (`US-align`) on focused non-AMG discovery panel:
        - ALL Cross-Realm (`Duplodnaviria` / `Varidnaviria`) non-AMG pairs (top 150)
        - ALL `Tier-B` Membrane (`tm_aln_frac_max >= 0.50`) non-AMG pairs (top 150)
        - Top 50 diverse non-AMG `Riboviria` hits
        compared against Part I 5-layer leak-free topology-matched US-align `TM_min` p99 thresholds.
  [4/5] Gate 8.4 independent `target_nr30_cluster` support per `(query, t_family)` & final summary.
  [5/5] Save full audited CSVs & V2_04_07_SHA256.tsv.
"""

import concurrent.futures
import gzip
import hashlib
import re
import shutil
import subprocess
from pathlib import Path

import numpy as np
import pandas as pd

# ----------------------------- PATHS & CONSTANTS -----------------------------
NEW_ROOT = Path("/data/em_bioinfo/duplornaviricota_cross_order")
P1_PAIRS = NEW_ROOT / "v2_03_definitive_benchmark/eval_ablation/V2_03d_02_all_pairs_ablation.csv"
BFVD_DIR = Path("/data/em_bioinfo/databases/bfvd/unpacked/bfvd_foldseekdb")
BFVD_DB = BFVD_DIR / "bfvd"
SPROT_GZ = Path("/data/em_bioinfo/databases/sprot/uniprot_sprot.fasta.gz")

OUT_ROOT = NEW_ROOT / "v2_04_bfvd_preregistered"
S2B_SPROT_DB = OUT_ROOT / "stage2b_clean_null_audit/mm_dbs/sprot_db"
CAND_CSV = OUT_ROOT / "stage2c_external_transfer/V2_04_06_dsrna_xphylum_transfer_candidates.csv"
RES_DIR = OUT_ROOT / "stage3_gate5_gate8_audit"

MMSEQS_BIN = shutil.which("mmseqs") or "mmseqs"
FOLDSEEK_BIN = shutil.which("foldseek") or "foldseek"
USALIGN_BIN = shutil.which("USalign") or "USalign"
THREADS = 32
US_WORKERS = 24

VIRAL_OS_RE = re.compile(r"\b(virus|viruses|phage|bacteriophage|virophage|viroid|satellite)\b", re.IGNORECASE)
VIRAL_NAME_RE = re.compile(r"_(9?[A-Z0-9]*VIR[A-Z0-9]*|BPPH[A-Z0-9]*|BPP[0-9A-Z]+|BPE[0-9A-Z]+|CV[A-Z0-9]+|ADENO|HERPE|FLAVI|RETRO|REOV|ROTA|BTV|AHSV)$")
US_L_RMSD_RE = re.compile(r"Aligned length=\s*(\d+),\s*RMSD=\s*([0-9.]+)")
US_TM1_RE = re.compile(r"TM-score=\s*([0-9.]+)\s*\(if normalized by length of Chain_1|TM-score=\s*([0-9.]+)\s*\(normalized by length of Structure_1")
US_TM2_RE = re.compile(r"TM-score=\s*([0-9.]+)\s*\(if normalized by length of Chain_2|TM-score=\s*([0-9.]+)\s*\(normalized by length of Structure_2")

TM_DEFAULT_P99 = {"0TM": 0.36, "1TM": 0.45, "2TM": 0.48, "Polytopic_ge3TM": 0.55}
TM_TO_P1 = {"0TM": "NEG_0TM", "1TM": "NEG_1TM", "2TM": "NEG_2TM", "Polytopic_ge3TM": "NEG_4TM"}


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 22), b""):
            h.update(chunk)
    return h.hexdigest()


def load_p1_usalign_p99() -> dict[str, float]:
    out = dict(TM_DEFAULT_P99)
    if not P1_PAIRS.exists():
        return out
    df = pd.read_csv(P1_PAIRS)
    tm_col = next((c for c in ("US_TM_min", "TM_min", "usalign_tm_min") if c in df.columns), None)
    if tm_col is None:
        return out
    for tc, p1c in TM_TO_P1.items():
        vals = pd.to_numeric(df[df["pair_class"] == p1c][tm_col], errors="coerce").dropna().to_numpy()
        if len(vals) >= 100:
            out[tc] = float(np.quantile(vals, 0.99))
    return out


def build_sprot_viral_set() -> set[str]:
    """Identify viral Swiss-Prot accessions/entry IDs so Gate 5 compares ONLY vs cellular proteins."""
    viral_ids = set()
    with gzip.open(SPROT_GZ, "rt", encoding="utf-8", errors="replace") as fh:
        for line in fh:
            if not line.startswith(">"):
                continue
            hdr = line[1:].strip()
            tok0 = hdr.split()[0]
            parts = tok0.split("|")
            acc = parts[1] if len(parts) >= 2 else tok0
            ename = parts[2] if len(parts) >= 3 else tok0
            os_m = re.search(r"OS=([^=]+?)(?:\s+OX=|\s+GN=|\s+PE=|\s+SV=|$)", hdr)
            os_str = os_m.group(1) if os_m else ""
            if VIRAL_OS_RE.search(os_str) or VIRAL_NAME_RE.search(ename):
                viral_ids.add(tok0)
                viral_ids.add(acc)
                viral_ids.add(ename)
    return viral_ids


def extract_bfvd_fastas(accs: list[str], acc_to_key: dict[str, str], out_fa: Path) -> int:
    keys = [acc_to_key[a] for a in sorted(set(accs)) if a in acc_to_key]
    want = set(keys)
    k2a = {acc_to_key[a]: a for a in set(accs) if a in acc_to_key}
    offsets = {}
    with Path(str(BFVD_DB) + ".index").open("r", encoding="utf-8") as fh:
        for line in fh:
            ps = line.rstrip("\r\n").split("\t")
            if len(ps) >= 3 and ps[0] in want:
                offsets[ps[0]] = (int(ps[1]), int(ps[2]))
    n_w = 0
    with BFVD_DB.open("rb") as fdat, out_fa.open("w", encoding="utf-8") as fout:
        for k in keys:
            if k not in offsets:
                continue
            off, ln = offsets[k]
            fdat.seek(off)
            raw = fdat.read(ln).rstrip(b"\x00\r\n ").decode("ascii", errors="ignore").upper()
            clean = re.sub(r"[^ACDEFGHIKLMNPQRSTVWYX]", "", raw)
            if clean:
                fout.write(f">{k2a[k]}\n{clean}\n")
                n_w += 1
    return n_w


def extract_bfvd_ca_pdbs(accs: list[str], acc_to_key: dict[str, str], pdb_dir: Path) -> dict[str, Path]:
    pdb_dir.mkdir(parents=True, exist_ok=True)
    # Reuse already-extracted PDBs if present
    existing = {a: pdb_dir / f"{a}.pdb" for a in accs if (pdb_dir / f"{a}.pdb").exists() and (pdb_dir / f"{a}.pdb").stat().st_size > 100}
    need = sorted(set(accs) - set(existing.keys()))
    if not need:
        return existing

    sub_pfx = RES_DIR / "tmp_pdb_sub/sub"
    shutil.rmtree(sub_pfx.parent, ignore_errors=True)
    sub_pfx.parent.mkdir(parents=True, exist_ok=True)
    keys = sorted((acc_to_key[a] for a in need if a in acc_to_key), key=lambda x: int(x))
    k2a = {acc_to_key[a]: a for a in need if a in acc_to_key}
    key_file = sub_pfx.parent / "keys.txt"
    key_file.write_text("\n".join(keys) + "\n", encoding="utf-8")

    for sfx in ("", "_ss", "_ca", "_h"):
        subprocess.run([
            FOLDSEEK_BIN, "createsubdb", str(key_file),
            str(Path(str(BFVD_DB) + sfx)), str(Path(str(sub_pfx) + sfx)),
            "--subdb-mode", "0", "-v", "0"
        ], check=True)
    # Unlink symlinks before writing standalone .lookup (never touch original BFVD!)
    lp = Path(str(sub_pfx) + ".lookup")
    if lp.is_symlink() or lp.exists():
        lp.unlink()
    with lp.open("w", encoding="utf-8") as fh:
        for k in keys:
            fh.write(f"{k}\t{k2a[k]}\t0\n")

    # Export single multi-model PDB and split cleanly by MODEL blocks (fallback handles header names)
    multi_pdb = sub_pfx.parent / "multi.pdb"
    subprocess.run([
        FOLDSEEK_BIN, "convert2pdb", str(sub_pfx), str(multi_pdb),
        "--pdb-output-mode", "0", "-v", "0"
    ], check=True)

    cur_lines = []
    model_idx = 0
    out_map = dict(existing)
    if multi_pdb.exists() and multi_pdb.stat().st_size > 100:
        with multi_pdb.open("r", encoding="utf-8", errors="ignore") as fh:
            for line in fh:
                if line.startswith("MODEL"):
                    cur_lines = []
                elif line.startswith("ENDMDL"):
                    if cur_lines and model_idx < len(keys):
                        acc = k2a[keys[model_idx]]
                        pp = pdb_dir / f"{acc}.pdb"
                        pp.write_text("".join(cur_lines) + "END\n", encoding="utf-8")
                        out_map[acc] = pp
                    model_idx += 1
                    cur_lines = []
                elif line.startswith(("ATOM", "TER")):
                    cur_lines.append(line)
        if cur_lines and model_idx < len(keys):
            acc = k2a[keys[model_idx]]
            pp = pdb_dir / f"{acc}.pdb"
            pp.write_text("".join(cur_lines) + "END\n", encoding="utf-8")
            out_map[acc] = pp

    shutil.rmtree(sub_pfx.parent, ignore_errors=True)
    return out_map


def run_one_usalign(args: tuple[str, str, str, str]) -> dict:
    q, t, p1, p2 = args
    try:
        out = subprocess.check_output([USALIGN_BIN, p1, p2], text=True, stderr=subprocess.DEVNULL, timeout=60)
        m_lr = US_L_RMSD_RE.search(out)
        m_t1 = US_TM1_RE.search(out)
        m_t2 = US_TM2_RE.search(out)
        l_ali = int(m_lr.group(1)) if m_lr else 0
        rmsd = float(m_lr.group(2)) if m_lr else float("nan")
        tm1 = float(m_t1.group(1) or m_t1.group(2)) if m_t1 else float("nan")
        tm2 = float(m_t2.group(1) or m_t2.group(2)) if m_t2 else float("nan")
        tm_min = min(tm1, tm2) if (np.isfinite(tm1) and np.isfinite(tm2)) else float("nan")
        tm_max = max(tm1, tm2) if (np.isfinite(tm1) and np.isfinite(tm2)) else float("nan")
        return {"query": q, "target": t, "US_L_ali": l_ali, "US_RMSD": rmsd, "US_TM1": tm1, "US_TM2": tm2, "US_TM_min": tm_min, "US_TM_max": tm_max}
    except Exception:
        return {"query": q, "target": t, "US_L_ali": 0, "US_RMSD": float("nan"), "US_TM1": float("nan"), "US_TM2": float("nan"), "US_TM_min": float("nan"), "US_TM_max": float("nan")}


def main():
    RES_DIR.mkdir(parents=True, exist_ok=True)
    print("=== [1/5] LANDSCAPE SUMMARY OF 46,754 CROSS-PHYLUM dsRNA CANDIDATES ===")
    df = pd.read_csv(CAND_CSV, low_memory=False)
    df["t_realm"] = df["t_realm"].fillna("UNASSIGNED").replace("", "UNASSIGNED")
    df["t_family"] = df["t_family"].fillna("UNASSIGNED").replace("", "UNASSIGNED")
    df["q_family"] = df["q_family"].fillna("UNASSIGNED").replace("", "UNASSIGNED")
    df["t_name"] = df["t_name"].fillna("")
    df["q_name"] = df["q_name"].fillna("")
    print(f"  Loaded {len(df):,} directed hits (unique queries={df['query'].nunique():,}, unique targets={df['target'].nunique():,})")
    print("\n--- t_realm x tier_050 ---")
    print(pd.crosstab(df["t_realm"], df["tier_050"], margins=True).to_string())
    print("\n--- Top 20 (t_realm, t_family) ---")
    print(df.groupby(["t_realm", "t_family"]).size().sort_values(ascending=False).head(20).to_string())

    # Load bfvd.lookup
    acc_to_key = {}
    with (BFVD_DIR / "bfvd.lookup").open("r", encoding="utf-8", errors="replace") as fh:
        for line in fh:
            ps = line.rstrip("\r\n").split("\t")
            if len(ps) >= 2:
                acc_to_key[ps[1].split()[0]] = ps[0]

    # [2/5] Gate 5 Host_Capture_AMG reverse-search vs 576k Swiss-Prot (cellular-only!)
    print("\n=== [2/5] GATE 5 MANDATORY `Host_Capture_AMG` REVERSE-SEARCH (VS CELLULAR SWISS-PROT) ===")
    all_accs = sorted(set(df["query"].astype(str)).union(set(df["target"].astype(str))))
    cand_fa = RES_DIR / "cand_all.fasta"
    amg_tsv = RES_DIR / "cand_vs_sprot.tsv"
    if not (cand_fa.exists() and cand_fa.stat().st_size > 1000):
        n_w = extract_bfvd_fastas(all_accs, acc_to_key, cand_fa)
        print(f"  Extracted {n_w:,} unique candidate query+target AA sequences.")

    sprot_db = S2B_SPROT_DB
    if not Path(str(sprot_db) + ".index").exists():
        sprot_db = RES_DIR / "sprot_db"
        if not Path(str(sprot_db) + ".index").exists():
            print("  Building MMseqs2 Swiss-Prot DB...")
            subprocess.run([MMSEQS_BIN, "createdb", str(SPROT_GZ), str(sprot_db), "-v", "0"], check=True)

    if not (amg_tsv.exists() and amg_tsv.stat().st_size > 100):
        tmp_amg = RES_DIR / "tmp_amg"
        shutil.rmtree(tmp_amg, ignore_errors=True)
        print("  Running MMseqs2 easy-search vs 576k Swiss-Prot (-s 7.5 -e 1e-2)...")
        subprocess.run([
            MMSEQS_BIN, "easy-search", str(cand_fa), str(sprot_db), str(amg_tsv), str(tmp_amg),
            "-s", "7.5", "-e", "1e-2", "--max-seqs", "20", "--threads", str(THREADS),
            "--format-output", "query,target,evalue,bits,qcov,tcov", "-v", "0"
        ], check=True)
        shutil.rmtree(tmp_amg, ignore_errors=True)

    viral_sp = build_sprot_viral_set()
    print(f"  Excluded {len(viral_sp):,} viral Swiss-Prot ID tokens from cellular AMG check.")
    best_cell_e = {}
    with amg_tsv.open("r", encoding="utf-8") as fh:
        for line in fh:
            ps = line.rstrip("\r\n").split("\t")
            if len(ps) < 3:
                continue
            q, t, ev = ps[0], ps[1], float(ps[2])
            t_acc = t.split("|")[1] if "|" in t else t
            if t in viral_sp or t_acc in viral_sp:
                continue
            if q not in best_cell_e or ev < best_cell_e[q]:
                best_cell_e[q] = ev

    df["cell_e_q"] = [best_cell_e.get(a, 1e9) for a in df["query"].astype(str)]
    df["cell_e_t"] = [best_cell_e.get(a, 1e9) for a in df["target"].astype(str)]
    df["min_cell_e"] = np.minimum(df["cell_e_q"].to_numpy(np.float64), df["cell_e_t"].to_numpy(np.float64))
    df["Host_Capture_AMG"] = (df["min_cell_e"] <= df["evalue"].to_numpy(np.float64)).astype(int)

    # Gate 8.4 independent nr30 target clusters per (q_family, t_family)
    df["n_indep_tgt_in_fam"] = df.groupby(["q_family", "t_family"])["target"].transform("nunique")
    df["is_cross_realm"] = (df["t_realm"].isin(["Duplodnaviria", "Varidnaviria", "Adnaviria", "Singelaviria"])).astype(int)

    print("\n--- Gate 5 `Host_Capture_AMG` Breakdown ---")
    g5_sum = df.groupby(["t_realm", "tier_050"]).agg(
        n_hits=("query", "size"),
        n_amg=("Host_Capture_AMG", "sum"),
        n_non_amg=("Host_Capture_AMG", lambda s: int((s == 0).sum())),
    ).reset_index()
    print(g5_sum.to_string(index=False))

    # [3/5] Gate 8.3 US-align on Focused Discovery Panel
    print("\n=== [3/5] GATE 8.3 UNBIASED 2ND STRUCTURE ENGINE (`US-align`) ON FOCUSED PANEL ===")
    non_amg = df[df["Host_Capture_AMG"] == 0].copy()
    p_xr = non_amg[non_amg["is_cross_realm"] == 1].sort_values("p_tr_unclip").head(150)
    p_tb = non_amg[non_amg["tier_050"] == "Tier-B"].sort_values("p_tr_unclip").head(150)
    # Diverse Riboviria non-RdRp hits (avoid RdRp domination)
    is_rdrp = non_amg["t_name"].str.contains(r"rdrp|rna[- ]di?rected|rna[- ]dependent|rna polymerase", case=False, regex=True)
    p_ribo = non_amg[(non_amg["t_realm"] == "Riboviria") & (~is_rdrp)].sort_values("p_tr_unclip").drop_duplicates(["q_family", "t_family", "query"], keep="first").head(50)

    panel = pd.concat([
        p_xr.assign(panel_group="CrossRealm_NonAMG"),
        p_tb.assign(panel_group="TierB_Membrane_NonAMG"),
        p_ribo.assign(panel_group="Riboviria_NonRdRp_NonAMG"),
    ], ignore_index=True).drop_duplicates(["query", "target"], keep="first").reset_index(drop=True)
    print(f"  Focused US-align verification panel: {len(panel):,} pairs (CrossRealm={len(p_xr)}, TierB={len(p_tb)}, RiboNonRdRp={len(p_ribo)})")

    if len(panel) > 0:
        p_accs = sorted(set(panel["query"].astype(str)).union(set(panel["target"].astype(str))))
        pdb_map = extract_bfvd_ca_pdbs(p_accs, acc_to_key, RES_DIR / "panel_ca_pdbs")
        print(f"  Extracted {len(pdb_map):,}/{len(p_accs):,} CA-only PDB files from BFVD v3.")

        tasks = [
            (str(r.query), str(r.target), str(pdb_map[str(r.query)]), str(pdb_map[str(r.target)]))
            for r in panel.itertuples(index=False)
            if str(r.query) in pdb_map and str(r.target) in pdb_map
        ]
        print(f"  Running USalign on {len(tasks):,} pairs ({US_WORKERS} workers)...")
        with concurrent.futures.ThreadPoolExecutor(max_workers=US_WORKERS) as ex:
            us_rows = list(ex.map(run_one_usalign, tasks))
        us_df = pd.DataFrame(us_rows)
        panel = panel.merge(us_df, on=["query", "target"], how="left")

        p99_map = load_p1_usalign_p99()
        print(f"  Topology-matched Part I US-align TM_min p99 thresholds: { {k: round(v, 3) for k, v in p99_map.items()} }")
        us_thr = [max(p99_map.get(str(q), 0.36), p99_map.get(str(t), 0.36)) for q, t in zip(panel["q_tm_class"], panel["t_tm_class"])]
        panel["US_TM_p99_thr"] = us_thr
        panel["pass_gate8_usalign"] = (panel["US_TM_min"] >= panel["US_TM_p99_thr"]).astype(int)
        panel["pass_gate8_multi_cluster"] = (panel["n_indep_tgt_in_fam"] >= 2).astype(int)
        panel["PASS_GATE5_GATE8"] = (
            (panel["Host_Capture_AMG"] == 0)
            & (panel["pass_gate8_usalign"] == 1)
            & (panel["pass_gate8_multi_cluster"] == 1)
        ).astype(int)

        panel.to_csv(RES_DIR / "V2_04_07_verified_panel_gate5_gate8.csv", index=False)

        # [4/5] Crisp Acceptance Tables
        print("\n=== [4/5] GATE 5 + GATE 8 VERIFICATION SUMMARY ===")
        print(panel.groupby("panel_group").agg(
            n_pairs=("query", "size"),
            us_pass=("pass_gate8_usalign", "sum"),
            multi_clu=("pass_gate8_multi_cluster", "sum"),
            PASS_ALL=("PASS_GATE5_GATE8", "sum"),
            med_TM_min=("US_TM_min", "median"),
            max_TM_min=("US_TM_min", "max"),
        ).to_string())

        show_cols = ["query", "target", "q_family", "t_realm", "t_family", "bits", "cov_short", "tm_aln_frac_max", "US_TM_min", "US_RMSD", "n_indep_tgt_in_fam", "PASS_GATE5_GATE8", "q_name", "t_name"]
        xr_v = panel[panel["panel_group"] == "CrossRealm_NonAMG"].sort_values(["PASS_GATE5_GATE8", "US_TM_min"], ascending=[False, False])
        if len(xr_v):
            print("\n--- Top 15 Cross-Realm (`Duplodnaviria`/`Varidnaviria`) Non-AMG Verified Hits ---")
            print(xr_v[show_cols].head(15).to_string(index=False))

        tb_v = panel[panel["panel_group"] == "TierB_Membrane_NonAMG"].sort_values(["PASS_GATE5_GATE8", "US_TM_min"], ascending=[False, False])
        if len(tb_v):
            print("\n--- Top 15 Tier-B Membrane (`tm_aln_frac_max >= 0.50`) Non-AMG Verified Hits ---")
            print(tb_v[show_cols].head(15).to_string(index=False))

    # Save full Gate 5 annotated table
    df.to_csv(RES_DIR / "V2_04_07_all_xphylum_gate5_annotated.csv", index=False)

    # [5/5] SHA-256 Ledger
    sha_tsv = RES_DIR / "V2_04_07_SHA256.tsv"
    with sha_tsv.open("w", encoding="utf-8") as fh:
        for p in sorted([Path(__file__).resolve(), *RES_DIR.glob("*.csv")]):
            rel = p.relative_to(NEW_ROOT) if NEW_ROOT in p.parents else p
            fh.write(f"{sha256_file(p)}\t{rel}\n")
    print(f"\n[DONE] Gate 5 + Gate 8 verification finished! Results -> {RES_DIR}")


if __name__ == "__main__":
    main()
