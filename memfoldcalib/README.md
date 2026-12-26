# MemFoldCalib

Topology-stratified statistical calibration and exploratory reference null distributions for short and polytopic membrane protein structure searches (**v0.2.0**).

> **Important Version & Pre-Registration Note:** The immutable pre-registration snapshot (`v3.1.3-prereg`, `MemFoldCalib v0.1.1`) is archived at [Zenodo DOI: `10.5281/zenodo.25607272`](https://doi.org/10.5281/zenodo.25607272). Release **`v0.2.0`** is a subsequent software update bundling the post-hoc exploratory `afdb5layer` reference null distributions, domain-of-applicability warnings, vectorized scoring, and end-to-end regression tests.

## Domain of Applicability (`--pretrained afdb5layer`)

The bundled `afdb5layer` JSON contains **exploratory reference null distributions** (NOT calibrated universal discovery thresholds):
- **Engine & mode**: `Foldseek 11.b853a93` with `--alignment-type 2` (3Di+AA bitscores).
- **Length range**: `45–250 aa` (AFDB v6 cellular Swiss-Prot; `Polytopic_ge3TM` maps onto `>=4-TM` cellular fits with no `45–95 aa` bin).
- **Sample size**: fitted on **`60–90` cellular proteins per topology class** (`0TM=90`, `1TM=87`, `2TM=75`, `Polytopic_ge3TM=60`) with five-layer homology exclusion (Pfam, Pfam Clan, InterPro, Gene3D/CATH, SUPFAM).
- **Empirical validity limit**: in post-hoc `BFVD v3` transfer diagnostics, `afdb5layer` improved apparent `0-TM` calibration at `α = 10⁻³` (`0.97×` in-domain `45–250 aa`, `1.42×` overall), **but showed severe apparent inflation at extreme discovery thresholds** relative to cleaned viral decoys (`p* = 3.785 × 10⁻⁶`: `39.4×` overall, `21.5×` in-domain, `56.2×` mixed-length, `199.5×` when both chains exceed `250 aa`). **Do NOT use `afdb5layer` for tail extrapolation below `α = 10⁻³` or below each stratum's `p_floor`.**
- `MemFoldCalib` automatically emits explicit runtime warnings when input rows exceed `45–250 aa`, use `Polytopic_ge3TM`, or produce `p_cons < 10⁻³`.

## Installation & Tests

```bash
pip install -e .
cd memfoldcalib
python3 -m unittest discover -s tests -v   # 11 tests incl. end-to-end fixture regression
```

## Quick Start

### 1. Exploratory scoring against bundled `afdb5layer` reference nulls
```bash
# Inspect bundled reference models, sample sizes, p_floor, and domain limits
memfoldcalib list-pretrained

# Score Foldseek FS2 hits (automatically prints domain-of-applicability warnings to stderr)
memfoldcalib calibrate \
  --hits-tsv hits.tsv \
  --pretrained afdb5layer \
  --n-db 309885 \
  --tmbed-pred queries_targets.pred \
  --out-tsv hits_calibrated.tsv
```

### 2. Custom topology-stratified null fitting (Foldseek, Reseek v3.01 `-log10(p)`, etc.)
```bash
memfoldcalib fit-null \
  --decoy-tsv decoys.tsv \
  --out-model null_models.json \
  --out-audit ks_audit.csv

memfoldcalib calibrate \
  --hits-tsv hits.tsv \
  --model-json null_models.json \
  --n-db 309885 \
  --out-tsv hits_calibrated.tsv

memfoldcalib audit-fpr \
  --calibrated-tsv decoys_calibrated.tsv \
  --out-csv fpr_audit.csv
```

## Reproducing `afdb5layer_fs2_models.json`

`scripts/F_02_export_afdb5layer_pretrained_json.py` accepts explicit CLI paths (`--manifest`, `--orig-tsv`, `--ref-csv`, `--out-json`, `--skip-ref-check`) to export the lossless-compressed `fit_scores_counts` JSON from Part I `V2_03e_manifest_r4_audited.csv` and `fs2_orig_vs_orig.tsv`.

## License

MIT
