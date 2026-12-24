# MemFoldCalib

Topology-stratified statistical calibration for short and polytopic membrane protein structure searches (v0.1.0).

`MemFoldCalib` implements the calibration protocol specified in our pre-registered `SAP v3.1.2` framework:
- **Dual conservative p-values**: takes `max(E / N_db, p_GPD_or_ECDF)` per `(topology × length_bin)` stratum, preventing false-positive inflation caused by calibrating multi-pass transmembrane bundles against soluble globular background distributions.
- **Discrete-aware GPD tail validation**: fits a Generalized Pareto Distribution (`u = p98`, with fallback to `p95`/`p90` for small pools) and validates held-out exceedances using 200× `U(-0.5, 0.5)` jittered Kolmogorov–Smirnov testing plus empirical exceedance ratio checks, automatically falling back to ECDF p-values when the fit fails.
- **Conservative mismatched-topology handling**: assigns `max(p_query_stratum, p_target_stratum)` for cross-topology pairs.
- **Post-alignment shorter-chain coverage & Tier-B membrane track**: filters on `alnlen / min(L_q, L_t) >= 0.60` (not query-only `--cov-mode 2`) and separates alignments with `max(f1, f2) >= 0.50` `tmbed` TM overlap into a stricter `Tier-B` (`q <= 0.001`) track.
- **Protein-node cluster bootstrap FPR CIs**: quantifies held-out FPR uncertainty at the protein-node level to avoid pair-level pseudoreplication.

## Installation

```bash
pip install -e .
python3 -m unittest discover -s tests -v
```

## Quick Start

```bash
# 1. Fit topology-stratified null models from non-homologous decoys
memfoldcalib fit-null \
  --decoy-tsv decoys.tsv \
  --out-model null_models.json \
  --out-audit ks_audit.csv

# 2. Calibrate Foldseek hits (optionally adding tmbed predictions for Tier-B assignment)
memfoldcalib calibrate \
  --hits-tsv hits.tsv \
  --model-json null_models.json \
  --n-db 5776417 \
  --tmbed-pred queries_targets.pred \
  --out-tsv hits_calibrated.tsv

# 3. Audit held-out decoy FPR with protein-node cluster bootstrap 95% CIs
memfoldcalib audit-fpr \
  --calibrated-tsv decoys_calibrated.tsv \
  --out-csv fpr_audit.csv
```

## Input Formats

- `decoy-tsv`: tab-separated with columns `id1, id2, stratum, bits`
- `hits-tsv`: tab-separated with columns `query, target, qlen, tlen, alnlen, bits, evalue, q_stratum, t_stratum` (plus optional `qstart, qend, tstart, tend` when `--tmbed-pred` is provided)

## License

MIT
