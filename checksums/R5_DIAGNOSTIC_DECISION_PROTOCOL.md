# Round-5 Post-Hoc Diagnostic Decision Protocol (`R5_DIAGNOSTIC_DECISION_PROTOCOL.md`)

> **Status**: **LOCKED BEFORE EXECUTION** (written and SHA-256 stamped *prior* to executing `scripts/V2_04_08a_R5_pstar_and_ndb_diagnostic.py`)  
> **Classification**: **Strictly post-hoc / exploratory diagnostic protocol** — NOT part of the original `v3.1.3-prereg` pre-registration (`DOI: 10.5281/zenodo.25607272`).  
> **Purpose**: Eliminate post-hoc threshold selection and HARKing before running the decisive Stage A diagnostics requested in Round-5 audit (`REDTEAM_AUDIT_REPORT_R5.md`). This document should be committed to GitHub with a timestamp before executing `V2_04_08a` so every decision threshold is fixed *a priori* for this diagnostic round.

---

## 1. Decision Rule 1 — Discovery-Threshold (`p*`) Calibration Gate (`P0-1`, `P0-2`, `P0-6`)

Evaluate clean `BFVD v3` `Track1_CrossRealm` Holdout pairs (and exact protein-node counts) across:
- **Significance grid**: `α ∈ {1e-3, 1e-4, 1e-5, 3.785e-6 (real cross-phylum BH p*), 1e-6}`
- **Length-domain strata**:
  - `All_Lengths` (all clean `Track1` Holdout pairs)
  - `InDomain_45_250aa` (`45 ≤ qlen ≤ 250` AND `45 ≤ tlen ≤ 250`, matching the AFDB fit domain)
  - `OutOfDomain_gt250aa` (`max(qlen, tlen) > 250`, exceeding the AFDB fit domain)
- **Required uncertainty metrics**: exact hit count `k`, denominator `n`, empirical FPR `k/n`, inflation factor `(k/n)/α`, **exact Poisson 95% CI** (using one-sided 95% upper bound `chi2.ppf(0.95, 2) / (2n) ≈ 2.996/n` when `k = 0`), and **1,000× protein-node cluster bootstrap 95% CI** (exact zero-padded sparse-edge calculation).

### Hard Outcome Branches (Immutable)
1. **If `All_Lengths` `0-TM` inflation at `p* = 3.785 × 10⁻⁶` is `> 3.0×`**:
   - Paper A **MUST NOT** claim "calibration restored at the discovery threshold."
   - Title, Abstract, Results, and Conclusions must explicitly state: *"improved at α ≥ 10⁻³, not restored at the discovery threshold p\*"* and report exact `E[FP]` per query (`FPR × M / 686`) and estimated candidate FDR (`min(1, E[FP] / n_candidates)`).
2. **Domain-driver branch (`InDomain_45_250aa` `0-TM` at `p*`)**:
   - **If `InDomain_45_250aa` `0-TM` inflation at `p*` is `≤ 3.0×`**: length-domain extrapolation (`>250 aa`) is identified as the primary driver of failure at `p*`. We may then evaluate **Stage B** (expanding the cellular AFDB fit pool from `60–90` to `≥500` proteins/class with explicit length bins using existing Swiss-Prot snapshots).
   - **If `InDomain_45_250aa` `0-TM` inflation at `p*` is `> 3.0×`**: even in-domain 60–90-protein AFDB transfer fails at `10⁻⁶`. We proceed directly to honest descriptive reframing (targeting *NAR Genomics & Bioinformatics* / *PLOS Computational Biology*), reporting the failure transparently without further tuning.
3. **Small-event membrane rule**:
   - Whenever a membrane stratum has `k ≤ 5` observed events (e.g., `Polytopic_ge3TM`, `n = 902`), **point-ratio headline claims** (`"79.6× spike"`, `"0.00×"`) are strictly prohibited. All prose and tables must report `k / n` alongside the exact Poisson 95% CI or one-sided 95% upper bound.

---

## 2. Decision Rule 2 — All Four Pre-Specified Candidate Rules & Matched-FPR Curves (`Q3`, `P0-3`)

Evaluate **all four** rules below verbatim and report every single row (no cherry-picking):
1. `Community_Baseline_BFVDv3`: `E_v3 < 1e-3` AND `cov_short ≥ 0.50` AND `prob ≥ 0.50` (where `E_v3 = evalue × (5,776,417 / 309,885)`)
2. `Transfer_Only`: `p_tr_floor ≤ p*` AND `cov_short ≥ 0.60`
3. `Joint_Rule_A`: `p_tr_floor ≤ p*` AND `cov_short ≥ 0.50` AND `prob ≥ 0.50`
4. `Joint_Rule_B`: `p_tr_floor ≤ p*` AND `cov_short ≥ 0.60` AND `prob ≥ 0.50`

In addition, compute **matched-FPR Recall–FPR curves** at fixed `Track1` Holdout FPR targets `{1e-6, 3e-6, 1e-5, 3e-5, 1e-4, 1e-3}` comparing:
- `Native_p_fs` (`cov_short ≥ 0.60`)
- `Native_p_fs_prob05` (`cov_short ≥ 0.50 & prob ≥ 0.50`)
- `AFDB_Transfer_p_tr` (`cov_short ≥ 0.60`)

### Hard Outcome Rule
- Recommend a joint rule **only if** it is non-inferior in both FPR and recall to both standalone rules across evaluated topologies.
- Otherwise, **do not** issue a dual-mode recommendation; report *"distinct operating points with an FPR–recall trade-off"*.

---

## 3. Decision Rule 3 — `N_db` Verification & Pair-Flow Accounting (`P0-4`, `P0-5`)

1. Verify the exact target entry count searched by Foldseek from `target_hc_nr30_conf_db.index` (`309,885`), and confirm `p_fs = evalue / 309,885` versus hypothetical `evalue / 5,776,417` (`18.64×` ratio) directly on clean `Track1` Holdout rows.
2. Output a complete pair-flow accounting table reconciling:
   - Total raw Foldseek alignments (`aln_all.tsv`)
   - Named subset hit files (`hits_decoys_dual_realm`, `hits_spikein_viral`, `hits_dsrna_queries`) and the residual (`unassigned/other queries` vs exact row counts)
   - Total zero-padded directed decoy pairs (`16,340,764` across Fit + Holdout, Track1 + Track2)
   - Clean `Track1` Holdout denominators under **both** node-level polyprotein exclusion (`3,973,118`) and exact pair-level exclusion (`n_poly_excluded - n_pair_filtered`) so the reader sees the exact magnitude of pair-level denominator adjustment.

---

## 4. Decision Rule 4 — E5 Viral Spike-In Truth Audit (`P0-10`)

1. Audit all 11 retained ICTV viral superfamilies and document why `SF02_ClassII_Fusion` was omitted (`<3` qualifying confirmatory `nr30` representatives).
2. Run a mandatory **10-superfamily sensitivity analysis excluding `SF11_ClassI_Fusion`** (acknowledging that Class I viral fusion proteins lack established universal inter-family homology).
3. For every comparison against `Community_Baseline_BFVDv3`, report:
   - Exact discordant pair counts (`n10`, `n01`) and **two-sided exact McNemar p-value**
   - **1,000× protein-node cluster bootstrap 95% CI** for `ΔTPR`
   - **1,000× superfamily-cluster bootstrap 95% CI** for `ΔTPR`
   - Explicit power caveat (overall `R` with Wilson & clustered 95% CI; zero membrane-protein positives in E5).

---

## 5. Decision Rule 5 — Same-Standard KS `D` Statistic & Tail Quantiles (`P0-7`)

Apply the **exact same** 200× `U(-0.5, 0.5)` jittered KS goodness-of-fit test (`D` statistic + `p`-value) plus empirical upper quantiles (`p99`, `p99.9`, `p99.99`, `max`) on `BFVD v3` `Track1` Holdout for:
- **Internal viral-vs-viral GPD** (same-standard evaluation of `u`, `c`, `scale`)
- **External AFDB transfer GPD/ECDF** (`afdb5layer_fs2_models.json`)
across both `All_Lengths` and `InDomain_45_250aa`. Rejecting `KS_p = 0` at large `N` **shall not** be cited as proof of homolog contamination without accompanying `D` effect size and tail quantile divergence.

---

## 6. Post-Diagnostic Action Gate
No manuscript rewrite or `Genome Biology` submission claim will be made until `V2_04_08a_R5_pstar_and_ndb_diagnostic.py` completes and all 5 output CSVs + `V2_04_08a_SHA256.tsv` are inspected against Rules 1–5 above.
