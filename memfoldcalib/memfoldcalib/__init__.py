"""MemFoldCalib: Topology-stratified calibration for membrane protein structure searches."""

from .calibration import (
    bh_fdr,
    compute_tm_overlap_frac,
    evaluate_stratum_pvals,
    fit_gpd_tail_model,
    is_untestable_stratum,
    node_cluster_fpr_ci,
    parse_tmbed_pred,
    pred_to_tm_spans,
    wilson_ci,
)

__version__ = "0.1.1"
__all__ = [
    "__version__",
    "bh_fdr",
    "compute_tm_overlap_frac",
    "evaluate_stratum_pvals",
    "fit_gpd_tail_model",
    "is_untestable_stratum",
    "node_cluster_fpr_ci",
    "parse_tmbed_pred",
    "pred_to_tm_spans",
    "wilson_ci",
]
