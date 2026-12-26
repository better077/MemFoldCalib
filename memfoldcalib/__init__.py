"""MemFoldCalib: Topology-stratified calibration for membrane protein structure searches."""

from .calibration import (
    PRETRAINED_REGISTRY,
    bh_fdr,
    calibrate_hits_dataframe,
    check_domain_applicability,
    compress_fit_scores,
    compute_tm_overlap_frac,
    evaluate_stratum_pvals,
    expand_fit_scores,
    fit_gpd_tail_model,
    is_untestable_stratum,
    list_pretrained_models,
    load_pretrained_models,
    node_cluster_fpr_ci,
    parse_tmbed_pred,
    pred_to_tm_spans,
    wilson_ci,
)

__version__ = "0.2.0"
__all__ = [
    "__version__",
    "PRETRAINED_REGISTRY",
    "bh_fdr",
    "calibrate_hits_dataframe",
    "check_domain_applicability",
    "compress_fit_scores",
    "compute_tm_overlap_frac",
    "evaluate_stratum_pvals",
    "expand_fit_scores",
    "fit_gpd_tail_model",
    "is_untestable_stratum",
    "list_pretrained_models",
    "load_pretrained_models",
    "node_cluster_fpr_ci",
    "parse_tmbed_pred",
    "pred_to_tm_spans",
    "wilson_ci",
]
