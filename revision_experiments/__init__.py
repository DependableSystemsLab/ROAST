"""Confirmatory TDSC revision experiments for ROAST.

The package is intentionally separate from the legacy pipeline.  It consumes
patient-labelled artifacts, writes versioned results, and never overwrites the
original experiment outputs.
"""

from .core import (
    AttackBound,
    break_even_cycles,
    compute_patient_risk,
    fit_empirical_weights,
    partial_spearman,
    prevalence_standardized_auprc,
    recall_at_fpr,
)

__all__ = [
    "AttackBound",
    "break_even_cycles",
    "compute_patient_risk",
    "fit_empirical_weights",
    "partial_spearman",
    "prevalence_standardized_auprc",
    "recall_at_fpr",
]
