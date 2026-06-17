"""Pure (render-free) computation of the structured summary metrics.

These functions are the single source of truth for the numbers that appear
*both* in the HTML report (``report.py``) and in the machine-readable
``<output>_metrics.json`` file.  The ``assess_*`` functions in ``report.py``
delegate to the ``compute_*`` functions here for every number they display, so
the JSON cannot diverge from the HTML by construction.

The JSON layout is documented and validated by ``metrics_schema.json`` (JSON
Schema draft 2020-12) which lives next to this module.

Nothing in this module imports matplotlib or produces any output; the functions
return plain Python / numpy values plus, where useful, an ``aux`` dict holding
arrays that the report needs for plotting (these are *not* serialized).
"""

import datetime
import json
import logging
import os
from typing import Any

import numpy as np
import scipy.stats

from cellbender.base_cli import get_version
from cellbender.remove_background import consts

logger = logging.getLogger("cellbender")

SCHEMA_VERSION = "1.0"

# Cutoffs mirror the defaults baked into report.py's assess_* functions.
LEARNING_CURVE_SPIKE_SIZE = 0.5
LEARNING_CURVE_DEVIATION_SIZE = 0.25
LEARNING_CURVE_MONOTONICITY_CUTOFF = 0.1
PER_GENE_R_CUTOFF = 0.5
HIGH_REMOVAL_FRACTION = 0.8
TOP_REMOVED_GENES_MAX = 10


def _warning(code: str, severity: str, message: str, detail: str | None = None) -> dict[str, Any]:
    return {"code": code, "severity": severity, "message": message, "detail": detail}


def _py(x):
    """Convert numpy scalars / 0-d arrays to plain Python numbers for JSON."""
    if x is None:
        return None
    if isinstance(x, (np.generic,)):
        x = x.item()
    if isinstance(x, np.ndarray):
        x = x.item()
    if isinstance(x, float) and (np.isnan(x) or np.isinf(x)):
        return None
    return x


# ----------------------------------------------------------------------------
# run_metadata
# ----------------------------------------------------------------------------
def compute_run_metadata(adata, input_file: str, output_file: str, out_key: str) -> dict[str, Any]:
    """Top-level run metadata.  See metrics_schema.json -> run_metadata."""
    # target FPR: stored as a one-element ndarray; .item() gives float or str.
    fpr_raw = None
    cohort_mode = False
    if "target_false_positive_rate" in adata.uns.keys():
        fpr_raw = adata.uns["target_false_positive_rate"]
        try:
            fpr_raw = fpr_raw.item()
        except (AttributeError, ValueError):
            fpr_raw = fpr_raw
        cohort_mode = not isinstance(fpr_raw, float)
    target_fpr = fpr_raw if isinstance(fpr_raw, float) else None

    epochs_trained = None
    if "learning_curve_train_epoch" in adata.uns.keys() and len(adata.uns["learning_curve_train_epoch"]) > 0:
        epochs_trained = int(_py(adata.uns["learning_curve_train_epoch"][-1]))

    fraction_testing = None
    if "fraction_data_used_for_testing" in adata.uns.keys():
        fraction_testing = _py(adata.uns["fraction_data_used_for_testing"])

    model = "decontx" if out_key == "decontx" else _py(adata.uns.get("model"))

    return {
        "cellbender_version": get_version(),
        "timestamp": datetime.datetime.now().replace(microsecond=0).isoformat(),
        "input_file": os.path.basename(input_file),
        "output_file": os.path.basename(output_file),
        "model": model,
        "cohort_mode": bool(cohort_mode),
        "target_fpr": target_fpr,
        "epochs_trained": epochs_trained,
        "fraction_data_used_for_testing": fraction_testing,
    }


# ----------------------------------------------------------------------------
# counts and cells
# ----------------------------------------------------------------------------
def compute_counts(adata, raw_full_adata, input_layer_key: str, out_key: str) -> dict[str, Any]:
    """Dataset-wide count totals, computed over the report's analyzed barcodes.

    Only analyzed barcodes are modified by CellBender, so removal totals are the
    raw-minus-output difference over the analyzed barcodes, while the dataset
    raw total comes from the full (all-droplet) raw matrix.
    """
    cells = (adata.obs["cell_probability"] > consts.CELL_PROB_CUTOFF).values

    raw_analyzed = _py(adata.layers[input_layer_key].sum())
    out_analyzed = _py(adata.layers[out_key].sum())
    total_raw_counts = _py(raw_full_adata.X.sum())
    total_counts_removed = raw_analyzed - out_analyzed
    total_output_counts = total_raw_counts - total_counts_removed

    raw_in_cells = _py(adata.layers[input_layer_key][cells].sum())
    out_in_cells = _py(adata.layers[out_key][cells].sum())
    removed_from_cells = raw_in_cells - out_in_cells
    n_cells = int(cells.sum())

    return {
        "total_raw_counts": total_raw_counts,
        "total_output_counts": total_output_counts,
        "total_counts_removed": total_counts_removed,
        "fraction_counts_removed": (total_counts_removed / total_raw_counts) if total_raw_counts else None,
        "total_raw_counts_in_cells": raw_in_cells,
        "total_counts_removed_from_cells": removed_from_cells,
        "fraction_counts_removed_from_cells": (removed_from_cells / raw_in_cells) if raw_in_cells else None,
        "average_counts_removed_per_cell": (removed_from_cells / n_cells) if n_cells else None,
    }


def compute_cells(adata, out_key: str) -> dict[str, Any]:
    """Cell-calling outcomes.  expected_cells is unavailable in the report path."""
    cells = (adata.obs["cell_probability"] > consts.CELL_PROB_CUTOFF).values
    n_cells = int(cells.sum())
    n_analyzed = int(adata.n_obs)
    out_in_cells = _py(adata.layers[out_key][cells].sum())

    expected_cells = _py(adata.uns.get("expected_cells"))
    return {
        "expected_cells": int(expected_cells) if expected_cells is not None else None,
        "found_cells": n_cells,
        "found_empties": n_analyzed - n_cells,
        "output_average_counts_per_cell": (out_in_cells / n_cells) if n_cells else None,
        "ratio_of_found_cells_to_expected_cells": (n_cells / expected_cells)
        if (expected_cells is not None and expected_cells != 0)
        else None,
        "fraction_of_analyzed_droplets_that_are_nonempty": (n_cells / n_analyzed) if n_analyzed else None,
    }


# ----------------------------------------------------------------------------
# removal_vs_expectation  (mirrors assess_overall_count_removal)
# ----------------------------------------------------------------------------
def compute_removal_vs_expectation(adata, raw_full_adata, input_layer_key: str, out_key: str):
    """Returns (section_dict, warnings, aux). May raise ValueError (whole-dataset case)."""
    warnings: list[dict] = []
    cells = adata.obs["cell_probability"] > consts.CELL_PROB_CUTOFF
    initial_counts = adata.layers[input_layer_key][cells.values].sum()
    removed_counts = initial_counts - adata.layers[out_key][cells.values].sum()
    removed_percentage = removed_counts / initial_counts * 100

    # empty-droplet UMI counts, used by the report's histogram (aux only).
    log_counts = np.log10(np.array(adata.layers[input_layer_key].sum(axis=1)).squeeze())
    empty_log_counts = np.array(
        raw_full_adata.X[[bc not in adata.obs_names for bc in raw_full_adata.obs_names]].sum(axis=1)
    ).squeeze()
    empty_log_counts = np.log10(empty_log_counts[empty_log_counts > consts.LOW_UMI_CUTOFF])

    estimated_ambient_per_droplet = np.exp(adata.uns["empty_droplet_size_lognormal_loc"]).item()
    expected_fraction_removed_from_cells = estimated_ambient_per_droplet * cells.sum() / initial_counts

    fpr = adata.uns["target_false_positive_rate"].item()
    cohort_mode = not isinstance(fpr, float)
    if not cohort_mode:
        expected_percentage = (expected_fraction_removed_from_cells + fpr) * 100
    else:
        expected_percentage = expected_fraction_removed_from_cells * 100

    diff = np.abs(expected_percentage - removed_percentage)
    if diff <= 0.5:
        agreement = "great"
    elif diff <= 1:
        agreement = "decent"
    elif diff <= 5:
        agreement = "slightly_low" if removed_percentage < expected_percentage else "slightly_high"
    elif removed_percentage - expected_percentage > 5:
        agreement = "too_high"
        warnings.append(
            _warning(
                "removed_more_than_expected",
                "warning",
                "Algorithm removed more counts overall than naive expectations.",
            )
        )
    else:  # expected_percentage - removed_percentage > 5
        agreement = "too_low"
        warnings.append(
            _warning(
                "removed_fewer_than_expected",
                "warning",
                "Algorithm removed fewer counts overall than naive expectations.",
            )
        )

    section = {
        "removed_percentage": _py(removed_percentage),
        "expected_percentage": _py(expected_percentage),
        "estimated_ambient_per_droplet": _py(estimated_ambient_per_droplet),
        "agreement": agreement,
    }
    aux = {
        "cells": cells,
        "initial_counts": _py(initial_counts),
        "removed_counts": _py(removed_counts),
        "expected_fraction_removed_from_cells": _py(expected_fraction_removed_from_cells),
        "log_counts": log_counts,
        "empty_log_counts": empty_log_counts,
        "cohort_mode": cohort_mode,
        "fpr": fpr,
    }
    return section, warnings, aux


# ----------------------------------------------------------------------------
# convergence  (mirrors assess_learning_curve)
# ----------------------------------------------------------------------------
def _null_convergence() -> dict[str, Any]:
    return {
        "computed": False,
        "convergence_indicator": None,
        "overall_change_in_train_elbo": None,
        "final_train_elbo": None,
        "final_test_elbo": None,
        "checks": {
            "large_spikes_in_train_elbo": None,
            "large_deviation_in_train_elbo": None,
            "low_end_in_train_elbo": None,
            "non_monotonic_train_elbo": None,
            "backtracking_train_elbo": None,
            "backtracking_epoch": None,
            "runaway_test_elbo": None,
            "non_convergence_train_elbo": None,
        },
        "verdict": None,
    }


def compute_convergence(
    adata,
    spike_size: float = LEARNING_CURVE_SPIKE_SIZE,
    deviation_size: float = LEARNING_CURVE_DEVIATION_SIZE,
    monotonicity_cutoff: float = LEARNING_CURVE_MONOTONICITY_CUTOFF,
):
    """Returns (section_dict, warnings).  computed=False when not assessable."""
    warnings: list[dict] = []
    section = _null_convergence()

    if "learning_curve_train_elbo" not in adata.uns.keys():
        return section, warnings

    train = np.asarray(adata.uns["learning_curve_train_elbo"])
    test = np.asarray(adata.uns.get("learning_curve_test_elbo", []))
    epochs = adata.uns.get("learning_curve_train_epoch", train)

    # convergence_indicator and overall change are defined even for short runs.
    if len(train) > 20:
        convergence_indicator = float(
            np.mean(np.abs([(train[i] - train[i - 1]) for i in range(-3, -1)])) / np.std(train[-20:])
        )
    else:
        convergence_indicator = None
    overall_change = float(train[-1] - train[0]) if len(train) > 0 else 0.0
    section["convergence_indicator"] = _py(convergence_indicator)
    section["overall_change_in_train_elbo"] = _py(overall_change)
    section["final_train_elbo"] = _py(train[-1]) if len(train) > 0 else None
    section["final_test_elbo"] = _py(test[-1]) if len(test) > 0 else None

    if len(epochs) == 0 or epochs[-1] < 50:
        # short run: cannot analyze the curve
        section["computed"] = False
        if len(epochs) > 0:
            warnings.append(_warning("short_run", "info", f"Short run of only {epochs[-1]} epochs"))
        return section, warnings

    train_elbo_min_max = np.percentile(train, q=[5, 95])
    train_elbo_range = train_elbo_min_max.max() - train_elbo_min_max.min()

    large_spikes_in_train = bool(np.any((train[46:] - train[45:-1]) < -train_elbo_range * spike_size))

    second_half = train[(len(train) // 2) :]
    large_deviation_in_train = bool(np.any(second_half < np.median(second_half) - train_elbo_range * deviation_size))

    half = len(train) // 2
    threequarter = len(train) * 3 // 4
    typical_end_variation = np.std(train[half:threequarter])
    low_end_in_train = bool(train[-1] < train.max() - 5 * typical_end_variation)

    non_monotonicity = ((train[46:] - train[45:-1]) < -3 * typical_end_variation).sum() / len(train)
    non_monotonic = bool(non_monotonicity > monotonicity_cutoff)

    def windowed_cumsum(x, n=20):
        return np.array([np.cumsum(x[i : (i + n)])[-1] for i in range(len(x) - n)])

    windowsize = 20
    tracking_trace = windowed_cumsum(train[1:] - train[:-1], n=windowsize)
    big_dip = -1 * (train[-1] - train[5]) / 10
    backtracking = bool(tracking_trace.min() < big_dip)
    backtracking_ind = int(np.argmin(tracking_trace) + windowsize)

    if len(test) > 0:
        halftest = len(test) // 2
        threequartertest = len(test) * 3 // 4
        typical_end_variation_test = np.std(test[halftest:threequartertest])
        runaway_test = bool(test[-1] < test.max() - 4 * typical_end_variation_test)
    else:
        runaway_test = False

    non_convergence = bool(np.mean([train[-1] - train[-2], train[-2] - train[-3]]) > 2 * typical_end_variation)

    section["computed"] = True
    section["checks"] = {
        "large_spikes_in_train_elbo": large_spikes_in_train,
        "large_deviation_in_train_elbo": large_deviation_in_train,
        "low_end_in_train_elbo": low_end_in_train,
        "non_monotonic_train_elbo": non_monotonic,
        "backtracking_train_elbo": backtracking,
        "backtracking_epoch": backtracking_ind if backtracking else None,
        "runaway_test_elbo": runaway_test,
        "non_convergence_train_elbo": non_convergence,
    }

    if large_spikes_in_train:
        warnings.append(_warning("large_spikes_in_train_elbo", "warning", "Large spikes in training ELBO."))
    if large_deviation_in_train:
        warnings.append(
            _warning(
                "large_deviation_in_train_elbo",
                "warning",
                "Large deviation in training ELBO from max value late in learning.",
            )
        )
    if low_end_in_train:
        warnings.append(
            _warning("low_end_in_train_elbo", "warning", "Large deviation in training ELBO from max value at end.")
        )
    if non_monotonic:
        warnings.append(_warning("non_monotonic_train_elbo", "warning", "Non-monotonic training ELBO."))
    if backtracking:
        warnings.append(_warning("backtracking_train_elbo", "info", "Back-tracking in training ELBO."))
    if runaway_test:
        warnings.append(
            _warning("runaway_test_elbo", "warning", "Final test ELBO is much lower than the max test ELBO.")
        )
    if non_convergence:
        warnings.append(_warning("non_convergence_train_elbo", "warning", "Non-convergence of training ELBO."))

    if large_spikes_in_train or large_deviation_in_train:
        section["verdict"] = "unusual"
    elif low_end_in_train or non_monotonic or runaway_test:
        section["verdict"] = "slightly_unusual"
    elif non_convergence:
        section["verdict"] = "non_convergence"
    else:
        section["verdict"] = "normal"

    return section, warnings


# ----------------------------------------------------------------------------
# per_gene  (mirrors assess_count_removal_per_gene)
# ----------------------------------------------------------------------------
def compute_per_gene(adata, raw_full_adata, input_layer_key: str = "raw", r_squared_cutoff: float = PER_GENE_R_CUTOFF):
    """Returns (section_dict, warnings, aux).

    Requires generate_summary_plots' pre-compute to have populated
    adata.var['n_removed'], 'fraction_removed', and f'n_{input_layer_key}_cells'.
    """
    warnings: list[dict] = []
    cells = adata.obs["cell_probability"] > consts.CELL_PROB_CUTOFF
    counts = np.array(raw_full_adata.X.sum(axis=1)).squeeze()
    clims = [
        adata.obs[f"n_{input_layer_key}"][~cells].mean() / 2,
        np.percentile(adata.obs[f"n_{input_layer_key}"][cells].values, q=2),
    ]
    if np.isnan(clims[0]):
        clims[0] = counts.min()

    ambient_profile_unreliable = False
    if "approximate_ambient_profile" in adata.uns.keys():
        approximate_ambient_profile = np.asarray(adata.uns["approximate_ambient_profile"])
    else:
        empty_count_matrix = raw_full_adata[(counts > clims[0]) & (counts < clims[1])].X
        if empty_count_matrix.shape[0] > 100:
            approximate_ambient_profile = np.array(empty_count_matrix.mean(axis=0)).squeeze()
        else:
            ambient_profile_unreliable = True
            approximate_ambient_profile = np.array(raw_full_adata[counts < clims[1]].X.mean(axis=0)).squeeze()
        approximate_ambient_profile = approximate_ambient_profile / approximate_ambient_profile.sum()

    y = adata.var["n_removed"] / adata.var["n_removed"].sum()

    cutoff = 1e-6
    logic = np.logical_not((approximate_ambient_profile < cutoff) | (y < cutoff))
    r_result = scipy.stats.pearsonr(np.log(approximate_ambient_profile[logic]), np.log(y[logic]))
    r_squared = r_result.statistic if hasattr(r_result, "statistic") else r_result[0]
    meets_expectation = bool(r_squared > r_squared_cutoff)
    if not meets_expectation:
        warnings.append(
            _warning(
                "per_gene_removal_ambient_mismatch",
                "warning",
                "Per-gene removal does not closely match a naive estimate of ambient RNA from empty "
                "droplets.  Does it look like CellBender correctly identified the empty droplets?",
            )
        )

    percentile = 90
    genecount_lowlim = int(np.percentile(adata.var[f"n_{input_layer_key}"], q=percentile))

    analyzed = adata.var[adata.var["cellbender_analyzed"]]
    top = (
        analyzed[analyzed[f"n_{input_layer_key}"] > genecount_lowlim]
        .sort_values(by="fraction_removed", ascending=False)
        .head(TOP_REMOVED_GENES_MAX)
    )
    top_removed_genes = [
        {
            "gene": str(gene),
            "n_raw": _py(row[f"n_{input_layer_key}"]),
            "n_removed": _py(row["n_removed"]),
            "fraction_removed": _py(row["fraction_removed"]),
        }
        for gene, row in top.iterrows()
    ]

    high_removal = adata.var[
        (adata.var[f"n_{input_layer_key}_cells"] > genecount_lowlim)
        & (adata.var["fraction_removed"] > HIGH_REMOVAL_FRACTION)
    ].index
    high_removal_genes = [str(g) for g in high_removal]
    for g in high_removal_genes:
        # message matches the HTML report's "Summary of warnings" text exactly
        msg = f"Expression of gene {g} decreases quite a bit"
        warnings.append(_warning("high_removal_gene", "warning", msg, detail=g))

    section = {
        "ambient_correlation_pearson_r": _py(r_squared),
        "meets_expectation": meets_expectation,
        "n_genes_analyzed": int(adata.var["cellbender_analyzed"].sum()),
        "n_genes_high_removal": len(high_removal_genes),
        "high_removal_genes": high_removal_genes,
        "top_removed_genes": top_removed_genes,
    }
    aux = {
        "approximate_ambient_profile": approximate_ambient_profile,
        "y": y,
        "genecount_lowlim": genecount_lowlim,
        "r_squared": _py(r_squared),
        "ambient_profile_unreliable": ambient_profile_unreliable,
    }
    return section, warnings, aux


# ----------------------------------------------------------------------------
# Assembly + IO
# ----------------------------------------------------------------------------
def assemble_summary_metrics(
    run_metadata: dict,
    counts: dict,
    cells: dict,
    convergence: dict,
    removal_vs_expectation: dict | None,
    per_gene: dict | None,
    warnings: list[dict],
) -> dict[str, Any]:
    """Combine the section dicts into the full schema object."""
    return {
        "schema_version": SCHEMA_VERSION,
        "run_metadata": run_metadata,
        "counts": counts,
        "cells": cells,
        "convergence": convergence,
        "removal_vs_expectation": removal_vs_expectation,
        "per_gene": per_gene,
        "warnings": warnings,
    }


def write_summary_metrics_json(metrics: dict, path: str) -> str:
    """Serialize the metrics dict to JSON at the given path."""
    with open(path, mode="w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2, sort_keys=False)
    return path
