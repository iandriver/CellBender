"""Tests for structured summary metrics (report_metrics.py) and that the JSON
matches what the HTML report (report.py assess_* functions) computes."""

import json
import os

import anndata
import numpy as np
import pytest
import scipy.sparse as sp

from cellbender.remove_background import consts, report_metrics

SCHEMA_PATH = os.path.join(os.path.dirname(report_metrics.__file__), "metrics_schema.json")

jsonschema = pytest.importorskip("jsonschema")


def _precompute_var(adata, input_layer_key="raw", out_key="cellbender"):
    """Replicate generate_summary_plots' in-place var pre-compute."""
    cells = adata.obs["cell_probability"] > consts.CELL_PROB_CUTOFF
    adata.var["n_removed"] = adata.var[f"n_{input_layer_key}"] - adata.var[f"n_{out_key}"]
    adata.var["fraction_removed"] = adata.var["n_removed"] / (adata.var[f"n_{input_layer_key}"] + 1e-5)
    adata.var["fraction_remaining"] = adata.var[f"n_{out_key}"] / (adata.var[f"n_{input_layer_key}"] + 1e-5)
    adata.var[f"n_{input_layer_key}_cells"] = np.array(
        adata.layers[input_layer_key][cells.values].sum(axis=0)
    ).squeeze()
    adata.var[f"n_{out_key}_cells"] = np.array(adata.layers[out_key][cells.values].sum(axis=0)).squeeze()
    adata.var["n_removed_cells"] = adata.var[f"n_{input_layer_key}_cells"] - adata.var[f"n_{out_key}_cells"]
    n_in_cells = adata.var[f"n_{input_layer_key}_cells"] + 1e-5
    adata.var["fraction_removed_cells"] = adata.var["n_removed_cells"] / n_in_cells
    adata.var["fraction_remaining_cells"] = adata.var[f"n_{out_key}_cells"] / n_in_cells


@pytest.fixture
def synthetic_report_adata():
    """Build an AnnData mimicking load_anndata_from_input_and_output output,
    plus a full-raw AnnData (raw_full_adata) with extra empty droplets."""
    rng = np.random.RandomState(0)
    n_analyzed, n_genes = 60, 25
    n_full = 300

    # raw counts for analyzed droplets: ~half are cells (high counts), half empty
    raw = rng.poisson(lam=3.0, size=(n_analyzed, n_genes)).astype(float)
    is_cell = np.zeros(n_analyzed, dtype=bool)
    is_cell[:30] = True
    raw[is_cell] += rng.poisson(lam=40.0, size=(is_cell.sum(), n_genes))
    # gene 0 is highly expressed in cells (top decile) so it is eligible to be
    # flagged for heavy removal
    raw[is_cell, 0] += rng.poisson(lam=300.0, size=is_cell.sum())

    # cellbender output removes ~10% of counts from cells only (empties untouched),
    # and removes ~90% of the highly-expressed gene 0 from cells
    out = raw.copy()
    out[is_cell] = np.floor(out[is_cell] * 0.9)
    out[is_cell, 0] = np.floor(raw[is_cell, 0] * 0.1)

    cell_prob = np.where(is_cell, 0.99, 0.01)

    adata = anndata.AnnData(
        X=sp.csr_matrix(out),
        obs={"cell_probability": cell_prob},
        layers={"raw": sp.csr_matrix(raw), "cellbender": sp.csr_matrix(out)},
    )
    adata.obs_names = [f"cell{i}" for i in range(n_analyzed)]
    adata.var_names = [f"GENE{i}" for i in range(n_genes)]
    adata.obs["n_raw"] = np.array(raw.sum(axis=1)).squeeze()
    adata.var["n_raw"] = np.array(raw.sum(axis=0)).squeeze()
    adata.var["n_cellbender"] = np.array(out.sum(axis=0)).squeeze()
    adata.var["cellbender_analyzed"] = True

    # uns fields the report relies on
    adata.uns["target_false_positive_rate"] = np.array([0.01])
    adata.uns["empty_droplet_size_lognormal_loc"] = np.array(np.log(8.0))
    adata.uns["fraction_data_used_for_testing"] = 0.1
    adata.uns["expected_cells"] = 30
    # a clean, converging learning curve (>50 epochs, monotonic plateau)
    epochs = np.arange(0, 60)
    train_elbo = -10000.0 * np.exp(-epochs / 8.0) - 1000.0 + rng.normal(scale=0.5, size=epochs.size)
    adata.uns["learning_curve_train_epoch"] = epochs
    adata.uns["learning_curve_train_elbo"] = train_elbo
    adata.uns["learning_curve_test_epoch"] = epochs
    adata.uns["learning_curve_test_elbo"] = train_elbo - 50.0

    _precompute_var(adata)

    # raw_full: analyzed barcodes + extra low-count empties
    extra = rng.poisson(lam=1.0, size=(n_full - n_analyzed, n_genes)).astype(float)
    full = np.vstack([raw, extra])
    raw_full = anndata.AnnData(X=sp.csr_matrix(full))
    raw_full.obs_names = list(adata.obs_names) + [f"empty{i}" for i in range(n_full - n_analyzed)]
    raw_full.var_names = list(adata.var_names)

    return adata, raw_full


@pytest.fixture
def schema():
    with open(SCHEMA_PATH) as f:
        return json.load(f)


def _build_metrics(adata, raw_full):
    run_metadata = report_metrics.compute_run_metadata(adata, "raw_input.h5", "out_filtered.h5", out_key="cellbender")
    counts = report_metrics.compute_counts(adata, raw_full, "raw", "cellbender")
    cells = report_metrics.compute_cells(adata, "cellbender")
    convergence, w_conv = report_metrics.compute_convergence(adata)
    removal, w_rem, _ = report_metrics.compute_removal_vs_expectation(adata, raw_full, "raw", "cellbender")
    per_gene, w_gene, _ = report_metrics.compute_per_gene(adata, raw_full, "raw")
    warnings = w_rem + w_conv + w_gene
    return report_metrics.assemble_summary_metrics(
        run_metadata, counts, cells, convergence, removal, per_gene, warnings
    )


def test_schema_is_valid_draft202012(schema):
    jsonschema.Draft202012Validator.check_schema(schema)


def test_metrics_validate_against_schema(synthetic_report_adata, schema):
    adata, raw_full = synthetic_report_adata
    metrics = _build_metrics(adata, raw_full)
    jsonschema.Draft202012Validator(schema).validate(metrics)


def test_json_roundtrip_validates(synthetic_report_adata, schema, tmp_path):
    adata, raw_full = synthetic_report_adata
    metrics = _build_metrics(adata, raw_full)
    path = str(tmp_path / "out_metrics.json")
    report_metrics.write_summary_metrics_json(metrics, path)
    with open(path) as f:
        loaded = json.load(f)
    jsonschema.Draft202012Validator(schema).validate(loaded)
    assert loaded["schema_version"] == report_metrics.SCHEMA_VERSION


def test_counts_are_internally_consistent(synthetic_report_adata):
    adata, raw_full = synthetic_report_adata
    counts = report_metrics.compute_counts(adata, raw_full, "raw", "cellbender")
    assert counts["total_counts_removed"] == pytest.approx(counts["total_raw_counts"] - counts["total_output_counts"])
    # removal happens only in cells in this fixture
    assert counts["total_counts_removed"] == pytest.approx(counts["total_counts_removed_from_cells"])
    assert 0 <= counts["fraction_counts_removed"] <= 1


def test_removal_matches_handcomputed(synthetic_report_adata):
    adata, raw_full = synthetic_report_adata
    section, _, aux = report_metrics.compute_removal_vs_expectation(adata, raw_full, "raw", "cellbender")
    cells = (adata.obs["cell_probability"] > consts.CELL_PROB_CUTOFF).values
    initial = adata.layers["raw"][cells].sum()
    removed = initial - adata.layers["cellbender"][cells].sum()
    assert section["removed_percentage"] == pytest.approx(removed / initial * 100)
    assert section["agreement"] in {"great", "decent", "slightly_low", "slightly_high", "too_high", "too_low"}


def test_per_gene_flags_heavy_removal(synthetic_report_adata):
    adata, raw_full = synthetic_report_adata
    section, warnings, _ = report_metrics.compute_per_gene(adata, raw_full, "raw")
    # gene 0 had 90% removed and high counts -> should be flagged
    assert "GENE0" in section["high_removal_genes"]
    assert any(w["code"] == "high_removal_gene" and w["detail"] == "GENE0" for w in warnings)
    assert len(section["top_removed_genes"]) <= report_metrics.TOP_REMOVED_GENES_MAX


def test_convergence_clean_curve_is_normal(synthetic_report_adata):
    adata, _ = synthetic_report_adata
    section, warnings = report_metrics.compute_convergence(adata)
    assert section["computed"] is True
    assert section["verdict"] == "normal"
    assert section["checks"]["large_spikes_in_train_elbo"] is False


def test_convergence_short_run_not_computed(synthetic_report_adata):
    adata, _ = synthetic_report_adata
    adata.uns["learning_curve_train_epoch"] = np.arange(0, 30)
    adata.uns["learning_curve_train_elbo"] = adata.uns["learning_curve_train_elbo"][:30]
    section, warnings = report_metrics.compute_convergence(adata)
    assert section["computed"] is False
    assert any(w["code"] == "short_run" for w in warnings)


@pytest.fixture
def report_module():
    """Import cellbender.remove_background.report with its heavy/IO-only
    dependencies stubbed, so the render functions can be exercised without
    torch or a Jupyter kernel.  matplotlib runs headless (Agg)."""
    import importlib
    import sys
    import types
    from unittest import mock

    os.environ["MPLBACKEND"] = "Agg"

    stubbed = ["torch", "IPython", "IPython.display", "cellbender.remove_background.downstream"]
    saved = {k: sys.modules.get(k) for k in stubbed}

    # torch: imported by report.py but unused by the assess_* functions
    sys.modules["torch"] = mock.MagicMock()

    # IPython.display: replace display/Markdown/HTML with no-ops
    ipy = types.ModuleType("IPython")
    ipy.get_ipython = lambda: None  # matplotlib probes these when drawing
    ipy.version_info = (8, 24, 0)
    ipy_display = types.ModuleType("IPython.display")
    ipy_display.display = lambda *a, **k: None
    ipy_display.Markdown = lambda x: x
    ipy_display.HTML = lambda x: x
    ipy.display = ipy_display
    sys.modules["IPython"] = ipy
    sys.modules["IPython.display"] = ipy_display

    # downstream: only used by data-loading paths, not by assess_*
    downstream = types.ModuleType("cellbender.remove_background.downstream")
    downstream._load_anndata_from_input_and_decontx = mock.MagicMock()
    downstream.load_anndata_from_input = mock.MagicMock()
    downstream.load_anndata_from_input_and_output = mock.MagicMock()
    sys.modules["cellbender.remove_background.downstream"] = downstream

    sys.modules.pop("cellbender.remove_background.report", None)
    report = importlib.import_module("cellbender.remove_background.report")
    import matplotlib.pyplot as plt

    plt.show = lambda *a, **k: None  # headless: don't probe the stubbed IPython

    yield report

    plt.close("all")
    sys.modules.pop("cellbender.remove_background.report", None)
    for k, v in saved.items():
        if v is None:
            sys.modules.pop(k, None)
        else:
            sys.modules[k] = v


def test_html_render_matches_json_metrics(report_module, synthetic_report_adata):
    """The numbers the HTML report renders (assess_* return values) are exactly
    the numbers written to the JSON metrics."""
    report = report_module
    adata, raw_full = synthetic_report_adata

    report.report_warnings = []
    report.structured_warnings = []

    overall = report.assess_overall_count_removal(adata, raw_full_adata=raw_full, out_key="cellbender")
    convergence = report.assess_learning_curve(adata)
    per_gene = report.assess_count_removal_per_gene(adata, raw_full_adata=raw_full, extended=False)

    exp_overall, w1, _ = report_metrics.compute_removal_vs_expectation(adata, raw_full, "raw", "cellbender")
    exp_conv, w2 = report_metrics.compute_convergence(adata)
    exp_pg, w3, _ = report_metrics.compute_per_gene(adata, raw_full, "raw")

    assert overall == exp_overall
    assert convergence == exp_conv
    assert per_gene == exp_pg

    # warnings rendered into the HTML summary match the structured JSON warnings
    expected = w1 + w2 + w3
    assert report.report_warnings == [w["message"] for w in expected]
    assert [w["code"] for w in report.structured_warnings] == [w["code"] for w in expected]


def test_write_metrics_json_end_to_end(report_module, synthetic_report_adata, schema, tmp_path, monkeypatch):
    """The production write path (_write_metrics_json driven by METRICS_JSON_FILE)
    produces a schema-valid file containing the rendered warnings."""
    report = report_module
    adata, raw_full = synthetic_report_adata
    report.report_warnings = []
    report.structured_warnings = []

    sections = {
        "removal_vs_expectation": report.assess_overall_count_removal(
            adata, raw_full_adata=raw_full, out_key="cellbender"
        ),
        "convergence": report.assess_learning_curve(adata),
        "per_gene": report.assess_count_removal_per_gene(adata, raw_full_adata=raw_full, extended=False),
    }

    path = str(tmp_path / "sample_metrics.json")
    monkeypatch.setenv("METRICS_JSON_FILE", path)
    report._write_metrics_json(adata, raw_full, "input.h5", "output.h5", "raw", "cellbender", sections)

    with open(path) as f:
        loaded = json.load(f)
    jsonschema.Draft202012Validator(schema).validate(loaded)
    assert loaded["run_metadata"]["target_fpr"] == 0.01
    assert len(loaded["warnings"]) == len(report.structured_warnings)
    assert loaded["per_gene"] == sections["per_gene"]


def test_cohort_mode_target_fpr_is_null(synthetic_report_adata, schema):
    adata, raw_full = synthetic_report_adata
    adata.uns["target_false_positive_rate"] = np.array(["cohort"])
    meta = report_metrics.compute_run_metadata(adata, "in.h5", "out.h5", out_key="cellbender")
    assert meta["cohort_mode"] is True
    assert meta["target_fpr"] is None
    jsonschema.Draft202012Validator(schema["properties"]["run_metadata"]).validate(meta)
