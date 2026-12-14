"""The per-row outputs of :func:`msinf.evaluate.score`: PSIS-LOO and the fitted frame.

Unit-level: the fit that feeds them is tested elsewhere, and what is worth
pinning here is the arithmetic and the alignment -- that a row's prediction is
in the row's own units, that an incidence row carries its cell's score, and that
a held-out row's fitted value is not informed by the row itself.
"""

import numpy as np
import pandas as pd

from msinf.dtypes import set_precision

set_precision("f64")

from fixtures import toy_setup
from numpyro import handlers

from msinf.evaluate import _common, _fitted_frame, _observation_bundle, _per_draw_terms, _pointwise_elpd, _psis_loo
from msinf.model import hierarchical_model, model_kwargs_for_sampler


def test_loo_sits_below_the_in_sample_elpd_and_reports_one_k_per_unit():
    rng = np.random.default_rng(0)
    loglik = rng.normal(-3.0, 0.4, size=(400, 6))
    loo, khat = _psis_loo(loglik)
    assert loo.shape == khat.shape == (6,)
    assert np.all(loo <= _pointwise_elpd(loglik) + 1e-12)
    assert np.all(khat < 0.7)


def test_loo_of_nothing_is_nothing():
    loo, khat = _psis_loo(np.zeros((10, 0)))
    assert loo.size == khat.size == 0


def test_the_fitted_frame_puts_each_row_beside_its_predictive_in_its_own_units():
    frame = pd.DataFrame(
        {
            "type": [1, 1, 2],
            "numer": [10.0, 20.0, 3.0],
            "denom": [10.0, 10.0, 6.0],
            "site_i": [0, 0, 1],
            "age_bracket": [1, 2, 1],
            "age0": [0.0, 1.0, 0.0],
            "age1": [1.0, 5.0, 5.0],
        }
    )
    reps = {"inc": np.array([[5.0, 10.0], [15.0, 30.0]]), "prev_m": np.array([[2.0], [4.0]])}
    pits = {"inc": np.array([0.2, 0.9]), "prev_m": np.array([0.5])}
    n_age_groups = 2
    # cells are site * n_age_groups + (age_bracket - 1): rows 0 and 1 are cells 0 and 1
    terms = {
        "loglik_inc": np.log(np.array([[0.5, 0.1, 1.0, 1.0], [0.5, 0.3, 1.0, 1.0]])),
        "loglik_prev_m": np.log(np.array([[0.2], [0.4]])),
        "fit_inc": np.array([[1.0, 2.0], [3.0, 4.0]]),
        "fit_prev_m": np.array([[0.4], [0.6]]),
    }
    loo = {"inc": np.array([-1.0, -2.0, np.nan, np.nan]), "prev_m": np.array([-3.0])}
    out = _fitted_frame(frame, reps, pits, terms, n_age_groups, loo)

    assert list(out["stream"]) == ["incidence", "incidence", "prevalence"]
    np.testing.assert_allclose(out["observed"], [1.0, 2.0, 0.5])
    # replicate counts over the row's denominator: 5/10 and 15/10 for the first row
    np.testing.assert_allclose(out["pred_q50"], [1.0, 2.0, 0.5])
    # the posterior mean of each row's expected rate, over the draws
    np.testing.assert_allclose(out["fitted"], [2.0, 3.0, 0.5])
    np.testing.assert_allclose(out["pit"], [0.2, 0.9, 0.5])
    np.testing.assert_allclose(out["elpd"], [np.log(0.5), np.log(0.2), np.log(0.3)])
    np.testing.assert_allclose(out["loo"], [-1.0, -2.0, -3.0])
    assert list(out["elpd_unit"]) == ["cell", "cell", "row"]


def test_a_held_out_rows_fitted_value_ignores_its_own_observation():
    model_kwargs, _ = toy_setup()
    sampler_kwargs = model_kwargs_for_sampler(model_kwargs)
    trace = handlers.trace(handlers.seed(hierarchical_model, rng_seed=0)).get_trace(**sampler_kwargs)
    draw = {name: site["value"] for name, site in trace.items() if site["type"] == "sample" and not site["is_observed"]}

    train = _observation_bundle(sampler_kwargs)
    # The training rows again as a held-out fold, every count changed. Their study
    # effects come from the training rows, so their fitted values do not move.
    holdout = {stream: dict(rows) for stream, rows in train.items()}
    holdout["inc"]["numer"] = holdout["inc"]["numer"] * 3.0
    holdout["prev_m"]["numer"] = holdout["prev_m"]["numer"] // 2
    terms = _per_draw_terms(
        draw,
        parameters=sampler_kwargs["parameters"],
        curves=sampler_kwargs["curves"],
        common=_common(sampler_kwargs),
        bundles={"train": train, "holdout": holdout},
    )
    for stream in ("inc", "prev_m"):
        np.testing.assert_allclose(terms["holdout"][f"fit_{stream}"], terms["train"][f"fit_{stream}"])
        assert f"cond_{stream}" not in terms["holdout"]
    assert not np.allclose(terms["holdout"]["loglik_inc"], terms["train"]["loglik_inc"])
