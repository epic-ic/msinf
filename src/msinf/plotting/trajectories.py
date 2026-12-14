"""Per-study age trajectories of prevalence and incidence, with uncertainty bands.

The site overlays in :mod:`.prevalence` and :mod:`.incidence` summarise the
model at each observation's age bin. This draws the whole curve instead: dmeq is
solved on the full age grid for a sample of posterior draws, and each site is
drawn with its observations on top. :func:`plot_study_trajectories` shows one
study in detail; :func:`plot_all_study_trajectories` puts every site of every
study on one grid per outcome.

Three kinds of band, chosen by ``effects``
-------------------------------------------
The study effects ``u`` (incidence) and ``w`` (prevalence), the site-age effect
``v_jk`` and the beta-binomial overdispersion are integrated out of the fit, so
none of them are in the samples file. A band that leaves them out describes the
mechanistic curve only, and a study whose level the study effect absorbed will
sit well outside it. So:

* ``none`` -- parameter uncertainty only: the curve with ``u = 0``, ``w = 0``.
* ``population`` -- what a *new* study at these sites would see: ``u`` and ``w``
  drawn from their fitted population distributions.
* ``conditional`` -- this study's fitted level: ``u`` and ``w`` drawn from their
  posterior given the study's rows in the data table. That posterior is the
  Gauss-Hermite quadrature the likelihood already integrates over, reweighted by
  the study's node log-likelihood from :mod:`msinf.likelihood`, so it cannot
  disagree with what the fit integrated.

:func:`plot_study_trajectories` also draws a predictive band with ``v_jk`` and
the beta overdispersion added. Those are drawn independently at each age, which
gives the right marginal at each age and the wrong joint across ages, so the
band is to be read vertically and not as a set of plausible curves. Every band
is for the *rate* an infinitely large sample would measure, not for counts:
sampling noise belongs to the data, and is drawn there as each point's CI.

The curves use dmeq's default demography, so for a fit with ``mortality_csv``
set they are not exactly the curves the likelihood saw.
"""

from dataclasses import dataclass
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from scipy import stats
from scipy.special import expit, logit

from ..age_grid import class_fraction_weights
from ..compare import load_draws_npz
from ..curves import DEFAULT_HET_NODES
from ..data import encode_canonical_sites, load_observed_data, site_label_map, site_to_study_from_df
from ..likelihood import (
    GH_WEIGHTS,
    case_detection_scaling,
    incidence_cell_loglik_nodes,
    prevalence_row_loglik_nodes,
    study_effect_nodes,
)
from ..model import TYPE_INCIDENCE, TYPE_PREV_MICROSCOPY
from ..priors import DMEQ_OVERRIDE_PARAMS
from ._common import AGE_GRID, select_draw_indices, solve_curves

# dmeq solve(..) rows: 0 -> microscopy prevalence, 2 -> incidence (per person-day).
PREV_ROW = 0
INC_ROW = 2

EFFECTS = ("none", "population", "conditional")

# Case-detection codes as msinf.likelihood.case_detection_scaling reads them.
_DET_LABEL = {1: "Daily ACD", 2: "Weekly ACD (×rW)", 3: "PCD (×rP)", 6: "PCD (×rP)"}
_DET_COLOR = {1: "#444444", 2: "#d62728", 3: "#9467bd", 6: "#9467bd"}
_DET_LINESTYLE = {1: "-", 2: "--", 3: ":", 6: ":"}
_PREV_COLOR = "#1f77b4"

_OBSERVED_COLOR = "#2449d8"
_FITTED_COLOR = "#16823b"
_BAND_COLOR = "#b8df9c"
_BINNED_COLOR = "#e58a24"


@dataclass
class StudyTrajectories:
    """Per-age curves for every site in one study, one row per posterior draw.

    ``prev``/``inc`` are ``(D, n_sites, n_age)``: microscopy prevalence as a
    proportion and incidence per person-year, before case-detection scaling.
    ``prop`` is each site's population proportion per age class, the weight for
    averaging over an age bin. ``u``/``w`` are the study effects drawn for
    ``effects``, ``(D * n_rep,)`` with each posterior draw's replicates adjacent,
    and ``None`` when ``effects='none'``. ``prev_pred``/``inc_pred`` add ``v_jk``
    and the beta overdispersion on top, ``(D * n_rep, n_sites, n_age)``.
    """

    study_index: object
    sites: np.ndarray
    site_labels: list
    ages: np.ndarray
    prev: np.ndarray
    inc: np.ndarray
    prop: np.ndarray
    rW: np.ndarray
    rP: np.ndarray
    data: pd.DataFrame
    effects: str = "none"
    u: np.ndarray | None = None
    w: np.ndarray | None = None
    prev_pred: np.ndarray | None = None
    inc_pred: np.ndarray | None = None


def bin_means(per_person: np.ndarray, prop: np.ndarray, age0: np.ndarray, age1: np.ndarray) -> np.ndarray:
    """Population-weighted mean of a per-person curve over each row's age bin.

    ``per_person`` and ``prop`` are ``(..., n_rows, n_age)``: each row's site
    curve and its population proportions. Returns ``(..., n_rows)``. The same
    reduction as :func:`msinf.binning.weighted_bin_mean_batch`.
    """
    overlap = class_fraction_weights(age0, age1, AGE_GRID)
    return (overlap * per_person * prop).sum(-1) / np.clip((overlap * prop).sum(-1), 1e-12, None)


def study_effect_node_posterior(
    *,
    mu_inc: np.ndarray,
    numer_inc: np.ndarray,
    denom_inc: np.ndarray,
    case_det: np.ndarray,
    cell_id: np.ndarray,
    n_cells: int,
    p_prev: np.ndarray,
    numer_prev: np.ndarray,
    denom_prev: np.ndarray,
    rW: float,
    rP: float,
    sigma_c: float,
    sigma_p: float,
    alpha_c: float,
    alpha_p: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """The posterior over the quadrature nodes of one study's ``u`` and ``w``.

    Returns ``(u_nodes, u_prob, w_nodes, w_prob)``. The likelihood integrates
    each effect as ``sum_g GH_WEIGHTS[g] * L(node_g)``; normalising those terms
    gives the effect's posterior on the same grid. A stream with no rows in the
    study leaves its effect at the prior. ``mu_inc`` is per person-day, as the
    likelihood takes it.
    """
    u_nodes, w_nodes = (np.asarray(x) for x in study_effect_nodes(sigma_c, sigma_p))
    log_gh = np.log(GH_WEIGHTS)

    u_log = log_gh.copy()
    if len(mu_inc):
        u_log = u_log + np.asarray(incidence_cell_loglik_nodes(
            mu_inc=mu_inc, numer=numer_inc, denom=denom_inc, case_det=case_det,
            cell_id=cell_id, n_cells=n_cells, rW=rW, rP=rP, alpha_c=alpha_c, u_nodes=u_nodes,
        )).sum(0)
    w_log = log_gh.copy()
    if len(p_prev):
        w_log = w_log + np.asarray(prevalence_row_loglik_nodes(
            p=p_prev, numer=numer_prev, denom=denom_prev,
            theta_prev=1.0 / max(alpha_p, 1e-8), w_nodes=w_nodes,
        )).sum(0)

    def normalise(log_p):
        p = np.exp(log_p - log_p.max())
        return p / p.sum()

    return u_nodes, normalise(u_log), w_nodes, normalise(w_log)


def _draw_on_grid(rng, nodes: np.ndarray, prob: np.ndarray, size: int) -> np.ndarray:
    """Sample a node, then jitter uniformly within its cell so draws are continuous."""
    idx = rng.choice(len(nodes), size=size, p=prob)
    half = np.diff(nodes) / 2
    lo = np.concatenate([[half[0]], half])
    hi = np.concatenate([half, [half[-1]]])
    return nodes[idx] + rng.uniform(-lo[idx], hi[idx])


def _detection_scale(det: int, rW: np.ndarray, rP: np.ndarray) -> np.ndarray:
    """Each draw's case-detection scaling for code ``det``, ``(D, 1)`` to broadcast over ages."""
    return np.asarray(case_detection_scaling(det, rW, rP), dtype=float).reshape(-1, 1)


def _study_effects(rng, tr: StudyTrajectories, post: dict, idx: np.ndarray, *, n_rep: int, n_age_groups: int):
    """``(D, n_rep)`` draws of the study effects ``u`` and ``w`` under ``tr.effects``."""
    sigma_c, sigma_p = post["sigma_c"][idx], post["sigma_p"][idx]
    if tr.effects == "population":
        z = rng.standard_normal((2, len(idx), n_rep))
        return sigma_c[:, None] * z[0] - 0.5 * sigma_c[:, None] ** 2, sigma_p[:, None] * z[1]

    local = {s: j for j, s in enumerate(tr.sites)}
    inc_rows = tr.data[tr.data["type"] == TYPE_INCIDENCE]
    prev_rows = tr.data[tr.data["type"] == TYPE_PREV_MICROSCOPY]
    inc_site = inc_rows["site_i"].map(local).to_numpy(int)
    prev_site = prev_rows["site_i"].map(local).to_numpy(int)
    # Cells are numbered over the study's own sites; the age groups match the model's.
    cell_id = inc_site * n_age_groups + inc_rows["age_bracket"].to_numpy(int) - 1
    mu_inc = bin_means(
        tr.inc[:, inc_site] / 365.0, tr.prop[:, inc_site],
        inc_rows["age0"].to_numpy(float), inc_rows["age1"].to_numpy(float),
    )
    p_prev = bin_means(
        tr.prev[:, prev_site], tr.prop[:, prev_site],
        prev_rows["age0"].to_numpy(float), prev_rows["age1"].to_numpy(float),
    )

    u = np.empty((len(idx), n_rep))
    w = np.empty((len(idx), n_rep))
    for d, i in enumerate(idx):
        u_nodes, u_prob, w_nodes, w_prob = study_effect_node_posterior(
            mu_inc=mu_inc[d], numer_inc=inc_rows["numer"].to_numpy(float),
            denom_inc=inc_rows["denom"].to_numpy(float),
            case_det=inc_rows["case_detection"].to_numpy(int), cell_id=cell_id,
            n_cells=len(tr.sites) * n_age_groups,
            p_prev=p_prev[d], numer_prev=prev_rows["numer"].to_numpy(float),
            denom_prev=prev_rows["denom"].to_numpy(float),
            rW=float(post["rW"][i]), rP=float(post["rP"][i]),
            sigma_c=float(sigma_c[d]), sigma_p=float(sigma_p[d]),
            alpha_c=float(post["alpha_c"][i]), alpha_p=float(post["alpha_p"][i]),
        )
        u[d] = _draw_on_grid(rng, u_nodes, u_prob, n_rep)
        w[d] = _draw_on_grid(rng, w_nodes, w_prob, n_rep)
    return u, w


def _overdispersed(rng, tr: StudyTrajectories, u, w, alpha_c, alpha_p) -> tuple[np.ndarray, np.ndarray]:
    """The curves at each study-effect draw, with ``v_jk`` and the beta overdispersion added."""
    D, n_sites, n_age = tr.prev.shape
    n_rep = u.shape[1]
    # Site-age effect v ~ Gamma(1/alpha_c, alpha_c), mean 1, drawn per age point.
    shape = (1.0 / np.clip(alpha_c, 1e-8, None))[:, None, None, None]
    v = rng.gamma(shape, 1.0 / shape, size=(D, n_rep, n_sites, n_age))
    inc_pred = tr.inc[:, None] * np.exp(u)[:, :, None, None] * v

    # Beta half of the beta-binomial around q = sigmoid(logit(p) + w).
    q = expit(logit(np.clip(tr.prev, 1e-6, 1 - 1e-6))[:, None] + w[:, :, None, None])
    q = np.clip(q, 1e-12, 1 - 1e-12)
    theta = (1.0 / np.clip(alpha_p, 1e-8, None))[:, None, None, None]
    prev_pred = rng.beta(q * theta, (1 - q) * theta)
    return prev_pred.reshape(D * n_rep, n_sites, n_age), inc_pred.reshape(D * n_rep, n_sites, n_age)


def study_trajectories(
    samples_npz: Path,
    data_csv: Path,
    study_index,
    *,
    n_draws: int = 100,
    effects: str = "none",
    n_rep: int = 20,
    seed: int = 0,
    het_nodes: int = DEFAULT_HET_NODES,
) -> StudyTrajectories:
    """Solve dmeq for every site in ``study_index`` over ``n_draws`` posterior draws.

    ``study_index`` is the raw ``study_index`` value in ``data_csv``. ``effects``
    is one of :data:`EFFECTS` (see the module docstring); for the two predictive
    modes each posterior draw is replicated ``n_rep`` times. ``het_nodes`` should
    match the fit's ``het_nodes``.
    """
    if effects not in EFFECTS:
        raise ValueError(f"effects must be one of {EFFECTS}; got {effects!r}")
    post = load_draws_npz(samples_npz)
    df, site_labels = encode_canonical_sites(load_observed_data(Path(data_csv)))
    site_to_study, study_map, _ = site_to_study_from_df(df)
    return _study_trajectories(
        post, df, site_labels, site_to_study, study_map, study_index,
        n_draws=n_draws, effects=effects, n_rep=n_rep, seed=seed, het_nodes=het_nodes,
    )


def _study_trajectories(
    post, df, site_labels, site_to_study, study_map, study_index,
    *, n_draws, effects, n_rep, seed, het_nodes, overdispersion=True,
) -> StudyTrajectories:
    if study_index not in study_map:
        raise ValueError(f"study_index {study_index!r} not in data; have {sorted(study_map)}")
    sites = np.flatnonzero(site_to_study == study_map[study_index])

    idx = select_draw_indices(n_total=len(post["log_eir"]), n_eval=n_draws, seed=seed)
    kw = {
        "log_eir": post["log_eir"][idx][:, sites],
        "ft_study": post["ft_study"][idx],
        "site_to_study": site_to_study[sites],
        "core_params": {k: post[k][idx] for k in DMEQ_OVERRIDE_PARAMS if k in post},
        "het_nodes": het_nodes,
    }
    prev_raw, prop = solve_curves(curve_row=PREV_ROW, **kw)
    inc_raw, _ = solve_curves(curve_row=INC_ROW, **kw)
    # dmeq's rows are population-weighted; dividing by the age proportion gives per person.
    prop = np.clip(prop, 1e-12, None)

    labels = site_label_map(df, site_labels)
    tr = StudyTrajectories(
        study_index=study_index, sites=sites, site_labels=[labels[s] for s in sites],
        ages=AGE_GRID, prev=prev_raw / prop, inc=inc_raw / prop * 365.0, prop=prop,
        rW=post["rW"][idx], rP=post["rP"][idx], data=df[df["study_index"] == study_index], effects=effects,
    )
    if effects == "none":
        return tr
    rng = np.random.default_rng(seed)
    u, w = _study_effects(rng, tr, post, idx, n_rep=n_rep, n_age_groups=int(df["age_bracket"].max()))
    tr.u, tr.w = u.reshape(-1), w.reshape(-1)
    if overdispersion:
        tr.prev_pred, tr.inc_pred = _overdispersed(rng, tr, u, w, post["alpha_c"][idx], post["alpha_p"][idx])
    return tr


def _band(ax, x, draws, color, label):
    q = np.quantile(draws, [0.025, 0.25, 0.5, 0.75, 0.975], axis=0)
    ax.fill_between(x, q[0], q[4], color=color, alpha=0.15, lw=0)
    ax.fill_between(x, q[1], q[3], color=color, alpha=0.30, lw=0)
    ax.plot(x, q[2], color=color, lw=1.6, label=f"{label} (median, 50/95%)")


def _pred_band(ax, x, draws, color, label):
    lo, hi = np.quantile(draws, [0.025, 0.975], axis=0)
    ax.plot(x, lo, color=color, lw=1.0, ls="--", label=label)
    ax.plot(x, hi, color=color, lw=1.0, ls="--")


def plot_study_trajectories(
    tr: StudyTrajectories,
    *,
    max_age: float | None = None,
    log_inc: bool = False,
    out_png: Path | None = None,
):
    """One row per site: prevalence left, incidence right, data with 95% CIs on top.

    Shaded bands are parameter uncertainty (median, 50%, 95%). With predictive
    draws the dashed lines are their 95% band. Prevalence CIs are Jeffreys
    intervals, incidence CIs exact Poisson intervals with ``denom`` in
    person-years.
    """
    # Class midpoints; the last class is the absorbing [100, inf) compartment.
    x = tr.ages[:-1] + 0.5 * np.diff(tr.ages)
    n = len(tr.sites)
    fig, axes = plt.subplots(n, 2, figsize=(11, 3.2 * n), squeeze=False)
    data = tr.data
    max_age = max_age or float(data["age1"].max()) * 1.1
    pred_label = {"population": "new-study 95%", "conditional": "this-study 95%"}.get(tr.effects)

    for r, (s, lab) in enumerate(zip(tr.sites, tr.site_labels)):
        ax_p, ax_i = axes[r]
        sd = data[data["site_i"] == s]

        _band(ax_p, x, tr.prev[:, r, :-1], _PREV_COLOR, "model")
        if tr.prev_pred is not None:
            _pred_band(ax_p, x, tr.prev_pred[:, r, :-1], _PREV_COLOR, pred_label)
        pv = sd[sd["type"] == TYPE_PREV_MICROSCOPY]
        if len(pv):
            k, m = pv["numer"].to_numpy(float), pv["denom"].to_numpy(float)
            p = k / m
            lo = stats.beta.ppf(0.025, k + 0.5, m - k + 0.5)
            hi = stats.beta.ppf(0.975, k + 0.5, m - k + 0.5)
            mid = 0.5 * (pv["age0"] + pv["age1"]).to_numpy()
            ax_p.errorbar(mid, p, yerr=[p - lo, hi - p],
                          xerr=[mid - pv["age0"].to_numpy(), pv["age1"].to_numpy() - mid],
                          fmt="o", color="k", ms=4, capsize=2, lw=0.8, label="data (95% CI)")
        ax_p.set(xlim=(0, max_age), ylim=(0, 1), ylabel="microscopy prevalence", title=f"{lab}\nprevalence")

        iv = sd[sd["type"] == TYPE_INCIDENCE]
        for det in sorted(iv["case_detection"].astype(int).unique()) or [1]:
            color = _DET_COLOR.get(det, "#444444")
            scale = _detection_scale(det, tr.rW, tr.rP)
            _band(ax_i, x, tr.inc[:, r, :-1] * scale, color, _DET_LABEL.get(det, f"case_detection={det}"))
            if tr.inc_pred is not None:
                scale_pred = np.repeat(scale, len(tr.inc_pred) // len(scale), axis=0)
                _pred_band(ax_i, x, tr.inc_pred[:, r, :-1] * scale_pred, color, pred_label)
            dd = iv[iv["case_detection"] == det]
            if len(dd):
                k, t = dd["numer"].to_numpy(float), dd["denom"].to_numpy(float)
                rate = k / t
                lo = np.nan_to_num(stats.chi2.ppf(0.025, 2 * k) / 2 / t)
                hi = stats.chi2.ppf(0.975, 2 * (k + 1)) / 2 / t
                mid = 0.5 * (dd["age0"] + dd["age1"]).to_numpy()
                ax_i.errorbar(mid, rate, yerr=[rate - lo, hi - rate],
                              xerr=[mid - dd["age0"].to_numpy(), dd["age1"].to_numpy() - mid],
                              fmt="o", color=color, mec="k", ms=4, capsize=2, lw=0.8)
        ax_i.set(xlim=(0, max_age), ylabel="clinical incidence (per person-year)", title="incidence")
        if log_inc:
            ax_i.set_yscale("log")
        for ax in (ax_p, ax_i):
            ax.set_xlabel("age (years)")
            ax.legend(fontsize=7, frameon=False)

    fig.suptitle(f"study {tr.study_index}", y=1.0)
    fig.tight_layout()
    if out_png is not None:
        out_png = Path(out_png)
        out_png.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(out_png, dpi=150, bbox_inches="tight")
    return fig


def _fitted_draws(tr: StudyTrajectories, j: int, outcome: str, det: int = 1) -> tuple[np.ndarray, np.ndarray]:
    """Draws of site ``j``'s curve with its study effect and detection scaling, and the matching ``prop``.

    One row per posterior draw and study-effect replicate. The site-age effect
    and the observation overdispersion are left out.
    """
    if outcome == "incidence":
        curves, effect = tr.inc[:, j] * _detection_scale(det, tr.rW, tr.rP), tr.u
    else:
        curves, effect = tr.prev[:, j], tr.w
    prop = tr.prop[:, j]
    if effect is None:
        return curves, prop
    n_rep = len(effect) // len(curves)
    curves, prop = np.repeat(curves, n_rep, axis=0), np.repeat(prop, n_rep, axis=0)
    if outcome == "incidence":
        return curves * np.exp(effect[:, None]), prop
    return expit(logit(np.clip(curves, 1e-12, 1 - 1e-12)) + effect[:, None]), prop


def _plot_all_grid(trajectories, outcome, out_png, *, ncols, max_age, dpi, log_inc) -> Path:
    type_code = TYPE_INCIDENCE if outcome == "incidence" else TYPE_PREV_MICROSCOPY
    panels = []
    for tr in trajectories:
        for j, (site, label) in enumerate(zip(tr.sites, tr.site_labels)):
            rows = tr.data[(tr.data["site_i"] == site) & (tr.data["type"] == type_code)]
            if len(rows):
                panels.append((tr, j, label, rows))
    if not panels:
        raise ValueError(f"No {outcome} observations in the supplied data")

    nrows = -(-len(panels) // ncols)
    fig, axes = plt.subplots(nrows, ncols, figsize=(3.1 * ncols, 2.25 * nrows), squeeze=False)
    detection_codes = set()
    try:
        for ax, (tr, j, label, rows) in zip(axes.flat, panels):
            x = tr.ages[:-1] + 0.5 * np.diff(tr.ages)
            groups = rows.groupby("case_detection", sort=True) if outcome == "incidence" else [(1, rows)]
            visible_max = 0.0
            for det, group in groups:
                det = int(det)
                draws, prop = _fitted_draws(tr, j, outcome, det)
                # Line styles tell detection methods apart where a site has several.
                linestyle = _DET_LINESTYLE.get(det, "-") if outcome == "incidence" else "-"
                lo, median, hi = np.quantile(draws[:, :-1], [0.025, 0.5, 0.975], axis=0)
                ax.fill_between(x, lo, hi, color=_BAND_COLOR, alpha=0.65, lw=0)
                ax.plot(x, median, color=_FITTED_COLOR, lw=1.2, ls=linestyle)

                age0, age1 = group["age0"].to_numpy(float), group["age1"].to_numpy(float)
                mid = (age0 + age1) / 2
                observed = (group["numer"] / group["denom"]).to_numpy()
                ax.plot(mid, observed, "D", color=_OBSERVED_COLOR, ms=3, zorder=4)
                binned = bin_means(draws[:, None, :], prop[:, None, :], age0, age1)
                ax.plot(mid, np.median(binned, axis=0), "d", ms=4, mfc="white", mec=_BINNED_COLOR, mew=0.9, zorder=5)

                visible_max = max(
                    visible_max, float(hi[x <= max_age].max(initial=0)), float(observed[mid <= max_age].max(initial=0))
                )
                if outcome == "incidence":
                    detection_codes.add(det)
            title = str(label).replace("||", " · ").replace("_", " ")
            ax.set_title(f"{title} (study {tr.study_index})", fontsize=7, loc="left", wrap=True)
            ax.set_xlim(0, max_age)
            if outcome == "prevalence":
                ax.set_ylim(0, 1)
            elif log_inc:
                ax.set_yscale("log")
            else:
                # Scale to the visible ages, not the adult tail.
                ax.set_ylim(0, max(visible_max * 1.08, 1e-6))
            ax.tick_params(labelsize=7)
        for ax in list(axes.flat)[len(panels):]:
            ax.set_visible(False)

        handles = [
            Line2D([], [], marker="D", ls="", color=_OBSERVED_COLOR, ms=4, label="observed data"),
            Line2D([], [], color=_FITTED_COLOR, label="fitted model (posterior median)"),
            Patch(facecolor=_BAND_COLOR, alpha=0.65, label="95% pointwise credible interval"),
            Line2D([], [], marker="d", ls="", mfc="white", mec=_BINNED_COLOR, label="fitted age-group average"),
        ]
        for det in sorted(detection_codes):
            handles.append(Line2D([], [], color=_FITTED_COLOR, ls=_DET_LINESTYLE.get(det, "-"),
                                  label=_DET_LABEL.get(det, f"case detection {det}")))
        fig.legend(handles=handles, loc="lower center", ncol=3, fontsize=8, frameon=False)
        uncertainty = {
            "conditional": "parameters and conditional study effects",
            "population": "parameters and new-study effects",
            "none": "parameters",
        }[trajectories[0].effects]
        name = "Clinical incidence" if outcome == "incidence" else "Microscopy prevalence"
        fig.suptitle(f"{name} by age: {uncertainty}", fontsize=11)
        fig.supxlabel("Age (years)", y=0.075, fontsize=10)
        fig.supylabel("Incidence per person-year" if outcome == "incidence" else "Prevalence (proportion)", fontsize=10)
        fig.tight_layout(rect=(0.02, 0.09, 1, 0.965))
        out_png.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(out_png, dpi=dpi, bbox_inches="tight")
    finally:
        plt.close(fig)
    return out_png


def plot_all_study_trajectories(
    samples_npz: Path,
    data_csv: Path,
    outdir: Path,
    *,
    n_draws: int = 100,
    effects: str = "conditional",
    n_rep: int = 20,
    seed: int = 0,
    ncols: int = 4,
    max_age: float = 20.0,
    dpi: int = 200,
    log_inc: bool = False,
    studies=None,
    het_nodes: int = DEFAULT_HET_NODES,
) -> dict[str, Path]:
    """Save one PNG grid per outcome, a panel for every site with observations of it.

    Returns ``{"incidence": Path, "prevalence": Path}``. Curves include the
    case-detection scaling and the study effects ``effects`` names. Shading is
    the pointwise 95% credible interval; the site-age effect and observation
    overdispersion are left out. Orange diamonds are the posterior median of the
    population-weighted age-bin averages the likelihood compares with the data.
    Only microscopy prevalence is shown. ``data_csv`` is the whole table the fit
    encoded its sites from; ``studies`` limits the panels to those raw
    ``study_index`` values (the training studies of a holdout fit, say).
    ``het_nodes`` should match the fit's ``het_nodes``.
    """
    if effects not in EFFECTS:
        raise ValueError(f"effects must be one of {EFFECTS}; got {effects!r}")
    if min(n_draws, n_rep, ncols, dpi) < 1 or max_age <= 0:
        raise ValueError("n_draws, n_rep, ncols, dpi and max_age must be positive")
    post = load_draws_npz(samples_npz)
    df, labels = encode_canonical_sites(load_observed_data(Path(data_csv)))
    site_to_study, study_map, levels = site_to_study_from_df(df)
    wanted = None if studies is None else set(studies)
    trajectories = [
        _study_trajectories(
            post, df, labels, site_to_study, study_map, level,
            n_draws=n_draws, effects=effects, n_rep=n_rep, seed=seed, het_nodes=het_nodes, overdispersion=False,
        )
        for level in levels
        if wanted is None or level in wanted
    ]
    return {
        outcome: _plot_all_grid(
            trajectories, outcome, Path(outdir) / f"all_studies_{outcome}.png",
            ncols=ncols, max_age=max_age, dpi=dpi, log_inc=log_inc,
        )
        for outcome in ("incidence", "prevalence")
    }
