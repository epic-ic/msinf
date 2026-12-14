# msinf

Reproduction-focused comparison repo for Griffin-style malaria inference.

## Inputs

The inputs the default config fits are committed under `artifacts/inputs/`:

- `study_data_2014.csv` -- the observation table
- `eir_site_priors_griffin2014.csv` -- site EIR priors, columns `site_index,eir_estimate,eir_category`

Everything else under `artifacts/` is local and untracked.

## Run inference (Hydra)

Note: the runner sets NumPyro/XLA host device count to match `mcmc.num_chains`.

```bash
uv venv .venv          # any Python >= 3.11
source .venv/bin/activate
uv sync
python scripts/run_inference.py

# SA sampler variant (instead of HMC/NUTS)
python scripts/run_inference.py sampler=sa

# Override output location (otherwise defaults to Hydra run dir)
python scripts/run_inference.py run.outdir=[out dir]

# Float precision for the whole pipeline (default f32)
python scripts/run_inference.py run.precision=f64

# Active core subset via comma-delimited string
python scripts/run_inference.py 'core.active_core_csv=IC0,kc,phi0,phi1,uc'

# EIR-only core block
python scripts/run_inference.py core.active_core_csv=none

# Sweep parameter sets
python scripts/run_inference.py -m 'core.active_core_csv="IC0,kc,phi0,phi1,uc","ID0,d1,fd0,gd,kd,ud","IC0,kc,phi0,phi1,uc,ID0,d1,fd0,gd,kd,ud"'

# Per-site WPP mortality instead of dmeq's uniform death rate (default: uniform)
python scripts/run_inference.py data.mortality_csv=site_mortality_griffin_grid.csv

# Start every chain at the same Griffin values (default: griffin_jitter, which
# displaces each chain's start by mcmc.init_jitter so r_hat can flag a multimodal posterior)
python scripts/run_inference.py mcmc.init_strategy=griffin

# dmeq's own 10-node biting-heterogeneity quadrature (default: 40), which
# reproduces fits made before curves.het_nodes existed
python scripts/run_inference.py curves.het_nodes=10
```

## Fit backends

A posterior can come from three backends, selected by `fit.backend`
(`mcmc` by default, running whichever kernel `sampler` selects):

```sh
# NUTS (default), or SA
python scripts/run_inference.py sampler=sa

# Full-rank Gaussian VI, no MCMC at all
python scripts/run_inference.py fit.backend=fullrank

# A Pathfinder approximation, used as the posterior
python scripts/run_inference.py fit.backend=pathfinder

# Still a NUTS fit -- only the starting point changes
python scripts/run_inference.py mcmc.init_strategy=pathfinder
```

Diagnostics are backend-specific (`r_hat`/ESS for chains, `khat`/ELBO for
variational fits); `fit_seconds` and `fit_ok` are always present. For a
variational fit read **`khat`**: under 0.7 the approximation is usable, and
`fit.vi.psir=true` resamples against the PSIS weights. See `msinf/fit.py`.

## Held-out evaluation

Two splits, reported separately and never averaged (`msinf/splits.py`):

- `study` — whole studies held out. Clean under the marginalised study effects,
  but blunt: a held-out study's `log_eir` sits on its prior.
- `age_band` — the upper age bands within every study. Conditional by
  construction, so what is tested is age structure.

```bash
python scripts/run_holdout.py +experiment=holdout_study
python scripts/run_holdout.py +experiment=holdout_age

# Between-fold noise: the same mechanism the core-block sweep uses.
# The study split has many folds; the age split is deterministic, so sweep the
# sampler seed there instead.
python scripts/run_holdout.py -m +experiment=holdout_study holdout.seed=1,2,3,4,5
python scripts/run_holdout.py -m +experiment=holdout_age run.seed=1,2,3,4,5
python scripts/holdout_report.py multirun/<date>/<time>
```

Each run writes `metrics.json`, posterior-predictive and randomised-PIT
figures, and `fitted_train.csv` / `fitted_holdout.csv` (every observed row
beside its predictive quantiles, fitted rate, PIT and elpd) into its output
directory. **Gate on the between-fold spread before trusting `elpd_holdout` to
rank anything:** if a fold costs more than a candidate curve family does, the
metric cannot rank candidates.

`elpd_holdout` scores prevalence per row and incidence per (site × age-group)
cell; see `msinf/likelihood.py`. `elpd_loo_train` is PSIS leave-one-out on the
training units, the training score that does not reward extra parameters.

When chains settle in different modes, `eval.combine_chains=stack` weights them
by stacking their leave-one-out predictives instead of pooling every draw
equally. The `*_mcse` metrics are a leave-one-chain-out jackknife of how much
each total depends on which chains ran.

## Fitting a different curve family

The observational model is fixed. What varies is the map from parameters to age
curves, which is a pair of callables (`msinf/curves.py`) because NumPyro sample
sites cannot be created inside the `vmap` over sites:

```python
parameters()                                -> params
curves(params, log_eir, ft, ages, prop, mu) -> (prev_m, inc)
```

`msinf.evaluate.evaluate(cfg, provider=..., split=...)` fits and scores one,
returning metrics and figures as bytes. It uses no Hydra, assumes no working
directory and writes nothing, so it is safe to call inside a child process;
`scripts/run_holdout.py` is the same function's other caller.
`msinf.evaluate.score(cfg, fit_result, model_kwargs, ...)` re-scores a fit that
has already run.

## Diagnostics bundle

Generates every diagnostic figure plus a markdown report for one run directory:

```bash
python scripts/generate_diagnostics_bundle.py --run-dir outputs/<date>/<time>
```

Outputs land in `<run-dir>/diagnostics_bundle/` (override with `--outdir`), with
`diagnostics_report.md` as the entry point. The observed dataset and EIR prior
table default to the ones the run was fitted to; override with `--data-csv` /
`--eir-priors-csv`.

## Likelihood diagnostic

Compares the data log-likelihood at the Griffin/prior init against posterior
draws, to check whether the likelihood is rewarding predictive bias:

```bash
python scripts/likelihood_diag.py --run-dir outputs/<date>/<time>
```

Works with any run directory; pass `--precision f64` to match a run fitted at
double precision.

## Age trajectories

```python
from msinf.plotting import plot_all_study_trajectories

pngs = plot_all_study_trajectories(
    "outputs/<date>/<time>/numpyro_jamie_samples.npz",
    "artifacts/inputs/study_data_2014.csv",
    "artifacts/figures/trajectories",
    effects="conditional",
    max_age=20,
)
```

Writes one PNG per outcome, `pngs["incidence"]` and `pngs["prevalence"]`, with
a panel for every site that has observations of it. Blue diamonds are the
observations, the green curve and shading the posterior median and pointwise 95%
credible interval, and orange diamonds the fitted population-weighted age-group
averages the likelihood compares with the data. `effects` sets which study
effects are drawn into the curves (`none`, `population` or `conditional`; see
`msinf/plotting/trajectories.py`); case-detection scaling is always included and
observation overdispersion never is. Pass `het_nodes` if the fit used a
non-default `curves.het_nodes`. The curves use dmeq's default demography, so
they match a fit with `mortality_csv: null`.

`study_trajectories` and `plot_study_trajectories` draw one study in detail,
with each observation's sampling CI and a predictive band that includes the
overdispersion.

## Building

The package builds with [Hatch](https://hatch.pypa.io/), and its version comes
from git tags:

```bash
hatch version   # the version the next build gets
hatch build     # sdist and wheel in dist/
```

An untagged commit builds as a development version (`0.1.devN+g<hash>`); tag a
release (`git tag v0.2.0`) to build it under that version.
