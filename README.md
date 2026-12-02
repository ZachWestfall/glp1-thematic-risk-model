# glp1-thematic-risk-model

An equity risk-model case study. Does an **orthogonalized GLP-1 thematic factor** reveal portfolio risk that a standard **Fama-French 5 + Momentum + Sector** model misses? The naive demo says yes. A placebo-controlled validation says the effect is mostly produced by the method, and shows exactly why.

---

## Thesis

Since 2023 the GLP-1 obesity-drug cycle (Mounjaro/Zepbound, Ozempic/Wegovy) has moved stocks far outside pharma. Dialysis providers, snack and beverage makers, CGM and sleep-apnea MedTech, restaurants and even airlines have been re-priced on one common driver: *how much less will people eat and how much healthier will they get?*

A standard risk model has no factor for that driver. Each stock's GLP-1 sensitivity falls into its **specific (idiosyncratic) risk**, which the model assumes is **uncorrelated across stocks**. For a portfolio that is long GLP-1 winners and short GLP-1 losers, the model therefore treats the theme as diversifiable noise and under-states risk, even though every position is driven by the same thing.

The repository tests this in three steps, then checks the result against placebo themes run through the same pipeline:

1. Build a pure GLP-1 factor that is uncorrelated with the baseline factors.
2. Estimate a **Baseline** and an **Augmented** (Baseline + GLP-1) risk model on identical windows.
3. Construct a **"Trojan Horse"** portfolio that looks neutral to the baseline model (dollar-, market- and healthcare/staples-sector-neutral) while carrying as much GLP-1 exposure as possible. Then compare each model's ex-ante risk with realized out-of-sample risk.

> **Result:** the thesis does not survive placebo-controlled validation. The Baseline model's blind spot is industry structure, not GLP-1. See [Results](#results) and [Circularity](#circularity-how-the-naive-demo-fools-itself).

---

## Econometric overview

### 1. Raw thematic basket

Equal-weighted long/short, rebalanced daily (self-financing, so no risk-free adjustment):

$$
r^{\text{raw}}_t = \frac{1}{|L|}\sum_{i \in L} r_{i,t} \;-\; \frac{1}{|S|}\sum_{j \in S} r_{j,t},
\qquad L = \{\text{LLY, NVO, VKTX, AMGN}\},\; S = \{\text{DVA, FMS, MDLZ, PEP, KHC}\}
$$

### 2. Rolling out-of-sample orthogonalization

Let $f_t \in \mathbb{R}^{10}$ be the baseline factors (Mkt-RF, SMB, HML, RMW, CMA, Mom, XLV, XLP, XLY, XLI). At each date $t$, fit a **Huber** regression on the *previous* 252 days only:

$$
(\hat\alpha_t, \hat\beta_t) = \arg\min_{\alpha,\beta,\sigma} \sum_{s=t-252}^{t-1} \left[\sigma + \sigma\,H_\epsilon\!\left(\frac{r^{\text{raw}}_s - \alpha - \beta^\top f_s}{\sigma}\right)\right] + \lambda\lVert\beta\rVert^2,
\qquad
H_\epsilon(z) = \begin{cases} z^2 & |z| \le \epsilon \\ 2\epsilon|z| - \epsilon^2 & |z| > \epsilon \end{cases}
$$

$$
\texttt{GLP1\_Ortho}_t = r^{\text{raw}}_t - \hat\beta_t^\top f_t
$$

Because $\hat\beta_t$ uses only data up to $t-1$, the factor has **no look-ahead bias** (a unit test checks this by perturbing future data). Huber ($\epsilon = 1.35$) limits the influence of jump days such as trial read-outs and earnings gaps while keeping about 95% efficiency under Gaussian errors. The intercept stays in the factor because it is the theme's "pure" premium, the part the baseline factors cannot explain.

### 3. Rolling factor risk model

Every 21 trading days, using the trailing 252-day window, each asset's excess return is regressed (Huber) on the observed factor returns:

$$
r_{i,t} - r_{f,t} = a_i + x_i^\top f_t + u_{i,t}
\qquad\Longrightarrow\qquad
\Sigma = X F X^\top + \Delta
$$

| Component | Estimator |
|---|---|
| $X$ (N × K) | Huber time-series loadings: the cross-section of exposures at date $t$ |
| $F$ (K × K) | Ledoit-Wolf shrinkage on the factor **correlation** matrix, with the sample variances then restored: $\hat R = \delta I + (1-\delta) R_{\text{sample}}$, $\hat F = D^{1/2}\hat R D^{1/2}$ |
| $\Delta$ (N × N, diagonal) | Residual variance $\hat\sigma^2_{u,i} = \sum_t \hat u_{i,t}^2 / (T - K - 1)$ |

The **Augmented** model adds `GLP1_Ortho` as an 11th factor. Because that factor is orthogonal to the baseline factors, adding it leaves the baseline loadings nearly unchanged. What changes is that GLP-1 co-movement moves out of $\Delta$ and into $XFX^\top$.

### 4. Risk attribution (Euler decomposition)

With portfolio factor exposures $b = X^\top w$:

$$
\sigma_p^2 = w^\top(XFX^\top + \Delta)w = \underbrace{b^\top F b}_{\text{systematic}} + \underbrace{w^\top \Delta w}_{\text{specific}}
$$

$$
\text{MCTR}_i = \frac{\partial \sigma_p}{\partial w_i} = \frac{(\Sigma w)_i}{\sigma_p},
\qquad
\%\text{CR}_k = \frac{b_k\,(F b)_k}{\sigma_p^2},
\qquad
\%\text{CR}_{\text{spec}} = \frac{w^\top \Delta w}{\sigma_p^2},
\qquad
\sum_k \%\text{CR}_k + \%\text{CR}_{\text{spec}} = 100\%
$$

**Why the baseline model misses the risk.** Suppose stock $i$ has GLP-1 loading $g_i$ and the factor has variance $\sigma^2_G$. The true thematic variance of the portfolio is $(\sum_i w_i g_i)^2 \sigma^2_G$. The baseline model puts $g_i^2\sigma_G^2$ into each $\Delta_{ii}$ and reports $\sum_i w_i^2 g_i^2 \sigma_G^2$ instead. That quantity shrinks roughly like $1/N$ as the portfolio diversifies, while the true thematic variance does not.

### 5. The "Trojan Horse" portfolio

$$
\max_{w}\; b_{\text{GLP1}}
\quad \text{s.t.} \quad
\mathbf{1}^\top w = 0,\quad
b_{\text{Mkt-RF}} = b_{\text{XLV}} = b_{\text{XLP}} = 0,\quad
\lVert w\rVert_1 \le 2,\quad
|w_i| \le 0.10
$$

The problem is solved with `scipy.optimize.minimize` (SLSQP). Splitting $w = p - n$ with $p, n \ge 0$ turns the $L_1$ constraint into a linear one. An optional risk-aversion term $-\lambda w^\top \Sigma w$ is supported.

### 6. Forecast validation

In the walk-forward test, the portfolio is rebuilt at each rebalance date, held to the next one, and each model's ex-ante volatility is scored against realized P&L:

* **Bias statistic** $B = \operatorname{std}(r_{p,t}/\hat\sigma_{p,t})$: about 1 when calibrated; $B > 1$ means risk is under-forecast.
* **99% VaR breach rate**: about 1% when calibrated.
* **Realized maximum drawdown.**

---

## Results

**Short version: the naive demonstration does not survive validation.** The Baseline model's blind spot is industry structure, not GLP-1, and the headline forecast improvement is produced by the method itself.

### 1. The naive demonstration

`python -m src.pipeline` (data Jan 2022 to Sep 2026) reports a walk-forward bias statistic of **1.25 (Baseline) vs 1.06 (Augmented)** for the Trojan Horse portfolio. Taken at face value, that confirms the thesis.

### 2. Placebo-controlled validation

`python -m src.pipeline --validate` runs the identical pipeline on 50 sector-matched placebo baskets (random pharma long vs. healthcare-services + staples short, excluding the real names), 20 random baskets, and an airlines-vs-staples negative control. "Gap" = bias(Baseline) − bias(Augmented) for each theme's own Trojan Horse.

| Baseline | Construction | Real gap | Median placebo gap | Placebo rank (p) | DM, dual-neutral TH (p) | Dose-response ρ | Non-basket residual \|corr\| (Base → Aug) |
|---|---|---|---|---|---|---|---|
| Spec | original | +0.184 | +0.168 | 12 / 51 (0.24) | +0.91 (0.36) | −0.31 | 0.086 → 0.087 |
| Spec | patched | +0.051 | +0.057 | 41 / 51 (0.80) | +1.32 (0.19) | +0.45 | 0.086 → 0.087 |
| Institutional | original | +0.116 | +0.097 | 4 / 51 (0.08) | −1.00 (0.32) | −0.36 | 0.067 → 0.066 |
| **Institutional** | **patched** | **+0.028** | **+0.027** | **21 / 51 (0.41)** | **+0.76 (0.45)** | **+0.38** | **0.067 → 0.066** |

*Patched* = inverse-vol legs, leave-one-out exposures, in-window orthogonalization and a dual-neutral Trojan Horse. *Institutional* = spec baseline + seven industry-ETF factors.

### 3. Pre-registered verdict

These criteria were fixed before the patched results were seen. They are evaluated on the Institutional baseline with the patched construction (`validation.criteria_scorecard`):

| # | Criterion | Result |
|---|---|---|
| 1 | Real gap in the top 5% of ≥ 50 sector-matched placebos | **Fail:** rank 21 of 51, p = 0.41 |
| 2 | Diebold-Mariano (QLIKE) p < 0.05 for the dual-neutral TH **and** at least one Baseline-only portfolio | **Fail:** TH p = 0.45; min-variance p = 0.06; momentum p = 0.11 |
| 3 | Positive dose-response in random portfolios (leave-one-out exposures) | Pass: ρ = +0.38. Not placebo-controlled. |
| 4 | Residual correlation among non-basket names falls | Pass in letter only: 0.067 → 0.066 |
| | **Overall** | **Fail (2 of 4)** |

### 4. What we learned

* **The blind spot is industry structure.** Adding seven industry factors cuts residual correlation among the 41 non-basket names from 0.086 to 0.067. Adding GLP-1 changes it by about 0.001 under either baseline.
* **The gap was mechanical.** The fixes shrink the real gap from 0.18 to 0.05 (0.03 with the Institutional baseline). The median placebo gap shrinks in step (0.17 → 0.06 → 0.03).
* **Significance tests need placebos too.** Under the spec baseline both models under-forecast, so any extra factor lowers QLIKE: **28 of 50** matched placebos show a "significant" Diebold-Mariano improvement, while the real theme does not. Under the Institutional baseline, 0 of 50 do.
* **What survives.** Once exposures exclude self-inclusion, random portfolios with more GLP-1 exposure get slightly better Augmented forecasts (ρ ≈ +0.4). This is real, but sector-matched baskets can't be told apart from it.
* **Leads for follow-up.** Under the spec baseline, GLP1_Ortho correlates −0.51 with a managed-care residual component. That disappears once the IHF factor enters, so it was industry structure. Under the Institutional baseline, the theme correlates −0.44 with the leading residual component: packaged food (GIS, CAG, CPB) vs. big-box retail (WMT). That is a candidate second-order GLP-1 channel and needs its own placebo-controlled test.

---

## Circularity: how the naive demo fools itself

The Baseline model's forecast error for a portfolio w is the residual covariance it assumes away:

$$M(w) = \sum_{i \ne j} w_i w_j\,\mathrm{Cov}(\varepsilon_i, \varepsilon_j)$$

The naive pipeline inflates this gap through five loops. Each one has a test that removes it:

| Loop | What happens | Measured (original construction) | Test / fix |
|---|---|---|---|
| Self-inclusion | Basket names are in the universe, so each one's exposure includes $c_i\sigma^2_{\varepsilon_i}$, the stock correlated with itself | VKTX is 58% of factor variance; exposures shrink 2-10x on leave-one-out factors (NVO 0.52 → −0.04) | V1; leave-one-out exposures, inverse-vol legs |
| The TH is the factor | 65% of the Trojan Horse's exposure comes from the basket names, so the Augmented model forecasts it with the basket's own trailing variance | Excluding the basket names: gap 0.18 → 0.05, and both models then under-forecast (bias ≈ 1.2) | V2 (exclude basket names) |
| Adversarial construction | The portfolio was built to exploit the factor: it shows the risk exists, not that real portfolios carry it | Random portfolios: the dose-response is *negative* (ρ = −0.31) | V3 Baseline-only books, V4 random portfolios |
| Wrong betas | "Neutral" only under the Augmented model's betas (Baseline-model exposure: Mkt 0.06, XLV 0.08) | Neutral under both models: gap 0.18 → 0.015 | Dual-neutral TH; in-window orthogonalization (FWL) |
| Omitted industries | Any basket whose legs are each concentrated in one industry has a large M(w) | Placebo baskets match the real gap | V5 placebos; Institutional baseline |

---

## Architecture

```
glp1-thematic-risk-model/
├── src/
│   ├── config.py                  # universe, factor names, windows, ThemeConfig + patched_config()
│   ├── data_loader.py             # yfinance + Ken French → aligned MarketData (parquet cache)
│   ├── robust.py                  # Huber regression (standardized fit, rescaled coefficients)
│   ├── factor_builder.py          # basket (equal / inverse-vol), OOS orthogonalization, leave-one-out
│   ├── risk_model.py              # rolling Σ = XFXᵀ + Δ, in-window orthogonalization, LOO overrides
│   ├── risk_attribution.py        # σ_p, MCTR, %CR, bias statistic, VaR breaches, drawdown
│   ├── portfolio_construction.py  # Trojan Horse (incl. dual-neutral), min-variance, alpha books
│   ├── backtest.py                # walk-forward evaluation, QLIKE, Diebold–Mariano, block bootstrap
│   ├── experiment.py              # ThemeSpec → factor + Baseline/Augmented models (real or placebo)
│   ├── placebo.py                 # sector-matched / random / negative-control placebo themes
│   ├── validation.py              # circularity validation suite + pre-registered criteria
│   └── pipeline.py                # case study + CLI (python -m src.pipeline [--validate])
├── notebooks/01_case_study_analysis.ipynb
├── app.py                         # Streamlit dashboard (incl. Validation tab)
├── tests/                         # 64 offline tests on synthetic data (network mocked)
└── data/                          # parquet cache (git-ignored)
```

```
 yfinance ──┐                                   ┌─► risk_model: Baseline  ─┐
            ├─► data_loader ─► factor_builder ──┤                          ├─► portfolio_construction ─► backtest ─► pipeline
 Ken French ┘   (parquet)      (GLP1_Ortho)     └─► risk_model: Augmented ─┘                                            │
                                                                                     experiment ─► placebo ─► validation ┘
```

---

## Quickstart

Requires Python 3.10 or newer.

```bash
cd glp1-thematic-risk-model
python -m venv .venv && source .venv/bin/activate      # or: uv venv && source .venv/bin/activate
pip install -r requirements.txt                         # or: uv pip install -r requirements.txt

pip install -r requirements-dev.txt                     # optional: pinned pytest-cov, ruff, mypy (as in CI)
pytest                         # offline tests (synthetic data, no network)
ruff check src tests app.py && mypy src app.py          # the lint + type checks CI runs
python -m src.pipeline         # full case study; first run downloads and caches data (~10 s)
python -m src.pipeline --refresh --n-jobs 4   # re-download data, parallel estimation

# Circularity validation suite (50 matched + 20 random placebos; ~1-4 min with --n-jobs -1)
python -m src.pipeline --validate --n-jobs -1                                       # original construction
python -m src.pipeline --validate --n-jobs -1 --config patched --baseline institutional

streamlit run app.py           # interactive dashboard
pip install jupyterlab && jupyter lab notebooks/01_case_study_analysis.ipynb
```

```python
from src.pipeline import run_case_study
result = run_case_study()
result.model_comparison          # ex-ante risk under each model
result.augmented.latest()        # RiskModelSnapshot: exposures, factor_cov, specific_var
```

---

## Design choices

* **Sector factors are SPY-relative** (`XLV − SPY`, and so on). A raw sector ETF return is mostly market return, so putting it next to Mkt-RF makes the loadings collinear and unstable. Use `load_dataset(sector_relative=False)` for ETF-minus-RF instead.
* **Both models are estimated on identical dates.** The baseline model is restricted to dates where `GLP1_Ortho` exists, so each snapshot pair is directly comparable.
* **Correlation-target Ledoit-Wolf.** sklearn's scaled-identity target would pull low-variance factors (such as SMB) toward the average factor variance. Shrinking the correlation matrix and then restoring the sample variances avoids that.
* **Cache keys** hash the request parameters (tickers and start date). Data is frozen until you pass `refresh=True`.
* **Resilient Fama-French ingestion.** If `pandas-datareader` fails (it often lags new pandas releases), the loader downloads and parses the official CSV zip directly.
* **Institutional baseline.** Industry factors are each an industry ETF minus its parent sector ETF: PPH, XBI, IHI and IHF vs. XLV; PBJ vs. XLP; PEJ vs. XLY; JETS vs. XLI. The spec baseline (FF5 + Mom + 4 sectors) is kept for comparison.
* **Patched theme construction** (`patched_config()`):
  - inverse-volatility basket legs, with weights lagged one day;
  - leave-one-out exposures for the basket's own constituents;
  - orthogonalization inside each risk-model window, so by Frisch–Waugh–Lovell the baseline betas are unchanged (no look-ahead, since the window ends at t);
  - a Trojan Horse neutral under both models' betas.
* **Placebos share the machinery.** `experiment.build_theme_models` builds the real theme and every placebo, so any difference between them can only come from the basket's constituents.

## Limitations and caveats

* **Hindsight in theme selection.** The basket members and universe were chosen knowing how the GLP-1 story played out. A production theme should be defined ex ante, for example from NLP exposure scores, revenue mix or analyst tagging.
* **Basket constituents are also in the universe.** In the original construction the nine basket names load on a factor built partly from their own returns, which inflates their exposures. `patched_config()` uses leave-one-out exposures instead.
* **Small placebo pool.** Matched placebos draw from 6 pharma, 5 services and 9 staples names, so they overlap heavily and the p-values are approximate.
* **The dose-response test is not placebo-controlled.** It shows the Augmented model helps more as GLP-1 exposure rises, but not that this is specific to GLP-1.
* **Neutrality is ex ante.** The Trojan Horse is neutral to Mkt-RF, XLV and XLP under the betas estimated at formation (under both models when dual-neutral), and its realized exposures drift during each holding period.
* **Small, hand-picked universe** (about 50 names, survivors only). Specific-risk estimates and the optimizer both benefit from a broader cross-section.
* **Ken French data lags about 1-2 months**, so the joint sample ends at the last factor release.
* **ADRs** (NVO, FMS) trade in US hours, but their home-market news can arrive overnight.
* **Optimizer-in-the-loop bias.** Optimized portfolios load on estimation error. Both models are scored on the same portfolios, so the comparison is fair, but absolute bias statistics for optimized portfolios are typically above 1.

## Testing

`tests/test_risk_math.py` uses synthetic matrices to verify that:

1. Total variance equals systematic plus specific variance, $w^\top(XFX^\top+\Delta)w = b^\top F b + w^\top \Delta w$.
2. Factor and specific %CR sum to 100% within 1e-6. Asset-level %CR does too, and MCTR matches a finite-difference gradient.
3. `GLP1_Ortho` has near-zero correlation with the baseline factors, and the orthogonalization has no look-ahead.

It also covers exposure recovery, positive definiteness of $F$, the Trojan Horse constraints, and an end-to-end synthetic check that, when a true hidden theme exists by construction, the Baseline model under-forecasts it and the Augmented model recovers it. That check validates the mechanics; it is not empirical evidence about GLP-1.

`tests/test_validation.py` and `tests/test_factor_fixes.py` cover the validation suite and the fixes:
- a zero-loading constituent gets mechanical exposure on the full factor but not on its leave-one-out factor;
- Frisch-Waugh-Lovell holds under in-window orthogonalization;
- inverse-vol weights have no look-ahead;
- the dual-neutral constraints hold under both exposure sets;
- Diebold-Mariano and bootstrap inference behave correctly;
- matched placebos preserve sector composition.
