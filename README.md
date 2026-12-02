# glp1-thematic-risk-model

An equity risk model that shows how an **orthogonalized GLP-1 thematic factor** reveals portfolio variance and drawdown risk that a standard **Fama-French 5 + Momentum + Sector** model misses.

---

## Thesis

Since 2023 the GLP-1 obesity-drug cycle (Mounjaro/Zepbound, Ozempic/Wegovy) has moved stocks far outside pharma. Dialysis providers, snack and beverage makers, CGM and sleep-apnea MedTech, restaurants and even airlines have been re-priced on one common driver: *how much less will people eat and how much healthier will they get?*

A standard risk model has no factor for that driver. Each stock's GLP-1 sensitivity falls into its **specific (idiosyncratic) risk**, which the model assumes is **uncorrelated across stocks**. For a portfolio that is long GLP-1 winners and short GLP-1 losers, the model therefore treats the theme as diversifiable noise and under-states risk, even though every position is driven by the same thing.

The repository demonstrates this in three steps:

1. Build a pure GLP-1 factor that is uncorrelated with the baseline factors.
2. Estimate a **Baseline** and an **Augmented** (Baseline + GLP-1) risk model on identical windows.
3. Construct a **"Trojan Horse"** portfolio that looks neutral to the baseline model (dollar-, market- and healthcare/staples-sector-neutral) while carrying as much GLP-1 exposure as possible. Then compare each model's ex-ante risk with realized out-of-sample risk.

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

## Sample results

These come from one run of `python -m src.pipeline` with data through **2026-09-30** (the latest Ken French release at run time). The numbers will change when the data is refreshed.

**Orthogonalization.** The largest absolute correlation with any baseline factor fell from 0.30 for the raw basket (vs. XLP) to 0.04 for `GLP1_Ortho`.

**Ex-ante risk of the latest Trojan Horse portfolio (annualized):**

| Model | Total vol | Systematic vol | Specific vol | GLP-1 %CR |
|---|---|---|---|---|
| Baseline | 16.8% | 6.8% | 15.4% | n/a |
| Augmented | 20.2% | 14.0% | 14.5% | 39.0% |

**Walk-forward, out-of-sample (33 monthly holding periods, Jan 2024 to Sep 2026):**

| Model | Bias statistic | Avg forecast vol | Realized vol | 99% VaR breaches | Realized max drawdown |
|---|---|---|---|---|---|
| Baseline | 1.25 | 19.3% | 22.9% | 2.5% | -24.1% |
| Augmented | 1.06 | 22.0% | 22.9% | 1.9% | -24.1% |

The baseline model under-forecast this portfolio's risk by about 25% and had VaR breaches at about 2.5× the nominal rate. The augmented model was close to calibrated.

---

## Architecture

```
glp1-thematic-risk-model/
├── src/
│   ├── config.py            # universe, factor names, windows, optimizer limits
│   ├── data_loader.py       # yfinance + Ken French → aligned MarketData (parquet cache)
│   ├── robust.py            # Huber regression (standardized fit, rescaled coefficients)
│   ├── factor_builder.py    # raw GLP-1 basket → rolling OOS orthogonalization
│   ├── risk_model.py        # rolling Σ = XFXᵀ + Δ (Baseline / Augmented), timed
│   ├── risk_attribution.py  # σ_p, MCTR, %CR, Trojan Horse optimizer, validation stats
│   └── pipeline.py          # end-to-end case study + CLI (python -m src.pipeline)
├── notebooks/01_case_study_analysis.ipynb
├── app.py                   # Streamlit dashboard
├── tests/
│   ├── test_risk_math.py    # synthetic-matrix tests of the risk math
│   ├── test_data_loader.py  # parsers, caching, retries (network mocked)
│   └── test_pipeline.py     # end-to-end + walk-forward on a synthetic panel
└── data/                    # parquet cache (git-ignored)
```

```
 yfinance ──┐                                   ┌─► risk_model: Baseline  ─┐
            ├─► data_loader ─► factor_builder ──┤                          ├─► risk_attribution ─► pipeline ─► app / notebook
 Ken French ┘   (parquet)      (GLP1_Ortho)     └─► risk_model: Augmented ─┘   (MCTR, %CR, Trojan Horse, backtest)
```

---

## Quickstart

Requires Python 3.10 or newer.

```bash
cd glp1-thematic-risk-model
python -m venv .venv && source .venv/bin/activate      # or: uv venv && source .venv/bin/activate
pip install -r requirements.txt                         # or: uv pip install -r requirements.txt

pytest                         # offline math tests (synthetic data, no network)
python -m src.pipeline         # full case study; first run downloads and caches data (~10 s)
python -m src.pipeline --refresh --n-jobs 4   # re-download data, parallel estimation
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

## Limitations and caveats

* **Hindsight in theme selection.** The basket members and universe were chosen knowing how the GLP-1 story played out. A production theme should be defined ex ante, for example from NLP exposure scores, revenue mix or analyst tagging.
* **Basket constituents are also in the universe.** The nine basket names load on a factor built partly from their own returns, so their `GLP1_Ortho` exposures are mechanically inflated and the optimizer favors them. This is standard for thematic and industry factors, but leave-one-out factors for constituents would be cleaner.
* **Neutrality is ex ante.** The Trojan Horse is neutral to Mkt-RF, XLV and XLP under the betas estimated at formation, and its realized exposures drift during each holding period.
* **Small, hand-picked universe** (about 50 names, survivors only). Specific-risk estimates and the optimizer both benefit from a broader cross-section.
* **Ken French data lags about 1-2 months**, so the joint sample ends at the last factor release.
* **ADRs** (NVO, FMS) trade in US hours, but their home-market news can arrive overnight.
* **Optimizer-in-the-loop bias.** Optimized portfolios load on estimation error. Both models are scored on the same portfolios, so the comparison is fair, but absolute bias statistics for optimized portfolios are typically above 1.

## Testing

`tests/test_risk_math.py` uses synthetic matrices to verify that:

1. Total variance equals systematic plus specific variance, $w^\top(XFX^\top+\Delta)w = b^\top F b + w^\top \Delta w$.
2. Factor and specific %CR sum to 100% within 1e-6. Asset-level %CR does too, and MCTR matches a finite-difference gradient.
3. `GLP1_Ortho` has near-zero correlation with the baseline factors, and the orthogonalization has no look-ahead.

It also covers exposure recovery, positive definiteness of $F$, the Trojan Horse constraints, and an end-to-end synthetic check that the Baseline model under-forecasts hidden thematic risk while the Augmented model recovers it.
