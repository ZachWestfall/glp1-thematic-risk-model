"""GLP-1 thematic risk model.

Modules
-------
config            Universe, factor names and estimation constants.
data_loader       yfinance + Ken French ingestion with parquet caching.
robust            Huber robust regression helper.
factor_builder    Raw GLP-1 basket and rolling out-of-sample orthogonalization.
risk_model        Rolling Sigma = X F X' + Delta estimation (Baseline / Augmented).
risk_attribution  Risk decomposition (MCTR, %CR) and the Trojan Horse optimizer.
pipeline          End-to-end case study used by the CLI, notebook and app.
"""

__version__ = "0.1.0"
