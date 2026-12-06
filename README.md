# SBA 930: Evaluating LLMs for Financial Forecasting and Risk Analysis

An official Per Scholas Skills-Based Assessment evaluating `openai/gpt-oss-20b` (`MODEL_A`) and `openai/gpt-oss-120b` (`MODEL_B`) on genuine Federal Reserve Economic Data (FRED) time series across commodity forecasting, economic indicator forecasting, monetary policy transmission, institutional risk identification/mitigation, prompt optimization, and responsible AI governance.

## Repository Structure
* `data/` — Authentic FRED CSV datasets (`MCOILWTICO.csv`, `CPIAUCSL.csv`, `FEDFUNDS.csv`) plus cutoff-safe 36-month evaluation slices and `data/README.md` provenance documentation.
* `prompts/` — Task-specific financial prompts (`commodity.txt`, `economic_indicator.txt`, `monetary_policy.txt`, `risk.txt`, `optimized.txt`).
* `src/sba930/` — Modular package containing `data.py`, `llm.py`, `evaluation.py` (persistence baseline, `MAE`, `RMSE`), `experiment.py` (prompt optimization, numeric parsing, risk coverage auditing), `benchmark.py` (multi-window backtester), and `cli.py`.
* `results/` — Timestamped JSON experiment logs (`run_*.json`, `sba930_benchmark_summary.json`, and initial 1,500-token truncation comparison `sba930_benchmark_summary_1500tok.json`).
* `tests/test_starter.py` — Offline automated unit test suite (`14 passed`).

## Key Quantitative Findings (3 Out-of-Sample Windows, Aug–Oct 2026)
1. **WTI Crude Oil (`MCOILWTICO`, `USD/barrel`):** Persistence baseline achieved `MAE = 7.2033` (`RMSE = 8.4522`). `openai/gpt-oss-120b` beat the baseline (`MAE = 5.9267`, `RMSE = 7.4182`), whereas `openai/gpt-oss-20b` trailed (`MAE = 8.7400`, `RMSE = 11.0580`).
2. **U.S. CPI Index (`CPIAUCSL`, `Index 1982-1984=100`):** Persistence baseline achieved `MAE = 1.5543` (`RMSE = 1.6146`), while `openai/gpt-oss-120b` achieved `MAE = 0.9023` (`RMSE = 0.9625`).
3. **Monetary Policy (`FEDFUNDS`, `Percent`, Target `2026-10-01`, Actual `3.88%`):** `openai/gpt-oss-120b` forecast `3.80%` (`AE = 0.08 pp`), outperforming persistence (`3.75%`, `AE = 0.13 pp`) and `openai/gpt-oss-20b` (`3.71%`, `AE = 0.17 pp`).
4. **Prompt & Token-Budget Optimization:** Raising `max_completion_tokens` from `1500` to `3500` resolved reasoning-trace truncation (`1/3` -> `3/3` extractions for `120B`), while JSON schema enforcement improved parseability and uncertainty disclosure at a modest point-accuracy trade-off (`5.93` -> `8.30` MAE).

## Setup & Execution

1. **Clone the repository and install dependencies:**
   ```bash
   git clone https://github.com
   cd Cathy_Wabenga_SBA_930
   uv sync --dev
   ```

2. **Configure `.env` locally (never commit `.env`):**
   ```bash
   cp .env.example .env
   # Add GROQ_API_KEY, MODEL_A=openai/gpt-oss-20b, MODEL_B=openai/gpt-oss-120b
   ```

3. **Run unit tests and CLI benchmark:**
   ```bash
   uv run pytest
   uv run sba930 baseline --csv data/MCOILWTICO.csv --value-col MCOILWTICO --cutoff 2026-09-01 --target 2026-10-01
   uv run python -m sba930.benchmark
   ```
