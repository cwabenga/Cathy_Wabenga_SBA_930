# Data folder

`practice_series.csv` is invented solely to test the starter. It is not a real financial dataset and is not sufficient evidence for SBA 930.

Download and retain at least two real financial datasets. Possible public sources:

- [FRED CPIAUCSL](https://fred.stlouisfed.org/series/CPIAUCSL): monthly CPI index (not itself the inflation rate).
- [FRED MCOILWTICO](https://fred.stlouisfed.org/series/MCOILWTICO): monthly WTI oil price, USD/barrel.
- [FRED SP500](https://fred.stlouisfed.org/series/SP500): equity index, daily observations.
- [FRED FEDFUNDS](https://fred.stlouisfed.org/series/FEDFUNDS): monthly effective federal funds rate, percent.
- [SEC EDGAR](https://www.sec.gov/edgar/search/): public financial statements; use appropriate dated figures for liquidity and credit risk.
- [ALFRED](https://alfred.stlouisfed.org/): historical vintages for point-in-time analysis.

For each dataset record URL, series/issuer, download date, date range, unit, frequency, revision/vintage and cleaning decisions. Preserve the original CSV. The runner accepts one time series at a time. Extend it or provide your own dated context for multi-series policy analysis and balance-sheet risk tasks; never include future information. An observation date is not always its publication date. Retrospective data and pretrained models may contain future knowledge; disclose this limitation.
