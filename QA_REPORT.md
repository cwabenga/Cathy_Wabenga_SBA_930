# Starter verification

- Python 3.13.5: 12 automated tests passed (offline, including mocked API requests).
- Offline baseline returned 102 for a fictional target actual of 107; absolute error 5.
- Preview mode returned a cutoff-safe prompt without calling Groq.
- Live API calls and a fresh `uv sync --dev` installation were not performed in this environment. The dependency declaration requires network access on first installation.
- Model IDs checked against Groq official documentation on December 3, 2026.
- Intentionally incomplete learner work: actual datasets, task prompts, aggregate metrics, risk analysis, optimization, ethics and final report.
