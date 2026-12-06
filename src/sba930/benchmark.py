"""Controlled multi-window benchmark comparing Naive Baseline, Model A, Model B, Risk, and Prompt Optimization."""
import json
import time
from datetime import date, datetime, timezone
from pathlib import Path
from dotenv import load_dotenv

from .data import load_series, split_series, sha256_file
from .evaluation import naive_forecast, absolute_error, mean_absolute_error, root_mean_squared_error
from .experiment import build_messages, extract_numeric_forecast, assess_risks
from .llm import model_ids, call_model

load_dotenv()


def _run_window(
    csv_path: Path,
    value_col: str,
    cutoff_str: str,
    target_str: str,
    units: str,
    source: str,
    prompt_path: Path,
    model_a: str,
    model_b: str,
    max_tokens: int = 3500,
) -> dict:
    rows = load_series(csv_path, "observation_date", value_col)
    history, actual = split_series(rows, date.fromisoformat(cutoff_str), date.fromisoformat(target_str))
    # Keep last 24 monthly observations up to cutoff so context is concise and focused
    window_history = history[-24:]
    base_val = naive_forecast(window_history)
    base_ae = absolute_error(actual.value, base_val)

    prompt_text = prompt_path.read_text(encoding="utf-8")
    messages = build_messages(prompt_text, window_history, target_str, units)

    model_outputs = {}
    for m in (model_a, model_b):
        time.sleep(1.5)
        try:
            res = call_model(m, messages, max_tokens=max_tokens)
            parsed = extract_numeric_forecast(res["response"])
            ae = absolute_error(actual.value, parsed) if parsed is not None else None
            model_outputs[m] = {
                "status": "ok",
                "finish_reason": res.get("finish_reason"),
                "latency_seconds": res.get("latency_seconds"),
                "usage": res.get("usage"),
                "parsed_forecast": parsed,
                "absolute_error": round(ae, 4) if ae is not None else None,
                "response": res["response"],
            }
        except Exception as exc:
            model_outputs[m] = {
                "status": "error",
                "error": str(exc),
                "parsed_forecast": None,
                "absolute_error": None,
                "response": "",
            }

    return {
        "dataset": csv_path.name,
        "dataset_sha256": sha256_file(csv_path),
        "source": source,
        "value_col": value_col,
        "units": units,
        "cutoff": cutoff_str,
        "target": target_str,
        "history_observations_passed": len(window_history),
        "actual_value": actual.value,
        "naive_baseline": base_val,
        "naive_absolute_error": round(base_ae, 4),
        "prompt_file": prompt_path.name,
        "models": model_outputs,
    }
def _aggregate_metrics(records: list[dict], model_a: str, model_b: str) -> dict:
    actuals, base_f, a_f, b_f = [], [], [], []
    a_valid, b_valid = 0, 0
    for r in records:
        act = r["actual_value"]
        actuals.append(act)
        base_f.append(r["naive_baseline"])
        pa = r["models"][model_a]["parsed_forecast"]
        pb = r["models"][model_b]["parsed_forecast"]
        if pa is not None:
            a_valid += 1
            a_f.append(pa)
        else:
            a_f.append(r["naive_baseline"])
        if pb is not None:
            b_valid += 1
            b_f.append(pb)
        else:
            b_f.append(r["naive_baseline"])

    return {
        "windows_count": len(records),
        "units": records[0]["units"],
        "naive_baseline": {
            "mae": round(mean_absolute_error(actuals, base_f), 4),
            "rmse": round(root_mean_squared_error(actuals, base_f), 4),
        },
        model_a: {
            "valid_numeric_extractions": f"{a_valid}/{len(records)}",
            "mae": round(mean_absolute_error(actuals, a_f), 4),
            "rmse": round(root_mean_squared_error(actuals, a_f), 4),
        },
        model_b: {
            "valid_numeric_extractions": f"{b_valid}/{len(records)}",
            "mae": round(mean_absolute_error(actuals, b_f), 4),
            "rmse": round(root_mean_squared_error(actuals, b_f), 4),
        },
    }


def run_full_benchmark() -> dict:
    model_a, model_b = model_ids()
    windows = [
        ("2026-07-01", "2026-08-01"),
        ("2026-08-01", "2026-09-01"),
        ("2026-09-01", "2026-10-01"),
    ]

    print("1/4 Running Commodity (WTI Crude Oil, USD/barrel) across 3 windows...")
    wti_base_runs = [
        _run_window(
            Path("data/MCOILWTICO.csv"), "MCOILWTICO", c, t, "USD/barrel",
            "https://stlouisfed.org", Path("prompts/commodity.txt"), model_a, model_b
        )
        for c, t in windows
    ]

    print("2/4 Running Optimization (Structured JSON Prompt on WTI Crude Oil) across same 3 windows...")
    wti_opt_runs = [
        _run_window(
            Path("data/MCOILWTICO.csv"), "MCOILWTICO", c, t, "USD/barrel",
            "https://stlouisfed.org", Path("prompts/optimized.txt"), model_a, model_b
        )
        for c, t in windows
    ]

    print("3/4 Running Economic Indicator (U.S. CPI Index Level, 1982-84=100) across 3 windows...")
    cpi_runs = [
        _run_window(
            Path("data/CPIAUCSL.csv"), "CPIAUCSL", c, t, "Index 1982-1984=100",
            "https://stlouisfed.org", Path("prompts/economic_indicator.txt"), model_a, model_b
        )
        for c, t in windows
    ]

    print("4/4 Running Monetary Policy (FEDFUNDS, Percent) & Risk Register scenarios...")
    policy_run = _run_window(
        Path("data/FEDFUNDS.csv"), "FEDFUNDS", "2026-09-01", "2026-10-01", "Percent",
        "https://stlouisfed.org", Path("prompts/monetary_policy.txt"), model_a, model_b
    )
    risk_run = _run_window(
        Path("data/MCOILWTICO.csv"), "MCOILWTICO", "2026-09-01", "2026-10-01", "USD/barrel",
        "https://stlouisfed.org", Path("prompts/risk.txt"), model_a, model_b
    )
    risk_coverage = assess_risks(
        risk_run["models"][model_a]["response"],
        risk_run["models"][model_b]["response"],
    )

    summary = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "models": {"MODEL_A": model_a, "MODEL_B": model_b},
        "metrics_wti_baseline_prompt": _aggregate_metrics(wti_base_runs, model_a, model_b),
        "metrics_wti_optimized_prompt": _aggregate_metrics(wti_opt_runs, model_a, model_b),
        "metrics_cpi_index": _aggregate_metrics(cpi_runs, model_a, model_b),
        "wti_baseline_runs": wti_base_runs,
        "wti_optimized_runs": wti_opt_runs,
        "cpi_runs": cpi_runs,
        "monetary_policy_run": policy_run,
        "risk_analysis_run": risk_run,
        "risk_coverage_audit": risk_coverage,
    }

    Path("results").mkdir(parents=True, exist_ok=True)
    Path("results/sba930_benchmark_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    print("\n=== WTI CRUDE OIL (USD/barrel) — BASELINE PROMPT METRICS ===")
    print(json.dumps(summary["metrics_wti_baseline_prompt"], indent=2))
    print("\n=== WTI CRUDE OIL (USD/barrel) — OPTIMIZED JSON PROMPT METRICS ===")
    print(json.dumps(summary["metrics_wti_optimized_prompt"], indent=2))
    print("\n=== U.S. CPI INDEX (1982-84=100) — MULTI-WINDOW METRICS ===")
    print(json.dumps(summary["metrics_cpi_index"], indent=2))
    print("\n=== MONETARY POLICY (FEDFUNDS %) SINGLE WINDOW ===")
    print(json.dumps({
        "cutoff": policy_run["cutoff"], "target": policy_run["target"],
        "actual": policy_run["actual_value"], "naive": policy_run["naive_baseline"],
        model_a: policy_run["models"][model_a]["parsed_forecast"],
        model_b: policy_run["models"][model_b]["parsed_forecast"],
    }, indent=2))
    print("\n=== RISK REGISTER COVERAGE AUDIT ===")
    print(json.dumps(risk_coverage, indent=2))
    return summary


if __name__ == "__main__":
    run_full_benchmark()
