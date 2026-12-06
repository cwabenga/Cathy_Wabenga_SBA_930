"""Command-line interface for a one-day assessment starter."""
import argparse
import json
import sys
from datetime import date, datetime, timezone
from pathlib import Path
from uuid import uuid4
from dotenv import load_dotenv
from .data import load_series, split_series, sha256_file
from .evaluation import naive_forecast, absolute_error
from .experiment import build_messages
from .llm import model_ids, call_model


def data_args(parser):
    parser.add_argument("--csv", type=Path, required=True)
    parser.add_argument("--date-col", default="observation_date")
    parser.add_argument("--value-col", required=True)
    parser.add_argument("--cutoff", type=date.fromisoformat, required=True)
    parser.add_argument("--target", type=date.fromisoformat, required=True)


def main(argv=None):
    load_dotenv()
    parser = argparse.ArgumentParser(description="SBA 930 learner starter")
    sub = parser.add_subparsers(dest="command", required=True)
    p = sub.add_parser("baseline", help="Offline last-value baseline; reveal actual value for scoring")
    data_args(p)
    p.add_argument("--forecast", type=float, help="Optional numeric forecast extracted from a model answer")
    p = sub.add_parser("run", help="Send the same learner-authored prompt to two models")
    data_args(p)
    p.add_argument("--prompt", type=Path, required=True)
    p.add_argument("--units", required=True)
    p.add_argument("--source", required=True, help="Dataset source URL or synthetic practice label")
    p.add_argument("--live", action="store_true", help="Explicitly authorize two billable API calls")
    p.add_argument("--max-tokens", type=int, default=1500)
    p.add_argument("--results", type=Path, default=Path("results"))
    args = parser.parse_args(argv)
    try:
        rows = load_series(args.csv, args.date_col, args.value_col)
        history, actual = split_series(rows, args.cutoff, args.target)
        if args.command == "baseline":
            baseline = naive_forecast(history)
            result = {"cutoff": str(args.cutoff), "target": str(args.target),
                      "history_count": len(history), "baseline": baseline,
                      "actual": actual.value, "baseline_absolute_error": absolute_error(actual.value, baseline)}
            if args.forecast is not None:
                result["model_absolute_error"] = absolute_error(actual.value, args.forecast)
            print(json.dumps(result, indent=2))
            return 0
        if not 1 <= args.max_tokens <= 8000:
            raise ValueError("Use --max-tokens between 1 and 8000")
        a, b = model_ids()
        messages = build_messages(args.prompt.read_text(encoding="utf-8"), history, str(args.target), args.units)
        record = {"timestamp_utc": datetime.now(timezone.utc).isoformat(),
                  "dataset": args.csv.name, "dataset_sha256": sha256_file(args.csv),
                  "source": args.source, "cutoff": str(args.cutoff), "target": str(args.target),
                  "units": args.units, "value_column": args.value_col, "history_count": len(history),
                  "messages": messages, "models": [a, b], "temperature": 0.2,
                  "max_completion_tokens": args.max_tokens, "mode": "live" if args.live else "preview", "runs": []}
        if not args.live:
            print("PREVIEW ONLY: no API calls. Review this prompt before using --live.")
            print(json.dumps(record, indent=2))
            return 0
        args.results.mkdir(parents=True, exist_ok=True)
        path = args.results / f"run_{uuid4().hex}.json"
        # Preserve partial evidence even if the second provider request fails.
        for model in (a, b):
            try:
                record["runs"].append(call_model(model, messages, args.max_tokens))
            except (ValueError, RuntimeError) as exc:
                record["runs"].append({"requested_model": model, "error": str(exc)})
                break
            finally:
                path.write_text(json.dumps(record, indent=2), encoding="utf-8")
        print(f"Experiment saved: {path}")
        for run in record["runs"]:
            print(f"\n--- {run['requested_model']} ---\n{run.get('response', run.get('error', ''))}")
        return 1 if any("error" in run for run in record["runs"]) else 0
    except (ValueError, OSError, RuntimeError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
