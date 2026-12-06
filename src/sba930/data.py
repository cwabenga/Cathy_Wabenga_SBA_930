"""Load a single numerical time series and construct a chronological holdout."""
import csv
import hashlib
import math
from dataclasses import dataclass
from datetime import date
from pathlib import Path


@dataclass(frozen=True)
class Observation:
    date: date
    value: float


def load_series(path: Path, date_col: str, value_col: str) -> list[Observation]:
    """Read a CSV with ISO dates; skip explicitly missing values, reject malformed data."""
    rows = []
    seen = set()
    with path.open(encoding="utf-8-sig", newline="") as file:
        reader = csv.DictReader(file)
        if not reader.fieldnames or not {date_col, value_col}.issubset(reader.fieldnames):
            raise ValueError(f"CSV must have columns {date_col!r} and {value_col!r}")
        for line, row in enumerate(reader, start=2):
            raw = (row.get(value_col) or "").strip()
            if raw.lower() in {"", ".", "na", "nan", "null", "n/a"}:
                continue
            try:
                day = date.fromisoformat((row.get(date_col) or "").strip())
                value = float(raw)
            except ValueError as exc:
                raise ValueError(f"Invalid observation on CSV line {line}") from exc
            if not math.isfinite(value) or day in seen:
                raise ValueError(f"Nonfinite value or duplicate date on CSV line {line}")
            rows.append(Observation(day, value))
            seen.add(day)
    if not rows:
        raise ValueError("No valid observations found")
    return sorted(rows, key=lambda item: item.date)


def split_series(rows: list[Observation], cutoff: date, target: date):
    """Cutoff is inclusive; target must be strictly later and present in the CSV."""
    if target <= cutoff:
        raise ValueError("Target date must be after cutoff")
    history = [row for row in rows if row.date <= cutoff]
    if len(history) < 2:
        raise ValueError("At least two historical observations required")
    actual = next((row for row in rows if row.date == target), None)
    if actual is None:
        raise ValueError("Target observation missing: use a historical date in the dataset")
    return history, actual


def history_csv(history: list[Observation]) -> str:
    return "date,value\n" + "\n".join(f"{row.date.isoformat()},{row.value}" for row in history)


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()
