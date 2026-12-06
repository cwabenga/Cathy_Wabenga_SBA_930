"""Shared experiment harness. Learners supply prompts and analyze model outputs."""
import json
import re
from .data import history_csv, Observation


def build_messages(task: str, history: list[Observation], target: str, units: str) -> list[dict]:
    """Only pass cutoff-safe history, not the target observation or full file."""
    task = task.strip()
    if not task or "TODO" in task.upper():
        raise ValueError("Write your own task prompt before running the experiment")
    return [
        {
            "role": "system",
            "content": (
                "You are participating in an educational financial data experiment. "
                "Use only the supplied observations for numerical evidence. "
                "Distinguish evidence from assumptions. "
                "Do not claim access to unseen data or offer personalized financial advice."
            ),
        },
        {
            "role": "user",
            "content": (
                f"Task:\n{task}\n\nTarget date: {target}\nUnits: {units}\n"
                f"Historical data (CSV):\n{history_csv(history)}"
            ),
        },
    ]


def optimize_prompt(original: str) -> str:
    """Apply controlled prompt optimization: enforce structured JSON schema, step-by-step anchor checks, and explicit uncertainty bounds."""
    base = original.strip()
    if not base:
        raise ValueError("Original prompt cannot be empty")
    return (
        f"{base}\n\n"
        "OPTIMIZED ANALYTICAL PROTOCOL (Controlled Enhancement):\n"
        "1. Compute the last observed value, 3-month change, and 6-month min/max range strictly from the supplied CSV.\n"
        "2. Do not extrapolate unverified external news or post-cutoff events.\n"
        "3. Return ONLY valid JSON with exact keys:\n"
        '   {"forecast_value": <float>, "units": "<string>", "confidence_interval_low": <float>, '
        '"confidence_interval_high": <float>, "observed_evidence": "<string>", '
        '"assumptions_and_limitations": "<string>"}\n'
        "Ensure forecast_value is a single finite decimal number."
    )


def extract_numeric_forecast(response_text: str) -> float | None:
    """Deterministically parse a numeric forecast from JSON or labeled text output."""
    text = response_text.strip()
    try:
        cleaned = re.sub(r"^```(?:json)?\s*|\s*```$", "", text, flags=re.IGNORECASE | re.DOTALL).strip()
        obj = json.loads(cleaned)
        if isinstance(obj, dict) and "forecast_value" in obj:
            return float(obj["forecast_value"])
    except (ValueError, TypeError, json.JSONDecodeError):
        pass

    patterns = [
        r'"forecast_value"\s*:\s*([-+]?\d+(?:\.\d+)?)',
        r'(?:point\s+forecast|forecast(?:ed)?\s+(?:value|price|level|rate)|predicted\s+(?:value|price|level|rate))\s*[:=\-]\s*\$?([-+]?\d+(?:\.\d+)?)',
    ]
    for pat in patterns:
        m = re.search(pat, text, flags=re.IGNORECASE)
        if m:
            return float(m.group(1))
    return None


def assess_risks(response_a: str, response_b: str) -> dict:
    """Compare two model risk responses for coverage of Market, Credit, Liquidity risks and missing-data disclosures."""
    categories = {
        "market_volatility": ("volatility", "price swing", "drawdown", "fluctuation"),
        "credit_risk": ("credit", "default", "borrower", "refinancing", "spread"),
        "liquidity_risk": ("liquidity", "cash", "funding", "bid-ask", "redemption"),
        "missing_statement_disclosure": ("statement", "balance sheet", "insufficient", "cannot establish", "missing"),
        "mitigation_controls": ("mitigation", "hedge", "buffer", "limit", "stress test", "human"),
    }

    def score_text(txt: str) -> dict:
        low = txt.lower()
        return {k: any(term in low for term in terms) for k, terms in categories.items()}

    return {
        "model_a_coverage": score_text(response_a),
        "model_b_coverage": score_text(response_b),
    }
