from datetime import date
from pathlib import Path
from unittest.mock import Mock, patch
import pytest
from sba930.data import load_series, split_series, history_csv
from sba930.evaluation import naive_forecast, absolute_error
from sba930.experiment import build_messages
from sba930.llm import call_model, model_ids
from sba930.cli import main

PRACTICE = Path(__file__).resolve().parents[1] / "data/practice_series.csv"


def get_split():
    return split_series(load_series(PRACTICE, "observation_date", "practice_index"),
                        date(2024, 6, 1), date(2024, 8, 1))


def test_baseline():
    history, actual = get_split()
    assert naive_forecast(history) == 102
    assert absolute_error(actual.value, 102) == 5


def test_holdout_excluded():
    history, actual = get_split()
    assert len(history) == 6
    assert actual.value == 107
    messages = build_messages("Describe the trend", history, "2024-08-01", "index")
    assert "2024-08-01,107" not in messages[1]["content"]
    assert "2024-07-01,105" not in history_csv(history)


def test_target_must_follow_cutoff():
    history, _ = get_split()
    with pytest.raises(ValueError):
        split_series(history, date(2024, 6, 1), date(2024, 6, 1))


def test_missing_target():
    history, _ = get_split()
    with pytest.raises(ValueError):
        split_series(history, date(2024, 6, 1), date(2024, 8, 1))


def test_missing_and_duplicate_values(tmp_path):
    path = tmp_path / "data.csv"
    path.write_text("date,v\n2024-01-01,.\n2024-02-01,2\n2024-03-01,3\n")
    assert len(load_series(path, "date", "v")) == 2
    path.write_text("date,v\n2024-02-01,2\n2024-02-01,3\n")
    with pytest.raises(ValueError):
        load_series(path, "date", "v")


def test_todo_prompt_rejected():
    history, _ = get_split()
    with pytest.raises(ValueError):
        build_messages("TODO: write prompt", history, "2024-08-01", "index")


def test_models_must_differ(monkeypatch):
    monkeypatch.setenv("MODEL_A", "same")
    monkeypatch.setenv("MODEL_B", "same")
    with pytest.raises(ValueError):
        model_ids()


def test_missing_key(monkeypatch):
    monkeypatch.delenv("GROQ_API_KEY", raising=False)
    with patch("sba930.llm.requests.post") as post:
        with pytest.raises(ValueError):
            call_model("model", [])
        post.assert_not_called()


def test_mocked_groq(monkeypatch):
    monkeypatch.setenv("GROQ_API_KEY", "test-only")
    response = Mock(ok=True)
    response.json.return_value = {"model": "model", "choices": [{"message": {"content": "test fixture"}, "finish_reason": "stop"}], "usage": {"total_tokens": 5}}
    with patch("sba930.llm.requests.post", return_value=response) as post:
        out = call_model("model", [{"role": "user", "content": "sample"}])
        assert out["response"] == "test fixture"
        assert "test-only" not in str(out)
        assert post.call_args.kwargs["json"]["model"] == "model"


def test_http_error(monkeypatch):
    monkeypatch.setenv("GROQ_API_KEY", "test-only")
    with patch("sba930.llm.requests.post", return_value=Mock(ok=False, status_code=429)):
        with pytest.raises(RuntimeError, match="429"):
            call_model("model", [])


def test_preview_does_not_call_api(tmp_path, capsys):
    prompt = tmp_path / "prompt.txt"
    prompt.write_text("Describe trend")
    with patch("sba930.cli.call_model") as call:
        result = main(["run", "--csv", str(PRACTICE), "--value-col", "practice_index", "--cutoff", "2024-06-01", "--target", "2024-08-01", "--prompt", str(prompt), "--source", "synthetic", "--units", "index"])
        assert result == 0
        call.assert_not_called()
        assert "PREVIEW ONLY" in capsys.readouterr().out


def test_live_mock_calls_same_messages(tmp_path, monkeypatch):
    monkeypatch.setenv("MODEL_A", "test-a")
    monkeypatch.setenv("MODEL_B", "test-b")
    prompt = tmp_path / "prompt.txt"
    prompt.write_text("Describe trend")
    with patch("sba930.cli.call_model", side_effect=[{"requested_model": "test-a", "response": "fixture a"}, {"requested_model": "test-b", "response": "fixture b"}]) as call:
        result = main(["run", "--csv", str(PRACTICE), "--value-col", "practice_index", "--cutoff", "2024-06-01", "--target", "2024-08-01", "--prompt", str(prompt), "--source", "synthetic", "--units", "index", "--live", "--results", str(tmp_path)])
        assert result == 0
        assert call.call_count == 2
        assert call.call_args_list[0].args[1] == call.call_args_list[1].args[1]
        assert len(list(tmp_path.glob("run_*.json"))) == 1
def test_mae_and_rmse_metrics():
    from sba930.evaluation import mean_absolute_error, root_mean_squared_error
    actuals = [100.0, 104.0, 102.0]
    forecasts = [101.0, 100.0, 102.0]
    assert round(mean_absolute_error(actuals, forecasts), 4) == round(5.0 / 3.0, 4)
    assert round(root_mean_squared_error(actuals, forecasts), 4) == round((17.0 / 3.0) ** 0.5, 4)


def test_optimization_and_risk_helpers():
    from sba930.experiment import optimize_prompt, extract_numeric_forecast, assess_risks
    opt = optimize_prompt("Forecast WTI crude oil.")
    assert "OPTIMIZED ANALYTICAL PROTOCOL" in opt
    assert '"forecast_value"' in opt
    assert extract_numeric_forecast('{"forecast_value": 92.45, "units": "USD/barrel"}') == 92.45
    assert extract_numeric_forecast("Forecast value: 3.80") == 3.80
    cov = assess_risks(
        "Market volatility and credit risk with liquidity risk; balance sheet missing; mitigation controls.",
        "Volatility only."
    )
    assert cov["model_a_coverage"]["credit_risk"] is True
    assert cov["model_b_coverage"]["credit_risk"] is False
