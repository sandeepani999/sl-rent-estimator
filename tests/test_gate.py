"""Champion vs challenger quality gate."""
import pytest

from src.gate import apply_override, decide

CHAMP = {"MAE_LKR": 41_000, "RMSE_LKR": 100_000, "MAPE_%": 30.0, "R2": 0.73}


def test_first_model_becomes_champion():
    assert decide(None, CHAMP)[0] is True


def test_better_challenger_promoted():
    assert decide(CHAMP, {**CHAMP, "MAE_LKR": 39_000, "R2": 0.74})[0] is True


def test_worse_challenger_rejected():
    assert decide(CHAMP, {**CHAMP, "MAE_LKR": 45_000})[0] is False


def test_lower_mae_but_much_worse_r2_rejected():
    assert decide(CHAMP, {**CHAMP, "MAE_LKR": 40_000, "R2": 0.60})[0] is False


def test_override_promotes_and_keeps_both_reasons():
    promote, reason, decision = apply_override(
        *decide(CHAMP, {**CHAMP, "MAE_LKR": 45_000}), "leakage fix: old scores were inflated")
    assert promote is True and decision == "PROMOTE (override)"
    assert "leakage fix" in reason and "MAE not better" in reason      # what the gate said is kept


def test_no_override_changes_nothing():
    assert apply_override(False, "MAE not better", None) == (False, "MAE not better", "REJECT")


def test_override_needs_a_reason():
    with pytest.raises(SystemExit):
        apply_override(False, "MAE not better", "   ")
