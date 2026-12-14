
import pytest

from src.model_acceptance import check_model_acceptance


@pytest.fixture
def acceptance_config():
    return {
        "minimum_precision": 0.40,
        "minimum_recall": 0.85,
        "minimum_f1": 0.50,
        "maximum_f1_train_validation_gap": 0.10,
    }


@pytest.fixture
def valid_metrics():
    return {
        "precision": 0.42,
        "recall": 0.90,
        "f1": 0.60,
        "f1_gap": 0.05,
    }


def test_accepts_model_when_all_criteria_pass(
    acceptance_config, valid_metrics
):
    result = check_model_acceptance(
        valid_metrics, acceptance_config
    )

    assert result["accepted"] is True
    assert all(result["checks"].values())


@pytest.mark.parametrize(
    ("metric", "value", "failed_check"),
    [
        ("precision", 0.30, "precision"),
        ("recall", 0.80, "recall"),
        ("f1", 0.45, "f1"),
        ("f1_gap", 0.15, "generalization"),
    ],
)
def test_rejects_model_when_one_criterion_fails(
    acceptance_config,
    valid_metrics,
    metric,
    value,
    failed_check,
):
    metrics = valid_metrics.copy()
    metrics[metric] = value

    result = check_model_acceptance(
        metrics, acceptance_config
    )

    assert result["accepted"] is False
    assert result["checks"][failed_check] is False


def test_rejected_model_report_identifies_failed_check(capsys):
    from src.model_acceptance import print_acceptance_report

    print_acceptance_report(
        {"accepted": False, "checks": {"precision": False, "recall": True}}
    )

    report = capsys.readouterr().out
    assert "precision: FAIL" in report
    assert "recall: PASS" in report
    assert "MODEL REJECTED" in report
