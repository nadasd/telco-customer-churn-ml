
def check_model_acceptance(
    validation_metrics: dict[str, float],
    acceptance_config: dict[str, float],
) -> dict:
    """
    Apply model acceptance rules using validation metrics.

    Rules:
    - Precision >= minimum_precision
    - Recall >= minimum_recall
    - F1 >= minimum_f1
    - Train-validation F1 gap <= maximum_f1_train_validation_gap
    """

    checks = {
        "precision": (
            validation_metrics["precision"]
            >= acceptance_config["minimum_precision"]
        ),
        "recall": (
            validation_metrics["recall"]
            >= acceptance_config["minimum_recall"]
        ),
        "f1": (
            validation_metrics["f1"]
            >= acceptance_config["minimum_f1"]
        ),
        "generalization": (
            validation_metrics["f1_gap"]
            <= acceptance_config["maximum_f1_train_validation_gap"]
        ),
    }

    return {
        "accepted": all(checks.values()),
        "checks": checks,
    }


def print_acceptance_report(result: dict) -> None:
    print("\nModel Acceptance Report")
    print("-----------------------")

    for name, passed in result["checks"].items():
        status = "PASS" if passed else "FAIL"
        print(f"{name}: {status}")

    if result["accepted"]:
        print("\nMODEL ACCEPTED")
    else:
        print("\nMODEL REJECTED")
