import subprocess
from unittest.mock import Mock

import pandas as pd
import pytest
import scripts.run_pipeline as pipeline


def test_dataset_hash_changes_with_data_and_ignores_dataframe_index():
    original = pd.DataFrame({"tenure": [1, 12], "churn": [0, 1]})
    reindexed = original.copy()
    reindexed.index = [10, 20]
    changed = original.copy()
    changed.loc[1, "tenure"] = 13

    assert pipeline.compute_dataset_hash(original) == pipeline.compute_dataset_hash(
        reindexed
    )
    assert pipeline.compute_dataset_hash(original) != pipeline.compute_dataset_hash(
        changed
    )


@pytest.mark.parametrize(
    "error",
    [FileNotFoundError("git unavailable"), subprocess.CalledProcessError(1, "git")],
)
def test_git_commit_is_unknown_when_git_cannot_report_head(monkeypatch, error):
    monkeypatch.setattr(pipeline.subprocess, "check_output", Mock(side_effect=error))

    assert pipeline.get_git_commit() == "unknown"


def test_mlflow_schema_rejects_unsupported_nullable_integer_dtype():
    frame = pd.DataFrame({"tenure": pd.Series([1], dtype="Int64")})

    with pytest.raises(TypeError, match="tenure=Int64"):
        pipeline.build_mlflow_schema(frame)
