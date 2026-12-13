import pytest

from src.load_data import load_data


def test_load_data_raises_file_not_found(tmp_path):
    missing_path = tmp_path / "missing.csv"

    with pytest.raises(FileNotFoundError, match="File not found"):
        load_data(str(missing_path))
