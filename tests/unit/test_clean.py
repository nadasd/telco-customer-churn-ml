import pandas as pd

from src.clean import clean_data


def test_clean_data_transforms_raw_telco_data():
    raw = pd.DataFrame(
        {
            "customerID": ["C001", "C002"],
            "gender": [" Female ", "Male"],
            "tenure": [0, 12],
            "TotalCharges": [" ", "123.45"],
            "Churn": ["No", "Yes"],
        }
    )

    cleaned = clean_data(raw)

    # customerID must not be used as a model feature
    assert "customerid" not in cleaned.columns

    # Column names are normalized
    assert set(cleaned.columns) == {
        "gender",
        "tenure",
        "totalcharges",
        "churn",
    }

    # String values are stripped/lowercased
    assert cleaned["gender"].tolist() == ["female", "male"]

    # TotalCharges becomes numeric
    assert pd.api.types.is_numeric_dtype(cleaned["totalcharges"])

    # Blank TotalCharges -> 0
    assert cleaned.loc[0, "totalcharges"] == 0

    # Valid numeric strings are preserved numerically
    assert cleaned.loc[1, "totalcharges"] == 123.45

    # Churn is encoded as binary
    assert cleaned["churn"].tolist() == [0, 1]


def test_clean_data_preserves_frames_without_optional_columns():
    raw = pd.DataFrame({"gender": [" Female ", " Male "]}, index=[7, 9])

    cleaned = clean_data(raw)

    assert cleaned.columns.tolist() == ["gender"]
    assert cleaned["gender"].tolist() == ["female", "male"]
    assert cleaned.index.tolist() == [0, 1]
    assert raw.index.tolist() == [7, 9]


def test_single_record_matches_batch_cleaning():
    raw = pd.DataFrame(
        {
            " Gender ": [" Female ", " Male "],
            "Contract": [" Month-to-month ", "Two year"],
            "SeniorCitizen": [0, 1],
            "tenure": [12, 48],
            "MonthlyCharges": [85.50, 40.00],
            "TotalCharges": [1026.0, float("nan")],
        },
        index=[7, 9],
    )
    original = raw.copy()
    rows = [clean_data(raw.iloc[[i]]) for i in range(len(raw))]
    pd.testing.assert_frame_equal(pd.concat(rows, ignore_index=True), clean_data(raw))
    pd.testing.assert_frame_equal(raw, original)


def test_single_record_preserves_extension_and_narrow_dtypes():
    raw = pd.DataFrame(
        {
            "gender": pd.Series([" Male "], dtype="string"),
            "tenure": pd.Series([2], dtype="int32"),
            "TotalCharges": [" "],
        }
    )
    batch = clean_data(pd.concat([raw, raw], ignore_index=True))
    pd.testing.assert_frame_equal(clean_data(raw), batch.iloc[:1])
