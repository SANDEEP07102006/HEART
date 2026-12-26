import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

ZERO_INVALID_COLS = ("RestingBP", "Cholesterol")


def _compute_medians(df: pd.DataFrame) -> dict[str, float]:
    """Compute column medians ignoring clinically invalid 0 values."""
    medians: dict[str, float] = {}
    for col in ZERO_INVALID_COLS:
        if col in df.columns:
            valid = df.loc[df[col] > 0, col]
            medians[col] = float(valid.median())
    return medians


def apply_medians(df: pd.DataFrame, medians: dict[str, float]) -> pd.DataFrame:
    """Replace clinically invalid 0 values with training medians."""
    cleaned = df.copy()
    for col, median_val in medians.items():
        if col in cleaned.columns:
            cleaned.loc[cleaned[col] == 0, col] = median_val
    return cleaned


def preprocess_data(
    data: pd.DataFrame,
    test_size: float = 0.2,
    random_state: int = 42,
):
    """Split, impute invalid zeros, one-hot encode, and scale the dataset.

    Returns (X_train, X_test, y_train, y_test, scaler, train_columns, medians).
    All statistics (medians and scaler) are fit strictly on the training split
    to prevent data leakage.
    """
    df = data.copy()
    X_raw = df.drop("HeartDisease", axis=1)
    y = df["HeartDisease"].astype(int)

    X_train_raw, X_test_raw, y_train, y_test = train_test_split(
        X_raw,
        y,
        test_size=test_size,
        random_state=random_state,
        stratify=y,
    )

    medians = _compute_medians(X_train_raw)
    X_train_raw = apply_medians(X_train_raw, medians)
    X_test_raw = apply_medians(X_test_raw, medians)

    X_train_enc = pd.get_dummies(X_train_raw, dtype=float)
    train_columns = list(X_train_enc.columns)

    X_test_enc = pd.get_dummies(X_test_raw, dtype=float).reindex(
        columns=train_columns, fill_value=0.0
    )

    scaler = StandardScaler()
    X_train = pd.DataFrame(
        scaler.fit_transform(X_train_enc),
        columns=train_columns,
        index=X_train_enc.index,
    )
    X_test = pd.DataFrame(
        scaler.transform(X_test_enc),
        columns=train_columns,
        index=X_test_enc.index,
    )

    return X_train, X_test, y_train, y_test, scaler, train_columns, medians


def prepare_single_input(
    patient: dict,
    train_columns: list[str],
    medians: dict[str, float],
    scaler: StandardScaler,
    selector=None,
):
    """Transform a single patient dict into model-ready scaled features."""
    user_df = pd.DataFrame([patient])
    user_df = apply_medians(user_df, medians)
    user_df = pd.get_dummies(user_df, dtype=float)
    user_df = user_df.reindex(columns=train_columns, fill_value=0.0)
    scaled = pd.DataFrame(scaler.transform(user_df), columns=train_columns)
    if selector is not None:
        return selector.transform(scaled)
    return scaled.to_numpy()
