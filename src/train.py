
import pickle
from pathlib import Path

import numpy as np
from sklearn.model_selection import GroupShuffleSplit
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

from src.s3_utils import load_data_from_s3
from src.model import build_catboost_log_pipeline


PROJECT_ROOT = Path(__file__).resolve().parents[1]
MODEL_PATH = PROJECT_ROOT / "models" / "model.pkl"


def main():
    print("Loading data from S3...")

    df = load_data_from_s3()
    df = df.drop_duplicates().reset_index(drop=True)

    target = "price"

    features = [
        "latitude",
        "longitude",
        "accommodates",
        "bathrooms",
        "bedrooms",
        "beds",
        "minimum_nights",
        "neighbourhood_cleansed",
        "property_type",
        "room_type",
    ]

    required_columns = features + [target, "listing_id"]
    missing_columns = set(required_columns) - set(df.columns)

    if missing_columns:
        raise ValueError(
            f"Missing columns in dataset: {missing_columns}"
        )

    X = df[features]
    y = df[target]
    groups = df["listing_id"]

    if y.isna().any() or (y < 0).any():
        raise ValueError("Target variable contains invalid values.")

    print(f"Dataset shape: {df.shape}")
    print("Splitting data into train and test sets...")

    splitter = GroupShuffleSplit(
        n_splits=1,
        test_size=0.2,
        random_state=42,
    )

    train_idx, test_idx = next(
        splitter.split(X, y, groups=groups)
    )

    X_train = X.iloc[train_idx]
    X_test = X.iloc[test_idx]

    y_train = y.iloc[train_idx]
    y_test = y.iloc[test_idx]

    train_groups = set(groups.iloc[train_idx])
    test_groups = set(groups.iloc[test_idx])

    assert train_groups.isdisjoint(test_groups), (
        "Data leakage detected: listing_id overlap between train and test sets."
    )

    print(f"Train: {X_train.shape}")
    print(f"Test: {X_test.shape}")

    print("Training CatBoost Pipeline...")

    pipeline = build_catboost_log_pipeline()
    pipeline.fit(X_train, y_train)

    print("Evaluating model...")

    y_pred = pipeline.predict(X_test)

    mae = mean_absolute_error(y_test, y_pred)
    rmse = np.sqrt(mean_squared_error(y_test, y_pred))
    r2 = r2_score(y_test, y_pred)

    print(f"MAE:  {mae:.4f}")
    print(f"RMSE: {rmse:.4f}")
    print(f"R2:   {r2:.4f}")

    print("Saving model...")

    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)

    with open(MODEL_PATH, "wb") as file:
        pickle.dump(pipeline, file)

    print(f"Model saved: {MODEL_PATH}")
    print("Training completed successfully.")


if __name__ == "__main__":
    main()
