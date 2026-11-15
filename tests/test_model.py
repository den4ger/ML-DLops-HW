
import pickle
import numpy as np
import pandas as pd

from src.model import CatBoostPreprocessor
from src.model import build_catboost_log_pipeline


def create_test_pipeline():
    pipeline = build_catboost_log_pipeline()

    pipeline.set_params(
        model__iterations = 10,
        model__depth = 3,
        model__learning_rate = 0.1,
        model__thread_count = 1,
        model__verbose=False,)

    return pipeline


def test_pipeline_predictions(sample_data):
    X, y = sample_data

    pipeline = create_test_pipeline()
    pipeline.fit(X, y)

    predictions = pipeline.predict(X)

    assert len(predictions) == len(X)
    assert np.all(np.isfinite(predictions))
    assert np.all(predictions >= 0)


def test_pipeline_save_load(sample_data, tmp_path):
    X, y = sample_data

    pipeline = create_test_pipeline()
    pipeline.fit(X, y)

    predictions_before = pipeline.predict(X)

    model_path = tmp_path / "test_model.pkl"

    with open(model_path, "wb") as file:
        pickle.dump(pipeline, file)

    with open(model_path, "rb") as file:
        loaded_pipeline = pickle.load(file)

    predictions_after = loaded_pipeline.predict(X)

    np.testing.assert_allclose(
        predictions_before,
        predictions_after)

def test_preprocessor_transformations():
    X = pd.DataFrame({
        "latitude": [55.75],
        "longitude": [37.61],
        "accommodates": [2],
        "neighbourhood_cleansed": [None],
        "property_type": ["Apartment"],
        "room_type": ["Entire home/apt"],
    })

    preprocessor = CatBoostPreprocessor()
    transformed = preprocessor.fit(X).transform(X)

    assert transformed.loc[0, "neighbourhood_cleansed"] == "__MISSING__"
    assert transformed.loc[0, "property_type"] == "Apartment"
    assert transformed.loc[0, "room_type"] == "Entire home/apt"
    assert X.loc[0, "neighbourhood_cleansed"] is None
