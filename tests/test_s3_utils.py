
import io

import pandas as pd
import pytest

from src import s3_utils


def test_load_data_from_s3(monkeypatch):
    # Подготовка тестового CSV
    csv_data = (
        "listing_id,price,accommodates\n"
        "1,100,2\n"
        "2,200,4\n")

    fake_body = io.BytesIO(csv_data.encode("utf-8"))

    class FakeS3Client:
        def get_object(self, Bucket, Key):
            assert Bucket == "test-bucket"
            assert Key == "test.csv"
            return {"Body": fake_body}

    # Подмена переменных окружения
    monkeypatch.setenv("S3_BUCKET", "test-bucket")
    monkeypatch.setenv("S3_KEY", "test.csv")

    # Подмена S3-клиента
    monkeypatch.setattr(
        s3_utils,
        "get_s3_client",
        lambda: FakeS3Client()
    )

    df = s3_utils.load_data_from_s3()

    assert isinstance(df, pd.DataFrame)
    assert df.shape == (2, 3)
    assert df["price"].tolist() == [100, 200]


def test_load_data_from_s3_without_config(monkeypatch):
    monkeypatch.delenv("S3_BUCKET", raising=False)
    monkeypatch.delenv("S3_KEY", raising=False)

    with pytest.raises(ValueError):
        s3_utils.load_data_from_s3()
