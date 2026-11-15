import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]

if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import pandas as pd
import pytest

@pytest.fixture
def sample_data():
    X = pd.DataFrame({
        "latitude": [55.75 + i * 0.001 for i in range(20)],
        "longitude": [37.61 + i * 0.001 for i in range(20)],
        "accommodates": [1 + i % 4 for i in range(20)],
        "neighbourhood_cleansed": ["District_A", "District_B"] * 10,
        "property_type": ["Apartment", "House"] * 10,
        "room_type": ["Entire home/apt", "Private room"] * 10,
    })

    y = pd.Series([50 + i * 10 for i in range(20)], name = "price")

    return X, y
