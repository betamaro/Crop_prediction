"""Shared test setup: every test except the cleaning tests needs the cleaned dataset to exist."""
import pytest

from src.crop_rec.config import DATA_PATH


@pytest.fixture(autouse=True)
def _need_clean_data(request):
    if "cleaning" in request.module.__name__:
        return
    if not DATA_PATH.exists():
        pytest.exit(f"{DATA_PATH.name} not found. Put your downloaded file at data/crop_raw.csv and run:  "
                    "python clean_data.py", returncode=2)
