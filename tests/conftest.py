import os
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


@pytest.fixture()
def engine(tmp_path):
    from src.mrm.store import get_engine, init_db
    db = tmp_path / "mrm.db"
    eng = get_engine(f"sqlite:///{db}")
    init_db(eng)
    return eng
