import pytest

from chess_solver.config import REPO_ROOT, load_config


def pytest_configure(config):
    config.addinivalue_line("markers", "data: needs data/chessred (skipped when missing)")


def pytest_collection_modifyitems(config, items):
    if (REPO_ROOT / load_config()["paths"]["chessred"]).exists():
        return
    skip = pytest.mark.skip(reason="data/chessred not found")
    for item in items:
        if "data" in item.keywords:
            item.add_marker(skip)
