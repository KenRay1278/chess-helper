from chess_solver.config import load_config


def test_load_config_has_sections():
    cfg = load_config()
    for key in ("seed", "paths", "patches", "engine", "classifier"):
        assert key in cfg


def test_torch_imports():
    import torch

    assert torch.__version__
