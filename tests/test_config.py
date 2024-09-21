from pathlib import Path

from uber_forecast.config import DEFAULT_CONFIG, PROJECT_ROOT, _deep_update, load_config, resolve


def test_default_config_exists():
    assert DEFAULT_CONFIG.is_file()


def test_load_config_has_required_sections():
    cfg = load_config()
    for key in ["seed", "data", "split", "walk_forward", "features", "models", "backtest", "output"]:
        assert key in cfg


def test_overrides_are_merged_without_mutating_defaults():
    base = load_config()
    cfg = load_config(overrides={"models": {"ridge": {"alpha": 1.0}}, "seed": 7})
    assert cfg["models"]["ridge"]["alpha"] == 1.0
    assert cfg["seed"] == 7
    assert cfg["models"]["lstm"] == base["models"]["lstm"]
    assert load_config()["seed"] == base["seed"]


def test_deep_update_replaces_leaves_only():
    out = _deep_update({"a": {"b": 1, "c": 2}, "d": 3}, {"a": {"b": 10}})
    assert out == {"a": {"b": 10, "c": 2}, "d": 3}


def test_resolve_relative_and_absolute():
    assert resolve("data/raw") == PROJECT_ROOT / "data" / "raw"
    assert resolve("/tmp/x") == Path("/tmp/x")
