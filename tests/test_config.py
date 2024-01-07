from pathlib import Path

from uber_forecast.config import DEFAULT_CONFIG, PROJECT_ROOT, _deep_update, load_config, resolve


def test_default_config_exists():
    assert DEFAULT_CONFIG.is_file()
