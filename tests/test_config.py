from credit_risk.config import PROJECT_ROOT, load_config


def test_config_loads():
    cfg = load_config()
    assert cfg["data"]["target"] == "TARGET"
    assert cfg["paths"]["raw_dir"] == PROJECT_ROOT / "data" / "raw"
