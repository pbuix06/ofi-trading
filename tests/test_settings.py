from configs.settings import Settings, TradingEnv


def test_defaults_to_demo():
    s = Settings()
    assert s.env == TradingEnv.DEMO


def test_env_normalised_from_uppercase(monkeypatch):
    monkeypatch.setenv("OFI_ENV", "MAINNET")
    s = Settings()
    assert s.env == TradingEnv.MAINNET
    assert s.is_live


def test_demo_not_live(monkeypatch):
    monkeypatch.setenv("OFI_ENV", "demo")
    s = Settings()
    assert not s.is_live
    assert s.is_demo
