"""Tests for mudata option configuration across mudata versions."""

from types import SimpleNamespace

from napistu.genomics import _configure_mudata_pull_on_update


def test_configure_mudata_pull_on_update_uses_settings_api():
    """mudata 0.4 stores pull_on_update on the settings object."""
    mudata_module = SimpleNamespace(settings=SimpleNamespace(pull_on_update=True))

    _configure_mudata_pull_on_update(mudata_module)

    assert mudata_module.settings.pull_on_update is False


def test_configure_mudata_pull_on_update_uses_set_options_api():
    """mudata 0.3 exposes pull_on_update through set_options."""
    recorded = {}

    def set_options(pull_on_update):
        recorded["pull_on_update"] = pull_on_update

    mudata_module = SimpleNamespace(set_options=set_options)

    _configure_mudata_pull_on_update(mudata_module)

    assert recorded["pull_on_update"] is False


def test_configure_mudata_pull_on_update_ignores_unknown_api():
    """Unknown mudata builds skip configuration instead of raising."""
    mudata_module = SimpleNamespace()

    _configure_mudata_pull_on_update(mudata_module)
