from examples.LIBERO.eval_files.model2libero_interface import ModelClient


def test_acrosswam2_action_horizon_is_read_from_canonical_config() -> None:
    framework = {
        "name": "AcrossWAM2",
        "acrosswam2": {"action": {"horizon": 50}},
    }
    assert ModelClient._resolve_fixed_action_horizon(framework, "AcrossWAM2") == 50


def test_legacy_action_horizon_path_remains_supported() -> None:
    framework = {"action_model": {"action_horizon": 32}}
    assert ModelClient._resolve_fixed_action_horizon(framework, "LaWAM") == 32
