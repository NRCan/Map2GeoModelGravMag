from __future__ import annotations

import numpy as np
import pytest

import main
from Util.params_compat import normalize_params


def test_property_sampling_defaults_preserve_existing_multipliers() -> None:
    params = normalize_params({})

    sampling = params["rock_property_sampling"]
    assert sampling["density"]["within_class_stddev_multiplier"] == 0.35
    assert (
        sampling["magnetic_susceptibility"]["linear"]["within_class_stddev_multiplier"]
        == 0.50
    )
    assert (
        sampling["magnetic_susceptibility"]["log10"]["within_class_stddev_multiplier"]
        == 0.35
    )


def test_property_sampling_normalizes_explicit_multipliers() -> None:
    params = normalize_params(
        {
            "rock_property_sampling": {
                "density": {"within_class_stddev_multiplier": "0.2"},
                "magnetic_susceptibility": {
                    "linear": {"within_class_stddev_multiplier": 0.4},
                    "log10": {"within_class_stddev_multiplier": 0.1},
                },
            }
        }
    )

    sampling = params["rock_property_sampling"]
    assert sampling["density"]["within_class_stddev_multiplier"] == 0.2
    assert sampling["magnetic_susceptibility"]["linear"]["within_class_stddev_multiplier"] == 0.4
    assert sampling["magnetic_susceptibility"]["log10"]["within_class_stddev_multiplier"] == 0.1


@pytest.mark.parametrize("invalid_value", [-0.1, float("inf"), float("nan"), True, "not-a-number"])
def test_property_sampling_rejects_invalid_multipliers(invalid_value: object) -> None:
    params = {
        "rock_property_sampling": {
            "density": {"within_class_stddev_multiplier": invalid_value},
        }
    }

    with pytest.raises(ValueError, match="rock_property_sampling.density.within_class_stddev_multiplier"):
        normalize_params(params)


def test_density_generation_uses_configured_multiplier(monkeypatch: pytest.MonkeyPatch) -> None:
    params = normalize_params(
        {
            "rock_property_sampling": {
                "density": {"within_class_stddev_multiplier": 0.2},
            }
        }
    )
    geology = np.zeros((1, 1, 1), dtype=np.int16)
    captured: dict[str, float] = {}

    def fake_generate_gaussian_den(*, geological_array, params, sigma_scaler):
        captured["multiplier"] = sigma_scaler
        return np.zeros_like(geological_array, dtype=float)

    monkeypatch.setattr(main, "generate_gaussian_den", fake_generate_gaussian_den)

    main._generate_density(geology, params)

    assert captured["multiplier"] == 0.2


@pytest.mark.parametrize(
    ("use_log", "expected_multiplier", "expected_generator"),
    [
        (0, 0.4, "linear"),
        (1, 0.1, "log10"),
    ],
)
def test_susceptibility_generation_uses_mode_specific_multiplier(
    monkeypatch: pytest.MonkeyPatch,
    use_log: int,
    expected_multiplier: float,
    expected_generator: str,
) -> None:
    params = normalize_params(
        {
            "use_log_transformed_susc": use_log,
            "rock_property_sampling": {
                "magnetic_susceptibility": {
                    "linear": {"within_class_stddev_multiplier": 0.4},
                    "log10": {"within_class_stddev_multiplier": 0.1},
                },
            },
        }
    )
    geology = np.zeros((1, 1, 1), dtype=np.int16)
    captured: dict[str, object] = {}

    def fake_linear(*, geological_array, params, sigma_scaler):
        captured.update(generator="linear", multiplier=sigma_scaler)
        return np.zeros_like(geological_array, dtype=float)

    def fake_log10(*, geological_array, params, sigma_scaler):
        captured.update(generator="log10", multiplier=sigma_scaler)
        return np.zeros_like(geological_array, dtype=float)

    monkeypatch.setattr(main, "generate_gaussian_sus", fake_linear)
    monkeypatch.setattr(main, "generate_gaussian_sus_from_log_transformed_susc", fake_log10)

    main._generate_magnetic_susceptibility(geology, params)

    assert captured == {
        "generator": expected_generator,
        "multiplier": expected_multiplier,
    }
