from __future__ import annotations

import albumentations as A
import numpy as np

from shape_to_3D.shape_to_3D import (
    _count_defined_rock_units,
    _fill_invalid_field_values,
    _replay_2d_field_and_mask,
    get_albumentation,
    make3D,
    project_surface_to_3D,
)


def _transform_names(aug) -> list[str]:
    """Collect nested Albumentations transform class names from a composed transform."""
    return [t.__class__.__name__ for t in aug.transforms]


def test_get_albumentation_rectangular_excludes_axis_swapping_transforms() -> None:
    """Verify rectangular grids drop augmentations that would swap unequal axes."""
    aug = get_albumentation((80, 120))
    names = _transform_names(aug)

    assert "RandomRotate90" not in names
    assert "Transpose" not in names


def test_get_albumentation_square_keeps_axis_swapping_transforms() -> None:
    """Verify square grids retain augmentations that swap equivalent axes."""
    aug = get_albumentation((96, 96))
    names = _transform_names(aug)

    assert "RandomRotate90" in names
    assert "Transpose" in names


def test_fill_invalid_field_values_preserves_mask_and_returns_finite_support() -> None:
    field = np.array([[1.0, -9999.0], [3.0, np.nan]], dtype=np.float32)
    valid = np.array([[True, False], [True, False]])

    filled = _fill_invalid_field_values(field, valid)

    assert np.all(np.isfinite(filled))
    np.testing.assert_array_equal(valid, np.array([[True, False], [True, False]]))
    np.testing.assert_allclose(filled[valid], field[valid])


def test_replay_2d_transforms_field_and_mask_in_registration() -> None:
    compose = A.ReplayCompose([A.HorizontalFlip(p=1.0)])
    field = np.arange(6, dtype=np.float32).reshape(2, 3)
    valid = np.array([[True, False, False], [False, True, True]])
    replay = compose(image=field, mask=valid.astype(np.uint8))["replay"]

    transformed_field, transformed_valid = _replay_2d_field_and_mask(replay, field, valid)

    np.testing.assert_array_equal(transformed_field, np.fliplr(field))
    np.testing.assert_array_equal(transformed_valid, np.fliplr(valid))
    assert transformed_valid.dtype == np.bool_


def test_lower_surface_uses_default_facies_instead_of_negative_code(monkeypatch) -> None:
    rock = np.array([[1, 2]], dtype=np.int16)
    monkeypatch.setattr(
        "shape_to_3D.shape_to_3D.make_polynomial_surface",
        lambda nrows, ncols: np.ones((nrows, ncols), dtype=float),
    )
    monkeypatch.setattr("shape_to_3D.shape_to_3D.random.randint", lambda _low, _high: 0)

    volume, _ = project_surface_to_3D(
        rock, nrows=1, ncols=2, dz=1.0, maxz=3.0, padding=0,
        lower_surface_prob=100, fill_value=0,
    )

    np.testing.assert_array_equal(volume[:, :, 0], rock)
    assert np.all(volume[:, :, 1:] == 0)
    assert not np.any(volume < 0)


def test_full_depth_projection_consumes_no_random_surface_state(monkeypatch) -> None:
    rock = np.array([[1, 2]], dtype=np.int16)
    monkeypatch.setattr(
        "shape_to_3D.shape_to_3D.make_polynomial_surface",
        lambda *_args, **_kwargs: (_ for _ in ()).throw(AssertionError("surface should not be generated")),
    )
    monkeypatch.setattr(
        "shape_to_3D.shape_to_3D.random.randint",
        lambda *_args, **_kwargs: (_ for _ in ()).throw(AssertionError("RNG should not be consumed")),
    )

    volume, zbase = project_surface_to_3D(
        rock, nrows=1, ncols=2, dz=1.0, maxz=3.0, padding=0, lower_surface_prob=0
    )

    np.testing.assert_array_equal(volume, np.broadcast_to(rock[:, :, None], (1, 2, 3)))
    np.testing.assert_array_equal(zbase, np.full((1, 2), 3, dtype=np.int32))


def test_defined_rock_unit_count_excludes_default_code() -> None:
    rock = np.array([[0, 1, 2], [0, 2, 1]], dtype=np.int16)

    assert _count_defined_rock_units(rock, default_code=0) == 2


def test_make3d_keeps_field_masks_registered_without_changing_lithology(monkeypatch) -> None:
    rock = np.array([[1, 2, 3], [4, 5, 6]], dtype=np.int16)
    measured = np.arange(6, dtype=np.float32).reshape(2, 3) + 10.0
    valid = np.array([[True, False, True], [False, True, True]])

    monkeypatch.setattr(
        "shape_to_3D.shape_to_3D.gridutil.GetFieldDataWithMask",
        lambda _params, _path, _default, **_kwargs: (measured.copy(), valid.copy()),
    )
    monkeypatch.setattr(
        "shape_to_3D.shape_to_3D.make_polynomial_surface",
        lambda nrows, ncols: np.zeros((nrows, ncols), dtype=float),
    )

    class _Flip3D:
        def __call__(self, *, image, mask):
            return {"image": np.flip(image, axis=0), "mask": np.flip(mask, axis=0)}

    monkeypatch.setattr("shape_to_3D.shape_to_3D.get_volumentation", lambda _shape: _Flip3D())

    params = {
        "dx": 1.0,
        "dy": 1.0,
        "dz": 1.0,
        "maxz": 2.0,
        "padding": 1,
        "min_num_rock_units": 1,
        "lower_surface_prob": 0,
        "apply_deform_2D": 0,
        "apply_deform_3D": 1,
        "minx": 0.0,
        "maxx": 3.0,
        "miny": 0.0,
        "maxy": 2.0,
        "nx": 3,
        "ny": 2,
        "use_and_plot_field_mag": 1,
        "use_and_plot_field_gravi": 1,
        "path_input_mag": "mag.tif",
        "path_input_gravi": "grav.tif",
        "default_mag_value": -9999.0,
        "default_gravi_value": -9999.0,
    }

    lithology, _, _, mag_mask, grav_mask, _, _ = make3D(rock, params)

    np.testing.assert_array_equal(mag_mask, np.flipud(valid))
    np.testing.assert_array_equal(grav_mask, np.flipud(valid))
    np.testing.assert_array_equal(lithology[..., 0], np.flipud(rock))
    assert 0 not in np.unique(lithology)
