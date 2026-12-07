from __future__ import annotations

import numpy as np

import main
from Util.npz_io import read_npz_metadata, save_npz


def test_prepare_magnetic_fields_skips_bzz_and_tilt_when_disabled() -> None:
    params = {
        "use_and_plot_field_mag": 1,
        "compute_tilt_products": 0,
        "compute_field_vertical_derivatives": 0,
        "default_mag_value": -9999.0,
    }
    geom = {"nx": 2, "ny": 2, "dx": 100.0, "dy": 100.0}
    simmagfields = np.zeros((1, 2, 2), dtype=np.float32)
    field_mag = np.ones((2, 2), dtype=np.float32)
    valid_mask = np.ones((2, 2), dtype=bool)

    _, fieldmag, field_bzz, fieldmag_tilt = main._prepare_magnetic_fields(
        params, geom, simmagfields, field_mag, valid_mask
    )

    assert isinstance(fieldmag, np.ndarray)
    assert field_bzz is None
    assert fieldmag_tilt is None


def test_prepare_gravity_fields_skips_gzz_and_tilt_when_disabled() -> None:
    params = {
        "use_and_plot_field_gravi": 1,
        "compute_tilt_products": 0,
        "compute_field_vertical_derivatives": 0,
    }
    geom = {"nx": 2, "ny": 2, "dx": 100.0, "dy": 100.0}
    simgravfields = np.zeros((1, 2, 2), dtype=np.float32)
    field_gravi = np.ones((2, 2), dtype=np.float32)

    _, fieldgravi, field_gzz, fieldgravi_tilt = main._prepare_gravity_fields(
        params, geom, simgravfields, field_gravi
    )

    assert isinstance(fieldgravi, np.ndarray)
    assert field_gzz is None
    assert fieldgravi_tilt is None


def test_measured_products_share_mask_and_do_not_require_lithology() -> None:
    """The late validity mask applies to base, derivative, and tilt outputs."""
    params = {
        "use_and_plot_field_mag": 1,
        "compute_tilt_products": 1,
        "compute_field_vertical_derivatives": 1,
        "default_mag_value": -9999.0,
    }
    geom = {"nx": 4, "ny": 4, "dx": 100.0, "dy": 100.0}
    simmagfields = np.zeros((1, 4, 4), dtype=np.float32)
    field_mag = np.arange(16, dtype=np.float32).reshape(4, 4)
    valid_mask = np.ones((4, 4), dtype=bool)
    valid_mask[1, 2] = False

    _, fieldmag, field_bzz, fieldmag_tilt = main._prepare_magnetic_fields(
        params, geom, simmagfields, field_mag, valid_mask
    )

    assert np.isnan(fieldmag[1, 2])
    assert np.isnan(field_bzz[1, 2])
    assert np.isnan(fieldmag_tilt[1, 2])
    assert np.all(np.isfinite(fieldmag[valid_mask]))
    assert np.all(np.isfinite(field_bzz[valid_mask]))
    assert np.all(np.isfinite(fieldmag_tilt[valid_mask]))


def test_exact_default_value_is_invalid_for_legacy_gravity_input() -> None:
    params = {
        "use_and_plot_field_gravi": 1,
        "compute_tilt_products": 0,
        "compute_field_vertical_derivatives": 0,
        "default_gravi_value": -9999.0,
    }
    geom = {"nx": 2, "ny": 2, "dx": 100.0, "dy": 100.0}
    field_gravi = np.array([[1.0, -9999.0], [2.0, 3.0]], dtype=np.float32)

    _, fieldgravi, _, _ = main._prepare_gravity_fields(
        params,
        geom,
        np.zeros((1, 2, 2), dtype=np.float32),
        field_gravi,
    )

    assert np.isnan(fieldgravi[0, 1])
    assert np.all(np.isfinite(fieldgravi[[0, 1, 1], [0, 0, 1]]))


def test_modeled_tilt_uses_method_1_even_when_it_is_not_first(monkeypatch) -> None:
    modeled = np.stack(
        [np.full((2, 3), 11.0, dtype=np.float32), np.full((2, 3), 1.0, dtype=np.float32)]
    )
    captured = {}

    def _capture(_nx, _ny, _dx, _dy, field):
        captured["field"] = field.copy()
        return field

    monkeypatch.setattr(main, "_compute_and_lowpass_tilt", _capture)

    result = main._compute_modeled_tilt_or_nan(
        3, 2, 100.0, 100.0, modeled, [11, 1], "magnetic"
    )

    np.testing.assert_array_equal(captured["field"], modeled[1])
    np.testing.assert_array_equal(result, modeled[1])


def test_build_npz_payload_omits_unavailable_arrays_and_loads_without_pickle(tmp_path) -> None:
    params = {
        "save_output_grid_mode": "2d",
        "ztop": 0.0,
        "dz": 50.0,
        "hpadding": 0.0,
        "minx": 0.0,
        "maxx": 300.0,
        "miny": 0.0,
        "maxy": 200.0,
    }
    cropped_lf10 = np.ones((2, 3, 1), dtype=np.float32)
    cropped = {
        "cropped_3d": {
            "three_d_lf10": cropped_lf10,
            "density": None,
            "magsus": None,
        },
        "cropped_2d": {
            "simgrav_tilt": None,
            "simmag_tilt": None,
        },
        "cropped_gravfields": np.zeros((0, 2, 3), dtype=np.float32),
        "cropped_magfields": np.zeros((0, 2, 3), dtype=np.float32),
        "fieldmag": None,
        "field_bzz": None,
        "fieldmag_tilt": None,
        "fieldgravi": None,
        "field_gzz": None,
        "fieldgravi_tilt": None,
        "fieldmag_valid_mask": None,
        "fieldgravi_valid_mask": None,
        "crop_slice_x": slice(None),
        "crop_slice_y": slice(None),
        "pad_x": 0,
        "pad_y": 0,
    }
    geom = {
        "xc": np.array([0.0, 1.0, 2.0]),
        "yc": np.array([10.0, 11.0]),
        "x_cell_centers": np.array([50.0, 150.0, 250.0]),
        "y_cell_centers": np.array([50.0, 150.0]),
        "zc": np.array([-25.0]),
        "nx": 3,
        "ny": 2,
        "nz": 1,
        "nz_earth": 1,
        "nz_forward": 1,
        "n_air_layers": 0,
        "dx": 100.0,
        "dy": 100.0,
        "dz": 50.0,
    }

    arrays, metadata = main._build_npz_payload(
        params=params,
        cropped=cropped,
        geom=geom,
        replay_2D=None,
        seed_3d=123,
        modeled_method_name_map={"gravity": {}, "magnetic": {}},
        has_grav_methods=False,
        has_mag_methods=False,
    )

    assert "simgrav_tilt" not in arrays
    assert "simmag_tilt" not in arrays
    assert "fieldmag_valid_mask" not in arrays
    assert "fieldgravi_valid_mask" not in arrays
    for redundant_layer_count in ("nz", "nz_earth", "nz_forward", "n_air_layers"):
        assert redundant_layer_count not in arrays
    np.testing.assert_allclose(arrays["x_coords"], [50.0, 150.0, 250.0])
    np.testing.assert_allclose(arrays["y_coords"], [50.0, 150.0])
    assert np.all(np.isnan(arrays["density_3D"]))
    assert metadata["horizontal_bounds_role"] == "cell_edges"
    assert metadata["horizontal_coordinate_role"] == "cell_centers"
    assert metadata["horizontal_y_index_direction"] == "south_to_north"
    assert metadata["horizontal_grid_registration_version"] == 2
    assert metadata["params"] is params
    assert metadata["replay_2d"] is None
    assert metadata["modeled_methods"] == {"gravity": [], "magnetic": []}
    assert metadata["model_crs"] is None
    assert metadata["fieldmag_source_crs"] is None
    assert metadata["fieldmag_reprojected_to_model_crs"] == np.bool_(False)

    archive_path = tmp_path / "pickle_free.npz"
    save_npz(archive_path, arrays=arrays, metadata=metadata)
    with np.load(archive_path, allow_pickle=False) as archive:
        decoded_metadata = read_npz_metadata(archive)
        for name in archive.files:
            assert not archive[name].dtype.hasobject
        for redundant_layer_count in ("nz", "nz_earth", "nz_forward", "n_air_layers"):
            assert redundant_layer_count not in archive.files
        np.testing.assert_equal(archive["density_3D"], arrays["density_3D"])
        assert decoded_metadata["params"] == params
        assert decoded_metadata["replay_2d"] is None
        assert decoded_metadata["schema_version"] == 2
        assert decoded_metadata["format"] == "Map2GeoModelGravMag"
        assert decoded_metadata["producer"] == "Map2GeoModelGravMag"
