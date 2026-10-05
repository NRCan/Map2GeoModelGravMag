import geopandas as gpd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pytest
from shapely.geometry import Point

from Plotting import plot


@pytest.mark.parametrize(
    ("has_density", "has_susceptibility", "expected_titles"),
    [
        (True, True, {"Litho code", "Density contrast", "Magnetic susceptibility"}),
        (True, False, {"Litho code", "Density contrast"}),
        (False, True, {"Litho code", "Magnetic susceptibility"}),
        (False, False, {"Litho code"}),
    ],
)
def test_plotrockprop_adds_only_available_property_panels(
    has_density,
    has_susceptibility,
    expected_titles,
):
    lithology = np.array([[0, 1], [2, 3]], dtype=np.int16)
    density = np.ones((2, 2), dtype=float) if has_density else None
    susceptibility = np.ones((2, 2), dtype=float) if has_susceptibility else None

    figure = plot.plotrockprop(lithology, density, susceptibility)
    try:
        panel_titles = {axis.get_title() for axis in figure.axes if axis.images}
        assert panel_titles == expected_titles
    finally:
        plt.close(figure)


def test_plotrockprop_labels_every_colorbar() -> None:
    lithology = np.array([[0, 1], [2, 3]], dtype=np.int16)
    density = np.ones((2, 2), dtype=float)
    susceptibility = np.ones((2, 2), dtype=float)

    figure = plot.plotrockprop(lithology, density, susceptibility)
    try:
        colorbar_titles = [
            axis.get_title()
            for axis in figure.axes
            if axis.get_label() == "<colorbar>"
        ]
        assert colorbar_titles == ["class code", "g/cm³", "SI"]
    finally:
        plt.close(figure)


def test_plotrockprop_maps_integer_lithology_codes_to_matching_colors() -> None:
    lithology = np.arange(10, dtype=np.int16).reshape(2, 5)

    figure = plot.plotrockprop(lithology)
    try:
        lithology_axis = next(axis for axis in figure.axes if axis.get_title() == "Litho code")
        lithology_image = lithology_axis.images[0]
        mapped_colors = lithology_image.cmap(lithology_image.norm(np.arange(10)))
        expected_colors = matplotlib.colors.to_rgba_array(plot.colors_lf10)
        np.testing.assert_allclose(mapped_colors, expected_colors)

        lithology_colorbar = next(
            axis
            for axis in figure.axes
            if axis.get_label() == "<colorbar>" and axis.get_title() == "class code"
        )
        np.testing.assert_array_equal(lithology_colorbar.get_xticks(), np.arange(10))
    finally:
        plt.close(figure)


@pytest.mark.parametrize(
    ("params", "expected_units"),
    [
        (
            {"modeling": 2, "gravi_modeling_methods": [1, 4, 7, 9], "eotvos": 1},
            ["mGal", "Eö", "Eö", "Eö"],
        ),
        (
            {"modeling": 2, "gravi_modeling_methods": [1, 4], "eotvos": 0},
            ["mGal", "mGal/m"],
        ),
        (
            {"modeling": 1, "mag_modeling_methods": [1, 5, 6, 11]},
            ["nT", "nT", "nT/m", "nT/m"],
        ),
    ],
)
def test_plot_images_labels_component_units(params, expected_units) -> None:
    method_key = "gravi_modeling_methods" if params["modeling"] == 2 else "mag_modeling_methods"
    images = np.ones((len(params[method_key]), 2, 2), dtype=float)

    figure = plot.plot_images(images, params)
    try:
        colorbar_titles = [
            axis.get_title()
            for axis in figure.axes
            if axis.get_label() == "<colorbar>"
        ]
        assert colorbar_titles == expected_units
    finally:
        plt.close(figure)


def test_comparison_and_tilt_plots_label_colorbars() -> None:
    geology = gpd.GeoDataFrame(
        {"colors": ["#808080"]},
        geometry=[Point(0.5, 0.5)],
    )
    grid = np.arange(4, dtype=float).reshape(2, 2)
    params = {
        "minx": 0.0,
        "maxx": 2.0,
        "miny": 0.0,
        "maxy": 2.0,
        "hpadding": 0.0,
        "value_column": "10_classes",
        "path_input_mag": "FlinFlon-Snow Lake_50m_MAG_Residual_Total_Field_RTP.ers",
    }

    figures_and_units = [
        (plot.plotmag(grid, geology, grid, grid, params), ["normalized", "nT"]),
        (plot.plotgravi(grid, geology, grid, grid, params), ["normalized", "mGal"]),
        (plot.plot_tiltmaps(np.stack([grid, grid, grid])), ["rad", "rad", "rad"]),
    ]
    try:
        for figure, expected_units in figures_and_units:
            colorbar_titles = [
                axis.get_title()
                for axis in figure.axes
                if axis.get_label() == "<colorbar>"
            ]
            assert colorbar_titles == expected_units
    finally:
        for figure, _ in figures_and_units:
            plt.close(figure)


@pytest.mark.parametrize(
    ("density", "susceptibility", "expected_missing"),
    [
        (np.ones((2, 2, 1)), None, "susceptibility"),
        (None, np.ones((2, 2, 1)), "density"),
    ],
)
def test_generate_plots_passes_single_modality_to_rock_property_plot(
    monkeypatch,
    tmp_path,
    density,
    susceptibility,
    expected_missing,
):
    captured = {}

    def _capture_rock_properties(lithology, density_values, susceptibility_values):
        captured["lithology"] = lithology
        captured["density"] = density_values
        captured["susceptibility"] = susceptibility_values
        return plt.figure()

    monkeypatch.setattr(plot, "plotrockprop", _capture_rock_properties)
    monkeypatch.setattr(plot, "plot_images", lambda *_args, **_kwargs: None)

    params = {
        "path_output": str(tmp_path),
        "use_and_plot_field_mag": 0,
        "use_and_plot_field_gravi": 0,
    }
    cropped_3d = {
        "three_d_lf10": np.ones((2, 2, 1), dtype=np.int16),
        "density": density,
        "magsus": susceptibility,
    }

    plot.generate_plots(
        params,
        cropped_3d,
        {},
        np.empty((0, 2, 2)),
        np.empty((0, 2, 2)),
        None,
        None,
        None,
        gpd.GeoDataFrame(geometry=[]),
        0.0,
        0.0,
        2.0,
        2.0,
        "single-modality",
    )

    assert captured["lithology"].shape == (2, 2)
    assert captured[expected_missing] is None
    available = "density" if expected_missing == "susceptibility" else "susceptibility"
    assert captured[available].shape == (2, 2)


def test_surface_layer_or_none_rejects_missing_or_empty_volumes():
    assert plot._surface_layer_or_none(None) is None
    assert plot._surface_layer_or_none(np.ones((2, 2))) is None
    assert plot._surface_layer_or_none(np.empty((2, 2, 0))) is None
