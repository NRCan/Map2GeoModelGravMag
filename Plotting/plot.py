"""Generate 2D, 3D, and PDF diagnostic plots for modeled outputs."""

import numpy as np
import math
import logging
from pathlib import Path
import geopandas as gpd
import matplotlib.pyplot as plt
import matplotlib
import matplotlib.colors as mcolors
import matplotlib.backends.backend_pdf
from vtk import vtkLookupTable
import rasterio
from rasterio.mask import mask
from rasterio.plot import show
import pyvista as pv
from Util.params_compat import use_and_plot_field_gravi_enabled, use_and_plot_field_mag_enabled
from Util.path_utils import build_output_path
from GravMagfft2DGauss.method_name_map import GRAV_METHOD_NAMES, MAG_METHOD_NAMES

log = logging.getLogger(__name__)


# color map for lf10 (order as in lf10_to_number)
colors_lf10 = ['#FFFFFF','#FFC0CB', '#FFA500', '#A52A2A', '#FFFF00', '#F0E78C', '#006401', '#800080', '#ADD8E6', '#4863A0']


def _set_colorbar_unit(colorbar, unit: str) -> None:
    """Place a concise unit label above a Matplotlib colorbar."""
    colorbar.ax.set_title(unit, pad=4)


def _gravity_component_unit(method_id: int, params: dict) -> str:
    """Return the output unit for one configured gravity method."""
    if int(method_id) in {1, 2, 3}:
        return "mGal"
    return "Eö" if bool(params.get("eotvos", 1)) else "mGal/m"


def _magnetic_component_unit(method_id: int) -> str:
    """Return the output unit for one configured magnetic method."""
    if int(method_id) in {1, 2, 3, 4, 5}:
        return "nT"
    return "nT/m"


def _lf10_colormap() -> tuple[matplotlib.colors.ListedColormap, float, float]:
    """Return the LF10 colormap with one bin centered on each integer class code."""
    return matplotlib.colors.ListedColormap(colors_lf10, name="my_colormap"), -0.5, 9.5


def _horizontal_bounds_with_padding(params: dict) -> tuple[float, float, float, float]:
    """
    Return AOI bounds for display and clipping.

    Preferred source is explicit AOI keys (`aoi_minx/aoi_maxx/aoi_miny/aoi_maxy`).
    Fallback derives AOI from modeled bounds (`min/max`) and horizontal padding.
    """
    if all(k in params for k in ("aoi_minx", "aoi_maxx", "aoi_miny", "aoi_maxy")):
        return (
            float(params["aoi_minx"]),
            float(params["aoi_maxx"]),
            float(params["aoi_miny"]),
            float(params["aoi_maxy"]),
        )

    hpad_x = float(params.get("hpadding_x", params.get("hpadding", 0.0)))
    hpad_y = float(params.get("hpadding_y", params.get("hpadding", 0.0)))
    return (
        float(params["minx"]) + hpad_x,
        float(params["maxx"]) - hpad_x,
        float(params["miny"]) + hpad_y,
        float(params["maxy"]) - hpad_y,
    )


def _uses_flin_flon_residual_mag(params: dict) -> bool:
    """Return whether the configured field mag input is the Flin Flon residual RTP grid."""
    path_input_mag = params.get("path_input_mag")
    if not path_input_mag:
        return False
    return Path(str(path_input_mag)).name == "FlinFlon-Snow Lake_50m_MAG_Residual_Total_Field_RTP.ers"


def normalize_2d_array(arr):
    """
    Normalize a 2D NumPy array to the range [0, 1].

    Parameters:
        arr (np.ndarray): Input 2D array.

    Returns:
        np.ndarray: Normalized 2D array.
    """
    arr = np.asarray(arr, dtype=float)
    finite = np.isfinite(arr)
    if not np.any(finite):
        return np.full(arr.shape, np.nan, dtype=float)

    arr_min = np.min(arr[finite])
    arr_max = np.max(arr[finite])

    if arr_max == arr_min:
        return np.where(finite, 0.0, np.nan)

    return np.where(finite, (arr - arr_min) / (arr_max - arr_min), np.nan)

def describe_data(data: np.ndarray) -> dict[str, float]:
    """
    Generate descriptive statistics for a given dataset.

    The function takes a numpy ndarray and computes various statistical metrics.
    These metrics include the count of elements, mean, sample standard deviation,
    minimum and maximum values, 2nd percentile, 25th percentile, median (50th
    percentile), 75th percentile, and 98th percentile. The results are returned
    as a dictionary with keys representing the metric names and values as the
    computed statistical results.

    Parameters:
        data (np.ndarray): Numeric NumPy array (typically 2D in this module).

    Returns:
        dict[str, float]: A dictionary containing the descriptive statistics as
        keys (e.g., 'mean', 'std', 'min', etc.) and their corresponding calculated
        values as floats.
    """
    finite = np.asarray(data, dtype=float)
    finite = finite[np.isfinite(finite)]
    if finite.size == 0:
        return {key: np.nan for key in ("count", "mean", "std", "min", "2%", "25%", "50%", "75%", "98%", "max")}

    stats = {
        "count": float(finite.size),
        "mean": np.mean(finite),
        "std": np.std(finite, ddof=1) if finite.size > 1 else 0.0,
        "min": np.min(finite),
        "2%": np.percentile(finite, 2),
        "25%": np.percentile(finite, 25),
        "50%": np.median(finite),
        "75%": np.percentile(finite, 75),
        "98%": np.percentile(finite, 98),
        "max": np.max(finite),
    }

    #for key, value in stats.items():
    #    print(f"{key}: {value}")

    return stats

def plotmag(litho: np.ndarray, gdf: "GeoDataFrame", magfields: np.ndarray, mag: np.ndarray, params: dict) -> plt.Figure:
    """
    Plots multiple geospatial and simulation data layers for visualization purposes.

    This method generates a matplotlib figure with four subplots that visualize different
    types of data: lithological codes, geological data as polygons, simulated magnetic fields,
    and processed magnetic field data. These layers are derived from the input parameters and
    are plotted using various colormaps and configurations. The function allows comparison
    of geological and geophysical data in a single figure.

    Parameters
    ----------
    litho : np.ndarray
        Array representing lithological codes where each value corresponds to a specific
        lithological classification.
    gdf : GeoDataFrame
        Geopandas GeoDataFrame containing geological unit information including geometries
        and additional attributes like colors.
    magfields : np.ndarray
        2D array representing magnetic field simulations. Values are plotted using a color map
        to depict magnetic field variations over space.
    mag : np.ndarray
        2D array of processed magnetic field data. Data values are displayed using a jet color map
        and scaled with specified minimum and maximum values.
    params : dict
        Dictionary containing plotting bounds and style options. Expected keys include
        `minx`, `maxx`, `miny`, `maxy`, `hpadding`, and `value_column`.

    Returns
    -------
    plt.Figure
        Matplotlib figure containing the generated subplots for the lithological codes, geological
        data, simulated magnetic fields, and processed magnetic data.
    """
    xmin, xmax, ymin, ymax = _horizontal_bounds_with_padding(params)
    extent = [xmin, xmax, ymin, ymax]

    if params['value_column'] == '10_classes':
        mycolormap, vmin, vmax = _lf10_colormap()
    else:
        raise ValueError("Unknown value_column from Natmap classes for plotting mag.")

    fig = plt.figure(figsize=(10, 10))

    plt.subplot(2,2,1)
    #plt.imshow(litho[:, :], vmin=0.0, vmax=9.1, interpolation='none')
    plt.imshow(
        litho,
        extent=extent,
        origin='lower',
        cmap=mycolormap,
        vmin=vmin,
        vmax=vmax,
        interpolation='none',
    )
    #plt.colorbar(shrink=0.75, location='bottom')
    plt.title('Litho code')

    ax1 = plt.subplot(2,2,2)
    if "colors" in gdf.columns:
        gdf.plot(ax=ax1, categorical=True, color=gdf["colors"])
    elif params.get("key_column") in gdf.columns:
        gdf.plot(ax=ax1, column=params["key_column"], categorical=True, cmap="tab20")
    else:
        gdf.plot(ax=ax1)
    #plt.colorbar(shrink=0.75, location='bottom')
    plt.title('Natmap code')

    ax3 = plt.subplot(2,2,3)
    image3 = ax3.imshow(
        normalize_2d_array(magfields[:, :]),
        extent=extent,
        origin='lower',
        vmin=0,
        vmax=1,
        interpolation='none',
        cmap='jet',
    )
    colorbar3 = fig.colorbar(image3, ax=ax3, shrink=0.75, location='bottom')
    _set_colorbar_unit(colorbar3, "normalized")
    ax3.set_title('Normalized Mag - Simulated')

    stats = describe_data(mag[:,:])

    ax4 = plt.subplot(2,2,4)
    #plt.imshow(mag[:,:], extent=extent, vmin=stats['2%'], vmax=stats['98%'], cmap='jet')
    #plt.imshow(normalize_2d_array(mag[:, :]), extent=extent, vmin=0, vmax=1, cmap='jet')
    if _uses_flin_flon_residual_mag(params):
        image4 = ax4.imshow(mag[:, :], extent=extent, origin='lower', cmap='jet', vmin=-750, vmax=1750)
        field_unit = "nT"
    else:
        image4 = ax4.imshow(normalize_2d_array(mag[:, :]), extent=extent, origin='lower', cmap='jet')
        field_unit = "normalized"
    #plt.imshow(mag[:, :], extent=extent, cmap='jet')
    colorbar4 = fig.colorbar(image4, ax=ax4, shrink=0.75, location='bottom')
    _set_colorbar_unit(colorbar4, field_unit)
    ax4.set_title('Mag - Field')
    #plt.show()
    return fig

def plotgravi(litho: np.ndarray, gdf: "GeoDataFrame", gravfields: np.ndarray, gravi: np.ndarray,
              params: dict) -> plt.Figure:
    """
    Plots gravitational and lithological data using geospatial and simulation data.

    The function generates a four-panel matplotlib figure that visualizes the lithological
    grid data, geospatial data, simulated gravimetric data, and field gravimetric data with
    proper color mappings and annotations. The extent of plots is defined according to the
    provided parameters.

    Parameters:
        litho (np.ndarray): 2D lithology-code grid.
        gdf (GeoDataFrame): Polygon geology with plotting colors.
        gravfields (np.ndarray): 2D simulated gravity component.
        gravi (np.ndarray): 2D field gravity data.
        params (dict): Expected keys include `minx`, `maxx`, `miny`, `maxy`,
            `hpadding`, and `value_column`.

    Returns:
        matplotlib.figure.Figure: The finalized matplotlib figure containing four subplots.
    """
    xmin, xmax, ymin, ymax = _horizontal_bounds_with_padding(params)
    extent = [xmin, xmax, ymin, ymax]

    if params['value_column'] == '10_classes':
        mycolormap, vmin, vmax = _lf10_colormap()
    else:
        raise ValueError("Unknown value_column from Natmap classes for plotting gravi.")

    fig = plt.figure(figsize=(10, 10))

    plt.subplot(2,2,1)
    #plt.imshow(litho[:, :], interpolation='none')
    plt.imshow(
        litho[:, :],
        extent=extent,
        origin='lower',
        cmap=mycolormap,
        vmin=vmin,
        vmax=vmax,
        interpolation='none',
    )
    #plt.colorbar(shrink=0.75, location='bottom')
    plt.title('Litho code')

    ax1 = plt.subplot(2,2,2)
    if "colors" in gdf.columns:
        gdf.plot(ax=ax1, categorical=True, color=gdf["colors"])
    elif params.get("key_column") in gdf.columns:
        gdf.plot(ax=ax1, column=params["key_column"], categorical=True, cmap="tab20")
    else:
        gdf.plot(ax=ax1)
    #plt.colorbar(shrink=0.75, location='bottom')
    plt.title('Natmap code')

    ax3 = plt.subplot(2,2,3)
    image3 = ax3.imshow(
        normalize_2d_array(gravfields[:, :]),
        extent=extent,
        origin='lower',
        vmin=0,
        vmax=1,
        interpolation='none',
        cmap='jet',
    )
    colorbar3 = fig.colorbar(image3, ax=ax3, shrink=0.75, location='bottom')
    _set_colorbar_unit(colorbar3, "normalized")
    ax3.set_title('Normalized Grav - Simulated')

    stats = describe_data(gravi[:,:])

    ax4 = plt.subplot(2,2,4)
    image4 = ax4.imshow(gravi[:, :], extent=extent, origin='lower', cmap='jet')
    #plt.imshow(gravi[:, :], extent=extent, vmin=stats['2%'], vmax=stats['98%'], cmap='jet')
    #plt.imshow(normalize_2d_array(gravi[:,:]), extent=extent, vmin=0, vmax=1, cmap='jet')
    colorbar4 = fig.colorbar(image4, ax=ax4, shrink=0.75, location='bottom')
    _set_colorbar_unit(colorbar4, "mGal")
    ax4.set_title('Grav - Field')
    #plt.show()
    return fig

def plot_tiltmaps(tilt_maps: np.ndarray) -> plt.Figure:
    """
    Generate a composite plot for tilt maps from simulated gravity, field gravity,
    and field magnetic data.

    Parameters
    ----------
    tilt_maps : np.ndarray
        A 3-dimensional numpy array containing three 2D tilt maps in this order:
        [simulated gravity tilt, field gravity tilt, field magnetic tilt].

    Returns
    -------
    matplotlib.figure.Figure
        The composite figure object containing three subplots of tilt maps.
    """
    fig, axes = plt.subplots(3, 1, figsize=(10, 8), constrained_layout=True)
    titles = (
        "Tilt Simulated Gravi",
        "Tilt Field gravi - for display only - not from components",
        "Tilt Field Mag",
    )

    for idx, ax in enumerate(axes):
        im = ax.imshow(tilt_maps[idx, :, :], interpolation="none", cmap="jet", origin="lower")
        ax.set_title(titles[idx])
        # Keep per-panel colorbars compact and readable.
        colorbar = fig.colorbar(
            im,
            ax=ax,
            orientation="horizontal",
            fraction=0.04,
            pad=0.08,
            shrink=0.55,
            aspect=30,
        )
        _set_colorbar_unit(colorbar, "rad")

    #plt.show()
    return fig

def plotrockprop(
    lith: np.ndarray,
    den: np.ndarray | None = None,
    sus: np.ndarray | None = None,
) -> plt.Figure:
    """
    Visualize lithology and every available modeled rock property. Density and
    susceptibility panels are omitted when that modeling modality is disabled.

    Parameters
    ----------
    lith : np.ndarray
        A 2D numpy array representing lithology codes.
    den : np.ndarray or None
        A 2D numpy array representing density contrasts in g/cm³, when gravity is modeled.
    sus : np.ndarray or None
        A 2D numpy array representing dimensionless SI magnetic susceptibility values,
        when magnetics are modeled.

    Returns
    -------
    plt.Figure
        A Matplotlib figure containing lithology plus the available property panels.
    """
    mycolormap, vmin, vmax = _lf10_colormap()
    panels = [("Litho code", lith, mycolormap, vmin, vmax, "class code")]
    if den is not None:
        panels.append(("Density contrast", den, "jet", None, None, "g/cm³"))
    if sus is not None:
        panels.append(("Magnetic susceptibility", sus, "jet", None, None, "SI"))

    fig, axes = plt.subplots(1, len(panels), figsize=(4 * len(panels), 4), squeeze=False)
    for ax, (title, values, cmap, panel_vmin, panel_vmax, unit) in zip(axes[0], panels):
        image = ax.imshow(
            values[:, :],
            interpolation="none",
            cmap=cmap,
            vmin=panel_vmin,
            vmax=panel_vmax,
            origin="lower",
        )
        colorbar_ticks = np.arange(len(colors_lf10)) if title == "Litho code" else None
        colorbar = fig.colorbar(
            image,
            ax=ax,
            orientation="horizontal",
            shrink=0.75,
            ticks=colorbar_ticks,
        )
        _set_colorbar_unit(colorbar, unit)
        ax.set_title(title)

    return fig


def _surface_layer_or_none(volume: object) -> np.ndarray | None:
    """Return the first layer of a non-empty 3D array, otherwise ``None``."""
    if not isinstance(volume, np.ndarray) or volume.ndim != 3:
        return None
    if any(size == 0 for size in volume.shape):
        return None
    return volume[..., 0]

def plot_images(images: np.ndarray, params: dict, rows: int = 3, cols: int = 3) -> plt.Figure:
    """
    Plot modeled component images on a regular subplot grid.

    Parameters:
    - images: Array-like image stack with shape `(n_images, ny, nx)`.
    - params: Parameter dictionary with `modeling` and method-list keys.
    - rows, cols: Kept for API compatibility; layout is computed from `images`.
    """

    titles = {}
    units = {}

    if params['modeling'] == 1:
        for methods in np.arange(len(params['mag_modeling_methods'])):
            key = params['mag_modeling_methods'][methods]
            titles[methods] = MAG_METHOD_NAMES[key]
            units[methods] = _magnetic_component_unit(key)

    if params['modeling'] == 2:
        for methods in np.arange(len(params['gravi_modeling_methods'])):
            key = params['gravi_modeling_methods'][methods]
            titles[methods] = GRAV_METHOD_NAMES[key]
            units[methods] = _gravity_component_unit(key, params)

    if images is None or not isinstance(images, np.ndarray) or images.ndim != 3 or images.shape[0] == 0:
        return None
    num_images = int(images.shape[0])
    if num_images == 4:
        nrows, ncols = 2, 2
    else:
        ncols = 3
        nrows = num_images // ncols + (num_images % ncols > 0)

    fig = plt.figure(figsize=(12, 8))
    #plt.subplots_adjust(hspace=0.5)

    for i in range(num_images):

        axes = plt.subplot(nrows, ncols, i + 1)
        im = axes.imshow(images[i, :, :], cmap='jet', origin='lower')

        # Set title if titles dictionary is provided
        if titles and i in titles:
            axes.set_title(titles[i])

        colorbar = fig.colorbar(
            im,
            ax=axes,
            location="right",
            fraction=0.046,
            pad=0.04,
        )
        if i in units:
            _set_colorbar_unit(colorbar, units[i])

    # Adjust layout
    plt.tight_layout()
    #plt.show()
    return fig


def _greatest_depth_slice_z(three_d_lf10: np.ndarray, dz: float) -> float:
    """Return the geology-convention Z coordinate of the deepest cell center."""
    if three_d_lf10.ndim != 3 or three_d_lf10.shape[2] == 0:
        raise ValueError("three_d_lf10 must be a non-empty 3D array.")
    return -(three_d_lf10.shape[2] - 0.5) * dz


def _prepare_slice(slice_mesh) -> None:
    """Apply display conventions to a PyVista slice mesh."""
    slice_mesh.cell_data.active_scalars_name = "values"


def _finite_clim(volume: np.ndarray) -> tuple[float, float]:
    """Return finite scalar limits suitable for a PyVista color range."""
    finite = np.asarray(volume, dtype=float)[np.isfinite(volume)]
    if finite.size == 0:
        raise ValueError("Cannot plot a volume with no finite values.")
    vmin = float(finite.min())
    vmax = float(finite.max())
    if np.isclose(vmin, vmax):
        vmax = vmin + 1.0
    return vmin, vmax


def _build_pyvista_slices(
        grid: pv.ImageData,
        center_x: float,
        center_y: float,
        deepest_z: float,
) -> tuple[pv.PolyData, pv.PolyData, pv.PolyData]:
    """Create the standard PyVista layout: center X/Y slices plus deepest Z slice."""
    x_slice = grid.slice(normal="x", origin=(center_x, center_y, 0.0))
    y_slice = grid.slice(normal="y", origin=(center_x, center_y, 0.0))
    deepest_slice = grid.slice(normal="z", origin=(center_x, center_y, deepest_z))

    for slice_mesh in (x_slice, y_slice, deepest_slice):
        _prepare_slice(slice_mesh)

    return x_slice, y_slice, deepest_slice


def _volume_to_pyvista_xyz(volume: np.ndarray) -> np.ndarray:
    """
    Convert internal `(ny, nx, nz)` storage to PyVista `(nx, ny, nz)` order.

    Internal modeled grids follow the canonical world-grid convention:
    - axis 0 (`ny`) runs from south to north
    - axis 1 (`nx`) runs from west to east

    PyVista `ImageData` expects world axes that increase geometrically:
    - X: west to east
    - Y: south to north

    Internal Z indices run from the surface downward. PyVista coordinates use
    geology convention (Z positive upward), so Z data are reversed before they
    are placed on a positive-spacing grid whose top edge is Z=0.
    """
    if volume.ndim != 3:
        raise ValueError(f"Expected a 3D volume, got ndim={volume.ndim}")
    return np.ascontiguousarray(np.transpose(volume[:, :, ::-1], (1, 0, 2)))


def _render_pyvista_volume(
        volume: np.ndarray,
        minx: float,
        miny: float,
        dx: float,
        dy: float,
        dz: float,
        output_filename: str,
        *,
        cmap,
        scalar_bar_title: str,
        clim: tuple[float, float],
        n_colors: int | None = None,
) -> None:
    """Render a 3D volume as center X/Y slices plus the deepest Z slice and save as PDF."""
    volume_xyz = _volume_to_pyvista_xyz(volume)
    nx, ny, nz = volume_xyz.shape
    zmin = -nz * dz
    grid = pv.ImageData()
    grid.dimensions = np.array(volume_xyz.shape) + 1
    grid.origin = (minx, miny, zmin)
    grid.spacing = (dx, dy, dz)
    grid.cell_data["values"] = volume_xyz.flatten(order="F")
    maxx = minx + (nx * dx)
    maxy = miny + (ny * dy)
    maxz = zmin + (nz * dz)

    center_x = minx + (nx * dx) / 2
    center_y = miny + (ny * dy) / 2
    x_slice, y_slice, deepest_slice = _build_pyvista_slices(
        grid,
        center_x=center_x,
        center_y=center_y,
        deepest_z=_greatest_depth_slice_z(volume_xyz, dz),
    )

    plotter = pv.Plotter(off_screen=True)
    mesh_kwargs = {
        "scalars": "values",
        "cmap": cmap,
        "clim": clim,
    }
    if n_colors is not None:
        mesh_kwargs["n_colors"] = n_colors
    plotter.add_mesh(x_slice, scalar_bar_args={"title": scalar_bar_title, "n_labels": 0}, **mesh_kwargs)
    plotter.add_mesh(y_slice, show_scalar_bar=False, **mesh_kwargs)
    plotter.add_mesh(deepest_slice, show_scalar_bar=False, **mesh_kwargs)
    plotter.add_axes()
    plotter.show_bounds(
        axes_ranges=(minx, maxx, miny, maxy, zmin, maxz),
        grid="front",
        location="outer",
        ticks="outside",
        xtitle="Easting (m)",
        ytitle="Northing (m)",
        ztitle="Z (m)",
        n_zlabels=2,
        fmt="%.0f",
    )
    plotter.view_isometric()
    plotter.camera.Azimuth(180.0)
    plotter.show(auto_close=False, window_size=(3840, 2400))
    screenshot = plotter.screenshot(None, return_img=True, window_size=(3840, 2400))
    plotter.close()

    fig, ax = plt.subplots(figsize=(16, 10), dpi=300)
    ax.imshow(screenshot)
    ax.axis("off")
    fig.subplots_adjust(left=0, right=1, bottom=0, top=1)
    fig.savefig(output_filename, format="pdf", bbox_inches="tight", pad_inches=0)
    plt.close(fig)


def plot_pyvista(
        three_d_lf10: np.ndarray,
        density: np.ndarray | None,
        magsus: np.ndarray | None,
        minx: float,
        miny: float,
        dx: float,
        dy: float,
        dz: float,
        unik_filename: str,
        params: dict
) -> None:
    """
    Render PyVista screenshots for the lithology volume and, when available, the
    matching density and magnetic-susceptibility volumes.

    This function visualizes volumetric data provided in the form of a 3D numpy
    array (three_d_lf10) using PyVista. It generates orthogonal slices through
    the data, flips them along the Z-axis, and exports the resulting visualization
    to a PDF file backed by a rendered screenshot. Optionally, the data can also
    be saved as a `.vtk` file for further analysis or use.

    Parameters
    ----------
    three_d_lf10 : np.ndarray
        Three-dimensional lithofacies volume to visualize.
    density : np.ndarray or None
        Density model plotted with the same slice layout when available.
    magsus : np.ndarray or None
        Magnetic-susceptibility model plotted with the same layout when available.
    minx, miny : float
        Origin of the horizontal grid in model coordinates.
    dx, dy, dz : float
        Cell spacing along each model axis.
    unik_filename : str
        Unique filename stem for the PDF and optional VTK files.
    params : dict
        Runtime configuration. ``path_output`` selects the destination directory;
        ``save_vtk_file`` controls VTK export; ``value_column`` selects the
        lithofacies color scheme.

    Raises
    ------
    KeyError
        If a required configuration key is missing.
    ValueError
        If ``value_column`` is unsupported or a supplied volume is invalid.
    """
    if params['value_column'] == '10_classes':
        mycolormap, vmin, vmax = _lf10_colormap()
    else:
        raise ValueError("Unknown value_column from Natmap classes for plotting with Pyvista.")

    litho_pdf_filename = str(build_output_path(params['path_output'], unik_filename + "_litho.pdf"))
    _render_pyvista_volume(
        three_d_lf10,
        minx,
        miny,
        dx,
        dy,
        dz,
        litho_pdf_filename,
        cmap=mycolormap,
        scalar_bar_title="Lithology class code",
        clim=(0.0, 9.0),
        n_colors=10,
    )

    if isinstance(density, np.ndarray):
        _render_pyvista_volume(
            density,
            minx,
            miny,
            dx,
            dy,
            dz,
            str(build_output_path(params['path_output'], unik_filename + "_density.pdf")),
            cmap="jet",
            scalar_bar_title="Density contrast (g/cm³)",
            clim=_finite_clim(density),
        )
    else:
        log.info("Skipping PyVista density figure because density model is unavailable.")

    if isinstance(magsus, np.ndarray):
        _render_pyvista_volume(
            magsus,
            minx,
            miny,
            dx,
            dy,
            dz,
            str(build_output_path(params['path_output'], unik_filename + "_magsus.pdf")),
            cmap="jet",
            scalar_bar_title="Magnetic susceptibility (SI)",
            clim=_finite_clim(magsus),
        )
    else:
        log.info("Skipping PyVista magnetic-susceptibility figure because susceptibility model is unavailable.")

    if params['save_vtk_file']:
        vtk_filename = str(build_output_path(params['path_output'], unik_filename + '.vtk'))
        volume_xyz = _volume_to_pyvista_xyz(three_d_lf10)
        grid = pv.ImageData()
        grid.dimensions = np.array(volume_xyz.shape) + 1
        grid.origin = (minx, miny, -volume_xyz.shape[2] * dz)
        grid.spacing = (dx, dy, dz)
        grid.cell_data["values"] = volume_xyz.flatten(order="F")
        grid.save(vtk_filename)


def generate_plots(
        params: dict,
        cropped_3d: dict,
        cropped_2d: dict,
        cropped_gravfields: "ndarray",
        cropped_magfields: "ndarray",
        tilt_maps: "ndarray",
        fieldmag: "ndarray",
        fieldgravi: "ndarray",
        gdf: "GeoDataFrame",
        minx: float,
        miny: float,
        maxx: float,
        maxy: float,
        unik_filename: str,
        fieldmag_valid_mask: "ndarray | None" = None,
        fieldgravi_valid_mask: "ndarray | None" = None,
) -> None:
    """
    Generate a set of diagnostic figures and save them into a single PDF.

    The function plots available rock properties and modeled gravity/magnetic components,
    and conditionally adds field-vs-simulated comparison plots. ``tilt_maps`` remains
    part of the interface for compatibility and future QC output, but is intentionally
    not written to the PDF.

    Args:
        params (dict): Dictionary containing parameters for modeling, plotting, and file
            output configuration.
        cropped_3d (dict): Dictionary containing cropped 3D data arrays such as "three_d_lf10",
            "density", and "magsus".
        cropped_2d (dict): Dictionary of cropped 2D outputs. Used here for tilt-map handling.
        cropped_gravfields (ndarray): Array of cropped gravitational field data.
        cropped_magfields (ndarray): Array of cropped magnetic field data.
        tilt_maps (ndarray): Array containing tilt maps. Retained for compatibility;
            currently not added to the output PDF.
        fieldmag (ndarray): Magnetic field array for optional comparison plotting.
        fieldgravi (ndarray): Gravity field array for optional comparison plotting.
        gdf (GeoDataFrame): GeoPandas dataframe containing geometries for spatial analysis.
        minx (float): Minimum X-coordinate of the bounding box for clipping.
        miny (float): Minimum Y-coordinate of the bounding box for clipping.
        maxx (float): Maximum X-coordinate of the bounding box for clipping.
        maxy (float): Maximum Y-coordinate of the bounding box for clipping.
        unik_filename (str): Unique filename identifier for the output PDF file.

    Returns:
        None
    """
    figs = []
    lithology_surface = _surface_layer_or_none(cropped_3d.get("three_d_lf10"))
    density_surface = _surface_layer_or_none(cropped_3d.get("density"))
    magsus_surface = _surface_layer_or_none(cropped_3d.get("magsus"))
    if lithology_surface is not None:
        figs.append(
            plotrockprop(
                lithology_surface,
                density_surface,
                magsus_surface,
            )
        )
    else:
        log.warning("Skipping rock-property plot because the lithology model is unavailable.")

    if density_surface is None:
        log.info("Rock-property plot omits density because the gravity model is unavailable.")
    if magsus_surface is None:
        log.info("Rock-property plot omits susceptibility because the magnetic model is unavailable.")

    # Intentionally retained: tilt-map computation and this argument are part of the
    # saved-product/QC interface even though tilt maps are not currently added to the PDF.
    _ = tilt_maps

    params["modeling"] = 2
    fig2 = plot_images(cropped_gravfields, params)
    if fig2 is not None:
        figs.append(fig2)

    params["modeling"] = 1
    fig3 = plot_images(cropped_magfields, params)
    if fig3 is not None:
        figs.append(fig3)

    has_valid_fieldmag = (
        np.any(fieldmag_valid_mask)
        if isinstance(fieldmag_valid_mask, np.ndarray)
        else fieldmag is not None and np.any(np.isfinite(fieldmag))
    )
    if use_and_plot_field_mag_enabled(params) and fieldmag is not None and has_valid_fieldmag and isinstance(cropped_magfields, np.ndarray) and cropped_magfields.shape[0] > 0:
        aoi_minx, aoi_maxx, aoi_miny, aoi_maxy = _horizontal_bounds_with_padding(params)
        gdf_sub = gdf.clip((aoi_minx, aoi_miny, aoi_maxx, aoi_maxy), keep_geom_type=True)

        selected_method = params["mag_component_to_plot"]
        modeling_methods = params["mag_modeling_methods"]
        if len(modeling_methods) == 0:
            log.warning("Skipping magnetic comparison plot: `mag_modeling_methods` is empty.")
        elif selected_method not in modeling_methods:
            log.warning(
                "Skipping magnetic comparison plot: selected method %s not in modeled methods %s.",
                selected_method,
                modeling_methods,
            )
        else:
            method_index = np.where(np.array(modeling_methods) == selected_method)[0][0]

            # Extract the corresponding slice
            selected_modelled_data = cropped_magfields[method_index, :, :]

            fig5 = plotmag(
                cropped_3d["three_d_lf10"][..., 0],
                gdf_sub,
                selected_modelled_data,
                fieldmag,
                params,
            )
            figs.append(fig5)

    has_valid_fieldgravi = (
        np.any(fieldgravi_valid_mask)
        if isinstance(fieldgravi_valid_mask, np.ndarray)
        else fieldgravi is not None and np.any(np.isfinite(fieldgravi))
    )
    if use_and_plot_field_gravi_enabled(params) and fieldgravi is not None and has_valid_fieldgravi and isinstance(cropped_gravfields, np.ndarray) and cropped_gravfields.shape[0] > 0:
        aoi_minx, aoi_maxx, aoi_miny, aoi_maxy = _horizontal_bounds_with_padding(params)
        gdf_sub = gdf.clip((aoi_minx, aoi_miny, aoi_maxx, aoi_maxy), keep_geom_type=True)

        selected_method = params["gravi_component_to_plot"]
        modeling_methods = params["gravi_modeling_methods"]
        if len(modeling_methods) == 0:
            log.warning("Skipping gravity comparison plot: `gravi_modeling_methods` is empty.")
        elif selected_method not in modeling_methods:
            log.warning(
                "Skipping gravity comparison plot: selected method %s not in modeled methods %s.",
                selected_method,
                modeling_methods,
            )
        else:
            method_index = np.where(np.array(modeling_methods) == selected_method)[0][0]

            # Extract the corresponding slice
            selected_modelled_data = cropped_gravfields[method_index, :, :]

            fig6 = plotgravi(
                cropped_3d["three_d_lf10"][..., 0],
                gdf_sub,
                selected_modelled_data,
                fieldgravi,
                params,
            )
            figs.append(fig6)

    if use_and_plot_field_mag_enabled(params) and fieldmag is not None and not has_valid_fieldmag:
        log.warning("Skipping magnetic comparison plot: measured magnetic mask contains no valid data.")
    if use_and_plot_field_gravi_enabled(params) and fieldgravi is not None and not has_valid_fieldgravi:
        log.warning("Skipping gravity comparison plot: measured gravity mask contains no valid data.")

    if len(figs) == 0:
        log.warning("No plots generated because all requested plot inputs are unavailable.")
        return

    outfn_plot = str(build_output_path(params["path_output"], unik_filename + ".pdf"))
    pdf = matplotlib.backends.backend_pdf.PdfPages(outfn_plot)
    for fig in figs:
        pdf.savefig(fig)
    pdf.close()
