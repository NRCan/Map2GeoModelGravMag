"""Construct and deform 3D geology from a rasterized lithofacies surface."""

import warnings
from contextlib import contextmanager

import cv2
import numpy as np
import albumentations as A
import volumentations as V
import random
from scipy.ndimage import gaussian_filter
from symfit import Poly, variables, parameters, Model

from GridUtil import gridutil
from Physical_rock_properties import constants
from Util.params_compat import use_and_plot_field_gravi_enabled, use_and_plot_field_mag_enabled
from Util.random_utils import derive_child_seed


class InsufficientRockUnitsError(ValueError):
    """Raised when the input patch has fewer lithological units than required."""


@contextmanager
def _temporary_global_rng(seed: int):
    """Temporarily set NumPy and Python global RNG states to a fixed seed.

    The previous RNG states are restored on exit, even if an exception occurs.
    This is used to replay identical random 3D deformations across modalities.
    """
    np_state = np.random.get_state()
    py_state = random.getstate()
    np.random.seed(seed)
    random.seed(seed)
    try:
        yield
    finally:
        np.random.set_state(np_state)
        random.setstate(py_state)


def _replay_2d_field_and_mask(
        replay_2d: dict,
        field_2d: np.ndarray,
        valid_mask_2d: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Replay one 2D transform on a continuous field and categorical mask."""
    with warnings.catch_warnings():
        warnings.filterwarnings(
            "ignore",
            message="GridDistortion could work incorrectly in ReplayMode*",
            category=UserWarning,
            module="albumentations",
        )
        transformed = A.ReplayCompose.replay(
            replay_2d,
            image=field_2d,
            mask=valid_mask_2d.astype(np.uint8),
        )
    return transformed["image"], np.asarray(transformed["mask"]) > 0


def _fill_invalid_field_values(field_2d: np.ndarray, valid_mask_2d: np.ndarray) -> np.ndarray:
    """Return a finite field whose invalid cells have a smooth mean-value fill."""
    field = np.asarray(field_2d, dtype=np.float32).copy()
    valid = np.asarray(valid_mask_2d, dtype=bool) & np.isfinite(field)
    if not np.any(valid):
        return np.zeros(field.shape, dtype=np.float32)

    field[~valid] = float(np.mean(field[valid]))
    smoothed = gaussian_filter(field, sigma=2)
    field[~valid] = smoothed[~valid]
    return field.astype(np.float32)


def _require_param_keys(params: dict, keys: tuple[str, ...], context: str) -> None:
    """Raise KeyError when any required parameter key is missing."""
    missing = [k for k in keys if k not in params]
    if missing:
        raise KeyError(f"{context}: missing required params: {', '.join(missing)}")


def _validate_make3d_inputs(rock_array: np.ndarray, params: dict, use_field_mag: bool, use_field_gravi: bool) -> None:
    """Validate `make3D` inputs and required parameter keys."""
    _require_param_keys(
        params,
        (
            "dx",
            "dy",
            "dz",
            "maxz",
            "padding",
            "min_num_rock_units",
            "lower_surface_prob",
            "apply_deform_2D",
            "apply_deform_3D",
            "minx",
            "maxx",
            "miny",
            "maxy",
        ),
        "make3D",
    )

    if rock_array.ndim != 2:
        raise ValueError(f"make3D: rock_array must be 2D, got ndim={rock_array.ndim}")
    if params["dx"] <= 0 or params["dy"] <= 0 or params["dz"] <= 0 or params["maxz"] <= 0:
        raise ValueError("make3D: dx, dy, dz, and maxz must be > 0")
    if params["padding"] < 0:
        raise ValueError("make3D: padding must be >= 0")
    if params["maxx"] <= params["minx"] or params["maxy"] <= params["miny"]:
        raise ValueError(
            "make3D: invalid bounds. "
            f"Got minx={params['minx']}, maxx={params['maxx']}, miny={params['miny']}, maxy={params['maxy']}"
        )
    if params["min_num_rock_units"] < 1:
        raise ValueError("make3D: min_num_rock_units must be >= 1")
    if not (0 <= params["lower_surface_prob"] <= 100):
        raise ValueError("make3D: lower_surface_prob must be in [0, 100]")

    if use_field_mag:
        _require_param_keys(params, ("path_input_mag", "default_mag_value"), "make3D")
    if use_field_gravi:
        _require_param_keys(params, ("path_input_gravi", "default_gravi_value"), "make3D")

def make_polynomial_surface(nrows: int, ncols: int) -> np.ndarray:
    """
    Generate and transform a polynomial surface.

    This function creates a 2D polynomial surface, scales it to a specified range,
    applies augmentation transformations, and adds a random depth offset to the
    surface. The resulting modified surface is returned.

    Args:
        nrows (int): Number of rows in the output surface.
        ncols (int): Number of columns in the output surface.

    Returns:
        numpy.ndarray: A 2D numpy array representing the augmented polynomial surface.
    """

    # make a polynomial surface, and re-scale to a random depth range
    x, y, z = variables('x, y, z')
    c1, c2 = parameters('c1, c2')
    # Make a polynomial. Note the `as_expr` to make it symfit friendly.
    model_dict = {z: Poly({(2, 0): c1, (0, 2): c1, (1, 1): c2}, x, y).as_expr()}
    model = Model(model_dict)

    # Generate example data
    x_vec = np.linspace(0, ncols, num=ncols)
    y_vec = np.linspace(0, nrows, num=nrows)
    xdata, ydata = np.meshgrid(x_vec, y_vec)
    zdata = model(x=xdata, y=ydata, c1=1.0, c2=0.2).z

    # scale surface to min max
    zmin = 0
    zmax = 1000
    z_std = (zdata - np.min(zdata)) / (np.max(zdata) - np.min(zdata))
    zdata_scaled = z_std * (zmax - zmin) + zmin

    transform2D = A.Compose([
        A.HorizontalFlip(p=0.5),
        A.RandomRotate90(p=0.5),
    ])

    zdata_scaled_aug = transform2D(image=zdata_scaled)['image']

    random_depth = random.randrange(1200, 1900)
    zdata_scaled_aug += random_depth

    return zdata_scaled_aug


def get_albumentation(patch_shape: tuple[int, int] | None = None) -> A.Compose:
    """
    Create the 2D replayable augmentation pipeline.

    The returned pipeline applies flips, 90-degree rotations/transposition,
    and one non-linear deformation (elastic or grid distortion).

    Returns:
        A.Compose: Replay-capable Albumentations composition used for `make3D`.
    """
    transforms: list[A.BasicTransform] = [
        A.HorizontalFlip(p=0.5),
        A.VerticalFlip(p=0.5),
    ]

    is_square = True
    if patch_shape is not None:
        nrows, ncols = patch_shape
        is_square = nrows == ncols

    # RandomRotate90/Transpose can swap H/W for rectangular inputs.
    # Keep them only for square patches where H==W.
    if is_square:
        transforms.extend(
            [
                A.RandomRotate90(p=0.5),
                A.Transpose(p=0.5),
            ]
        )

    transforms.append(
        A.OneOf(
            [
                #A.ElasticTransform(p=0.75, alpha=120, sigma=120 * 0.05, alpha_affine=120 * 0.03),
                A.ElasticTransform(p=0.75, alpha=70.0, sigma=12.0, alpha_affine=7.0),
                A.GridDistortion(num_steps=9, distort_limit=[-0.3, 0.3], normalized=True, p=0.75),
                #A.OpticalDistortion(distort_limit=1, shift_limit=0.5, p=1),
            ],
            p=0.8,
        )
    )

    return A.ReplayCompose(transforms)

def get_volumentation(patch_size: tuple[int, int, int]) -> V.Compose:
    """
    Create the 3D augmentation pipeline.

    The pipeline applies elastic distortion, grid distortion, resize to `patch_size`,
    and flips on x/y axes.

    Args:
        patch_size (tuple[int, int, int]): Target output shape for the resized volume.

    Returns:
        V.Compose: Volumentations composition used for 3D deformation in `make3D`.
    """
    return V.Compose([
        #Rotate((-15, 15), (0, 0), (0, 0), p=0.5),
        #RandomCropFromBorders(crop_value=0.1, p=0.5),
        V.ElasticTransform((0.05, 0.45), interpolation=2, p=0.90),
        #BORDER_REPLICATE, BORDER_WRAP, BORDER_REFLECT_101 are other option for grid distortion
        V.GridDistortion(num_steps=10, distort_limit=0.35, border_mode=cv2.BORDER_REFLECT, p=0.9),
        V.Resize(patch_size, interpolation=1, resize_type=0, always_apply=True, p=1.0),
        V.Flip(0, p=0.5),
        V.Flip(1, p=0.5),
        #Flip(2, p=0.5),
        #RandomRotate90((1, 2), p=0.5),
    ], p=1.0)


def project_surface_to_3D(
        rock_array: np.ndarray,
        nrows: int,
        ncols: int,
        dz: float,
        maxz: float,
        padding: int,
        lower_surface_prob: int,
        fill_value: float = 0.0,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Projects a 2D geological surface represented in `rock_array` to a 3D space,
    assigning lithological values to the 3D array based on surface data and a
    randomized lower surface probability.

    This function initializes a 3D array with default values and populates it by
    mapping lithological types from the 2D surface. The extent of lithological
    values along the vertical (z-axis) direction is determined either by the
    scaled surface data or the full extent of the array, depending on the
    provided `lower_surface_prob`.

    Args:
        rock_array: A 2D numpy array representing the lithological composition
            of a geological surface. Unique values in this array correspond
            to different lithological types.
        nrows: Number of rows in the 2D surface.
        ncols: Number of columns in the 2D surface.
        dz: A float representing the vertical resolution of the 3D array.
            It defines the thickness of each layer along the z-axis.
        maxz: A float specifying the maximum depth or height along the z-axis
            for the 3D array.
        padding: An integer representing the number of additional layers to
            pad at the top and bottom of the 3D array.
        lower_surface_prob: An integer between 0 and 100 representing the
            probability that the lithological values in the 3D array extend
            only up to the base surface layer, defined by the scaled surface
            height.
        fill_value: Value assigned below a randomized lower surface. Geological
            volumes use the default/no-data lithofacies code (zero).

    Returns:
        tuple: A tuple containing:
            - three_d: A 3D numpy array of shape (nrows, ncols, z-dimension),
              where the z-dimension is defined by (maxz / dz) + 2 * padding.
              It contains the mapped lithological types based on the 2D input
              surface and the provided parameters.
            - zbase_map: A 2D integer array of shape (nrows, ncols) with the
              base layer depth index (in dz units) at each cell.
    """

    if rock_array.shape != (nrows, ncols):
        raise ValueError(
            f"project_surface_to_3D: rock_array shape {rock_array.shape} "
            f"does not match (nrows, ncols)=({nrows}, {ncols})"
        )

    nz = int(maxz / dz) + 2 * padding
    three_d = np.full((nrows, ncols, nz), fill_value, dtype=float)

    if lower_surface_prob <= 0:
        three_d[:] = rock_array[:, :, None]
        return three_d, np.full((nrows, ncols), nz, dtype=np.int32)

    rand_perc = random.randint(0, 100)

    if rand_perc >= lower_surface_prob:
        three_d[:] = rock_array[:, :, None]
        return three_d, np.full((nrows, ncols), nz, dtype=np.int32)

    zdata_scaled = make_polynomial_surface(nrows=nrows, ncols=ncols)

    zbase_map = np.floor(zdata_scaled / dz).astype(np.int32)
    zbase_map = np.clip(zbase_map, 0, nz)

    z_idx = np.arange(nz, dtype=np.int32)[None, None, :]
    fill_mask = z_idx < zbase_map[:, :, None]
    values = np.broadcast_to(rock_array[:, :, None], three_d.shape)
    three_d[fill_mask] = values[fill_mask]

    return three_d, zbase_map


def _count_defined_rock_units(rock_array: np.ndarray, default_code: int = 0) -> int:
    """Count unique modeled lithologies, excluding the default/no-data code."""
    return int(np.count_nonzero(np.unique(rock_array) != default_code))


def make3D(
        rock_array: np.ndarray,
        params: dict
) -> tuple[
    np.ndarray,
    np.ndarray | None,
    np.ndarray | None,
    np.ndarray | None,
    np.ndarray | None,
    dict | None,
    int,
]:
    """
    Generate a synthetic 3D geological volume from a 2D lithofacies map,
    with optional 2D/3D geometric deformation and optional measured-field deformation.

    This function takes a 2D surface lithology grid and projects it into
    depth to create a 3D categorical volume representing subsurface
    geology. The workflow optionally applies:

      - 2D geometric deformation (Albumentations) prior to depth projection
      - 3D volumetric deformation (Volumentations) after projection
      - deformation of measured magnetic/gravity data, projected consistently into 3D

    The resulting 3D volume is suitable for synthetic training data
    generation, forward geophysical modeling, or ML-based inversion.

    Parameters
    ----------
    rock_array : np.ndarray
        2D array representing surface lithofacies codes (typically integer-coded classes).

    params : dict
        Flat dictionary containing modeling, augmentation, and optional field parameters.
        Required keys:
        `dx`, `dy`, `dz`, `maxz`, `padding`, `min_num_rock_units`,
        `lower_surface_prob`, `apply_deform_2D`, `apply_deform_3D`,
        `minx`, `maxx`, `miny`, `maxy`.

        Additional required keys when magnetic/gravity usage is enabled:
        `path_input_mag`, `default_mag_value`, `path_input_gravi`, `default_gravi_value`.

    Behavior
    --------
    - Optionally loads and preprocesses measured field data, replacing invalid
      values with smoothed averages near survey edges.
    - Applies 2D deformation jointly to lithology and measured field data
      (if enabled), storing replay information for reproducibility.
    - Projects the deformed 2D surface into a 3D volume using
      `project_surface_to_3D`, with vertical padding.
    - Applies optional 3D volumetric deformation using a shared random seed
      to ensure consistent transformation of geology and measured field data.
    - Removes vertical padding before output.
    - Applies mild Gaussian smoothing to surface magnetic data to mitigate
      grid-distortion artifacts.

    Returns
    -------
    three_d : np.ndarray
        3D lithofacies volume of shape (ny, nx, nz), with vertical (z-axis) padding removed.

    field_mag_at_surface : np.ndarray or None
        2D magnetic field at the surface (z = 0) after deformation and
        smoothing, or None if field mag usage is disabled.
    field_gravi_at_surface : np.ndarray or None
        2D gravity field at the surface (z = 0) after deformation and
        smoothing, or None if field gravity usage is disabled.

    field_mag_valid_mask_at_surface, field_gravi_valid_mask_at_surface : np.ndarray or None
        Boolean masks registered with the corresponding surface fields. ``True``
        identifies real measured data; ``False`` identifies filled computational
        support that must be masked in final outputs.

    replay_2D : dict or None
        Albumentations replay dictionary describing the applied 2D
        deformation, or None if 2D deformation is disabled.

    seed_3d : int
        Random seed used for 3D volumetric deformation, enabling exact
        reproducibility.

    Raises
    ------
    InsufficientRockUnitsError
        If the number of unique non-default units in `rock_array` is less than
        `params["min_num_rock_units"]`.
    KeyError
        If required keys are missing from `params`.
    ValueError
        If input dimensions or parameter values are invalid.

    """

    # define parameters for extraction of rock types on grid
    dx = params['dx']  # grid spacing in meters
    dy = params['dy']
    dz = params['dz']  # in meters
    maxz = params['maxz']  # in meters
    padding = params['padding']  # vertical padding (above and below core volume) in number of samples
    min_num_rock_units = params['min_num_rock_units']
    lower_surface_prob = params['lower_surface_prob']
    apply_deform_2D = params['apply_deform_2D']
    apply_deform_3D = params['apply_deform_3D']

    minx = params["minx"]
    maxx = params["maxx"]
    miny = params["miny"]
    maxy = params["maxy"]

    nrows = int(params["ny"]) if "ny" in params else int((maxy - miny) / dy)
    ncols = int(params["nx"]) if "nx" in params else int((maxx - minx) / dx)
    if nrows <= 0 or ncols <= 0:
        raise ValueError(f"make3D: computed invalid grid dimensions nrows={nrows}, ncols={ncols}")

    use_field_mag = use_and_plot_field_mag_enabled(params)
    use_field_gravi = use_and_plot_field_gravi_enabled(params)
    _validate_make3d_inputs(rock_array, params, use_field_mag, use_field_gravi)

    default_code = constants.lf10_to_number["default"]
    num_units = _count_defined_rock_units(rock_array, default_code)
    if num_units < min_num_rock_units:
        raise InsufficientRockUnitsError(
            f"make3D: found {num_units} non-default rock units, minimum required is {min_num_rock_units}"
        )
    else:
        field_mag_2d = None
        field_gravi_2d = None
        field_mag_valid_mask_2d = None
        field_gravi_valid_mask_2d = None
        if use_field_mag:
            if params.get("fieldmag_use_fallback_zero", False):
                field_mag_2d = np.zeros((nrows, ncols), dtype=np.float32)
                field_mag_valid_mask_2d = np.zeros((nrows, ncols), dtype=bool)
            else:
                field_mag_2d, field_mag_valid_mask_2d = gridutil.GetFieldDataWithMask(
                    params,
                    params['path_input_mag'],
                    params['default_mag_value'],
                    field_kind="magnetic",
                )
                field_mag_2d = _fill_invalid_field_values(field_mag_2d, field_mag_valid_mask_2d)
        if use_field_gravi:
            if params.get("fieldgravi_use_fallback_zero", False):
                field_gravi_2d = np.zeros((nrows, ncols), dtype=np.float32)
                field_gravi_valid_mask_2d = np.zeros((nrows, ncols), dtype=bool)
            else:
                field_gravi_2d, field_gravi_valid_mask_2d = gridutil.GetFieldDataWithMask(
                    params,
                    params['path_input_gravi'],
                    params['default_gravi_value'],
                    field_kind="gravity",
                )
                field_gravi_2d = _fill_invalid_field_values(field_gravi_2d, field_gravi_valid_mask_2d)

        if apply_deform_2D :
            aug2D = get_albumentation((nrows, ncols))
            data = {'image': rock_array, 'mask': rock_array}
            aug_data2D = aug2D(**data)
            rock_array = aug_data2D['mask']

            # Save the transform parameters in dict
            replay_2D = aug_data2D['replay']
            if use_field_mag:
                field_mag_2d, field_mag_valid_mask_2d = _replay_2d_field_and_mask(
                    replay_2D, field_mag_2d, field_mag_valid_mask_2d
                )
            if use_field_gravi:
                field_gravi_2d, field_gravi_valid_mask_2d = _replay_2d_field_and_mask(
                    replay_2D, field_gravi_2d, field_gravi_valid_mask_2d
                )

        else:
            replay_2D = None

        three_d, _ = project_surface_to_3D(
            rock_array=rock_array,
            nrows=nrows,
            ncols=ncols,
            dz=dz,
            maxz=maxz,
            padding=padding,
            lower_surface_prob=lower_surface_prob,
            fill_value=default_code,
        )
        field_mag_3d = None
        field_gravi_3d = None
        field_mag_valid_mask_3d = None
        field_gravi_valid_mask_3d = None
        if use_field_mag:
            field_mag_3d, _ = project_surface_to_3D(
                rock_array=field_mag_2d, nrows=nrows, ncols=ncols, dz=dz, maxz=maxz, padding=padding, lower_surface_prob=0
            )
            field_mag_valid_mask_3d = np.broadcast_to(
                field_mag_valid_mask_2d[:, :, None], field_mag_3d.shape
            ).copy()
        if use_field_gravi:
            field_gravi_3d, _ = project_surface_to_3D(
                rock_array=field_gravi_2d, nrows=nrows, ncols=ncols, dz=dz, maxz=maxz, padding=padding, lower_surface_prob=0
            )
            field_gravi_valid_mask_3d = np.broadcast_to(
                field_gravi_valid_mask_2d[:, :, None], field_gravi_3d.shape
            ).copy()

        # This independently derived seed keeps the geology deformation stable
        # when optional measured-field inputs are enabled or disabled. The exact
        # seed is returned and stored in the NPZ for Volumentations replay.
        seed_3d = derive_child_seed(params, "volumentations_3d")
        if apply_deform_3D :
            with _temporary_global_rng(seed_3d):
                aug3D = get_volumentation(np.shape(three_d))
                aug_data3D = aug3D(image=three_d, mask=three_d)
                three_d = aug_data3D['mask']

            if use_field_mag:
                with _temporary_global_rng(seed_3d):
                    aug3D = get_volumentation(np.shape(field_mag_3d))
                    transformed = aug3D(
                        image=field_mag_3d,
                        mask=field_mag_valid_mask_3d.astype(np.uint8),
                    )
                    field_mag_3d = transformed['image']
                    field_mag_valid_mask_3d = np.asarray(transformed['mask']) > 0
            if use_field_gravi:
                with _temporary_global_rng(seed_3d):
                    aug3D = get_volumentation(np.shape(field_gravi_3d))
                    transformed = aug3D(
                        image=field_gravi_3d,
                        mask=field_gravi_valid_mask_3d.astype(np.uint8),
                    )
                    field_gravi_3d = transformed['image']
                    field_gravi_valid_mask_3d = np.asarray(transformed['mask']) > 0

        vertical_core = slice(padding, -padding) if padding > 0 else slice(None)
        if use_field_mag:
            field_mag_3d = field_mag_3d[:, :, vertical_core]
            field_mag_valid_mask_3d = field_mag_valid_mask_3d[:, :, vertical_core]
            field_mag_at_surface = field_mag_3d[:, :, 0]
            field_mag_valid_mask_at_surface = field_mag_valid_mask_3d[:, :, 0].astype(bool)
            # distortion grid shows up on Bzz. This mitigates that artifact and smooth fine details which are enhanced
            # with the application of a Sobel filter for mag fusing.
            # sigma=.6 helps without affecting too much the fine details.
            # TODO: apply when GridDistortion is applied. Easy with Albumentation (ReplayCompose) but need to find a way for Volumentation.
            # In any case, the application of a Guaasian filter helps attenuate super sharp edges that are non-realistio on the TMI
            field_mag_at_surface = gaussian_filter(field_mag_at_surface, sigma=0.6)
        else:
            field_mag_at_surface = None
            field_mag_valid_mask_at_surface = None

        if use_field_gravi:
            field_gravi_3d = field_gravi_3d[:, :, vertical_core]
            field_gravi_valid_mask_3d = field_gravi_valid_mask_3d[:, :, vertical_core]
            field_gravi_at_surface = gaussian_filter(field_gravi_3d[:, :, 0], sigma=0.6)
            field_gravi_valid_mask_at_surface = field_gravi_valid_mask_3d[:, :, 0].astype(bool)
        else:
            field_gravi_at_surface = None
            field_gravi_valid_mask_at_surface = None

    vertical_core = slice(padding, -padding) if padding > 0 else slice(None)
    return (
        three_d[:, :, vertical_core],
        field_mag_at_surface,
        field_gravi_at_surface,
        field_mag_valid_mask_at_surface,
        field_gravi_valid_mask_at_surface,
        replay_2D,
        seed_3d,
    )


