"""Crop and organize modeled volumes, fields, derivatives, and masks."""

import numpy as np


def _resolve_padding_samples(params: dict) -> tuple[int, int]:
    """Resolve horizontal crop padding in samples for x and y axes."""
    if "hpadding_x_samples" in params and "hpadding_y_samples" in params:
        return int(params["hpadding_x_samples"]), int(params["hpadding_y_samples"])

    hpadding = float(params["hpadding"])
    dx = float(params["dx"])
    dy = float(params.get("dy", params["dx"]))
    return int(round(hpadding / dx)), int(round(hpadding / dy))


def crop_modeling_outputs(
    *,
    params: dict,
    three_d_lf10: np.ndarray,
    density: np.ndarray | None,
    magsus: np.ndarray | None,
    ztop: float,
    dz: float,
    simgrav_tilt: np.ndarray | None,
    simmag_tilt: np.ndarray | None,
    simgravfields: np.ndarray,
    simmagfields: np.ndarray,
    fieldmag=None,
    field_bzz=None,
    fieldmag_tilt=None,
    fieldgravi=None,
    field_gzz=None,
    fieldgravi_tilt=None,
    fieldmag_valid_mask=None,
    fieldgravi_valid_mask=None,
):
    """
    Crop modeled and optional measured outputs to remove horizontal padding.

    Parameters
    ----------
    params : dict
        Must contain `hpadding` and `dx`.
    three_d_lf10, density, magsus : np.ndarray
        3D modeled arrays.
    ztop : float
        Top depth to discard from modeled 3D arrays (in the same units as `dz`).
    dz : float
        Vertical sampling of modeled 3D arrays.
    simgrav_tilt, simmag_tilt : np.ndarray
        2D modeled tilt maps.
    simgravfields, simmagfields : np.ndarray
        3D stacks of modeled 2D field components `(n_components, ny, nx)`.
    fieldmag, field_bzz, fieldmag_tilt, fieldgravi, field_gzz, fieldgravi_tilt : np.ndarray | None
        Optional measured field products to crop the same way.
    fieldmag_valid_mask, fieldgravi_valid_mask : np.ndarray | None
        Optional boolean measured-data masks to crop with the field products.

    Returns
    -------
    dict
        Dictionary containing crop slice metadata and all cropped arrays.
    """
    pad_x, pad_y = _resolve_padding_samples(params)
    crop_slice_x = slice(None) if pad_x == 0 else slice(pad_x, -pad_x)
    crop_slice_y = slice(None) if pad_y == 0 else slice(pad_y, -pad_y)
    depth = int(ztop / dz)

    fields_3d = {"three_d_lf10": (three_d_lf10, depth), "density": (density, depth), "magsus": (magsus, depth)}
    cropped_3d = {}
    for key, (field, depth_idx) in fields_3d.items():
        if field is None:
            cropped_3d[key] = None
        else:
            cropped_3d[key] = field[crop_slice_y, crop_slice_x, depth_idx:]

    fields_2d = {"simgrav_tilt": simgrav_tilt, "simmag_tilt": simmag_tilt}
    cropped_2d = {}
    for key, field in fields_2d.items():
        if field is None:
            cropped_2d[key] = None
        else:
            cropped_2d[key] = field[crop_slice_y, crop_slice_x]

    cropped_gravfields = simgravfields[:, crop_slice_y, crop_slice_x]
    cropped_magfields = simmagfields[:, crop_slice_y, crop_slice_x]

    if fieldmag is not None:
        fieldmag = fieldmag[crop_slice_y, crop_slice_x]
    if field_bzz is not None:
        field_bzz = field_bzz[crop_slice_y, crop_slice_x]
    if fieldmag_tilt is not None:
        fieldmag_tilt = fieldmag_tilt[crop_slice_y, crop_slice_x]

    if fieldgravi is not None:
        fieldgravi = fieldgravi[crop_slice_y, crop_slice_x]
    if field_gzz is not None:
        field_gzz = field_gzz[crop_slice_y, crop_slice_x]
    if fieldgravi_tilt is not None:
        fieldgravi_tilt = fieldgravi_tilt[crop_slice_y, crop_slice_x]
    if fieldmag_valid_mask is not None:
        fieldmag_valid_mask = np.asarray(fieldmag_valid_mask, dtype=bool)[crop_slice_y, crop_slice_x]
    if fieldgravi_valid_mask is not None:
        fieldgravi_valid_mask = np.asarray(fieldgravi_valid_mask, dtype=bool)[crop_slice_y, crop_slice_x]

    return {
        "crop_slice_x": crop_slice_x,
        "crop_slice_y": crop_slice_y,
        "pad_x": pad_x,
        "pad_y": pad_y,
        "cropped_3d": cropped_3d,
        "cropped_2d": cropped_2d,
        "cropped_gravfields": cropped_gravfields,
        "cropped_magfields": cropped_magfields,
        "fieldmag": fieldmag,
        "field_bzz": field_bzz,
        "fieldmag_tilt": fieldmag_tilt,
        "fieldgravi": fieldgravi,
        "field_gzz": field_gzz,
        "fieldgravi_tilt": fieldgravi_tilt,
        "fieldmag_valid_mask": fieldmag_valid_mask,
        "fieldgravi_valid_mask": fieldgravi_valid_mask,
    }
