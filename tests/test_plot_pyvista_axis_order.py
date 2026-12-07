import numpy as np

from Plotting.plot import _volume_to_pyvista_xyz


def test_volume_to_pyvista_xyz_swaps_xy_and_reverses_depth_axis():
    """Northing stays south-to-north while Z becomes positive-up geology order."""
    volume = np.arange(2 * 3 * 4, dtype=np.float32).reshape((2, 3, 4))

    converted = _volume_to_pyvista_xyz(volume)

    assert converted.shape == (3, 2, 4)
    assert np.array_equal(converted[:, :, 0], volume[:, :, -1].T)
    assert np.array_equal(converted[:, :, -1], volume[:, :, 0].T)
