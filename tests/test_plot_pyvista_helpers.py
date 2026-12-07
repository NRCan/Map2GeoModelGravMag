import numpy as np

from Plotting.plot import _greatest_depth_slice_z


def test_greatest_depth_slice_z_returns_deepest_cell_center():
    """Verify the helper reports the deepest cell-center depth in the volume."""
    three_d_lf10 = np.zeros((4, 5, 6), dtype=np.float32)

    deepest_z = _greatest_depth_slice_z(three_d_lf10, dz=50.0)

    assert deepest_z == -275.0
