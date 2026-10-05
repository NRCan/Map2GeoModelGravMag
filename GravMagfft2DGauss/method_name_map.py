"""Display names for supported gravity and magnetic modeling method IDs."""

MAG_METHOD_NAMES = {
    1: "magnetic_TMI_prism_GaussFFT",
    2: "magnetic_TMI_prism_GP1975_GaussFFT",
    3: "magnetic_Bx_prism_GaussFFT",
    4: "magnetic_By_prism_GaussFFT",
    5: "magnetic_Bz_prism_GaussFFT",
    6: "magnetic_Bxx_prism_GaussFFT",
    7: "magnetic_Bxy_prism_GaussFFT",
    8: "magnetic_Bxz_prism_GaussFFT",
    9: "magnetic_Byy_prism_GaussFFT",
    10: "magnetic_Byz_prism_GaussFFT",
    11: "magnetic_Bzz_prism_GaussFFT",
}

GRAV_METHOD_NAMES = {
    1: "gravity_Gz_prism_GaussFFT",
    2: "gravity_Gx_prism_GaussFFT",
    3: "gravity_Gy_prism_GaussFFT",
    4: "gravity_Gxx_prism_GaussFFT",
    5: "gravity_Gxy_prism_GaussFFT",
    6: "gravity_Gxz_prism_GaussFFT",
    7: "gravity_Gyy_prism_GaussFFT",
    8: "gravity_Gyz_prism_GaussFFT",
    9: "gravity_Gzz_prism_GaussFFT",
}

MAG_PUBLIC_TO_INTERNAL = {
    1: 2,
    2: 4,
    3: 5,
    4: 6,
    5: 7,
    6: 8,
    7: 9,
    8: 10,
    9: 11,
    10: 12,
    11: 13,
}

GRAV_PUBLIC_TO_INTERNAL = {
    1: 2,
    2: 3,
    3: 4,
    4: 5,
    5: 6,
    6: 7,
    7: 8,
    8: 9,
    9: 10,
}

MAG_BASE_FIELD_METHOD_ID = 1
GRAV_BASE_FIELD_METHOD_ID = 1
MAG_VERTICAL_DERIVATIVE_METHOD_ID = 11
GRAV_VERTICAL_DERIVATIVE_METHOD_ID = 9

SUPPORTED_MAG_METHOD_IDS = frozenset(MAG_METHOD_NAMES)
SUPPORTED_GRAV_METHOD_IDS = frozenset(GRAV_METHOD_NAMES)
