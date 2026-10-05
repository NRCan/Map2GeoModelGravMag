import random

import numpy as np

from Util.random_utils import configure_random_seed, derive_child_seed


def test_configure_random_seed_records_and_replays_exact_seed() -> None:
    params = {"set_random_seed": 1, "random_seed": 9876}

    configure_random_seed(params)
    first = (random.random(), np.random.random())
    configure_random_seed(params)
    second = (random.random(), np.random.random())

    assert params["effective_random_seed"] == 9876
    assert first == second


def test_child_seed_is_stable_and_namespaced() -> None:
    params = {"effective_random_seed": 1234}

    seed_3d = derive_child_seed(params, "volumentations_3d")

    assert seed_3d == derive_child_seed(params, "volumentations_3d")
    assert seed_3d != derive_child_seed(params, "another_stream")
