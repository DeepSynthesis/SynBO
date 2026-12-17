import numpy as np
import pytest

from synbo.initialize import Initializer


def test_initializers_return_unique_conditions_even_when_nearest_neighbors_collide():
    initializer = Initializer(
        numerical_data=np.array([[0.0], [0.0], [1.0], [2.0]]),
        name_data=np.array([["a"], ["b"], ["c"], ["d"]], dtype=object),
        random_seed=7,
        progress_level=0,
    )

    selected = initializer.sampling(method="sobol", batch_size=3)

    assert selected.shape == (3, 1)
    assert len(set(selected.ravel())) == 3


def test_initializer_rejects_batches_larger_than_the_reaction_space():
    initializer = Initializer(
        numerical_data=np.array([[0.0], [1.0]]),
        name_data=np.array([["a"], ["b"]], dtype=object),
        progress_level=0,
    )

    with pytest.raises(ValueError, match="batch_size"):
        initializer.sampling(batch_size=3)
