
import math

import numpy as np
import pytest

import cotorch

ATOL = 1e-6
RTOL = 1e-5

KERNELS = pytest.mark.parametrize(
    "kernel",
    list(cotorch.Kernel.__members__.values()),
    ids=list(cotorch.Kernel.__members__),
)


def random_matrix(rows, cols, seed):
    rng = np.random.default_rng(seed)
    return rng.random((rows, cols), dtype=np.float32).tolist()


def assert_matrices_equal(actual, expected):
    assert len(actual) == len(expected), "Row count mismatch"

    for i, (actual_row, expected_row) in enumerate(zip(actual, expected)):
        assert len(actual_row) == len(expected_row), f"Column count mismatch in row {i}"

        for j, (a, e) in enumerate(zip(actual_row, expected_row)):
            assert not (math.isnan(a) or math.isnan(e)), f"NaN at ({i}, {j})"

            if math.isinf(a) or math.isinf(e):
                assert a == e, f"Infinity mismatch at ({i}, {j})"
            else:
                assert abs(a - e) <= ATOL + RTOL * abs(e), (
                    f"Mismatch at ({i}, {j}): actual={a}, expected={e}"
                )


@pytest.mark.parametrize(
    ("a", "b"),
    [
        pytest.param(
            [[1, 1, 1], [1, 1, 1]],
            [[1, 1, 1, 1]] * 3,
            id="2x3-by-3x4",
            ),
        pytest.param(
            [[1, 1, 1]],
            [[1], [1], [1]],
            id="1x3-by-3x1",
        ),
        pytest.param(
            [[1], [1], [1]],
            [[1, 1]],
            id="3x1-by-1x2",
        ),
        pytest.param(
            [[1, 2, 3], [4, 5, 6]],
            [[7, 8], [9, 10], [11, 12]],
            id="ordinary",
        ),
        pytest.param(
            [[1.5, -2], [3, 4.25]],
            [[1, 0], [0, 1]],
            id="right-identity",
        ),
        pytest.param(
            [[1, 0], [0, 1]],
            [[1.5, -2], [3, 4.25]],
            id="left-identity",
        ),
        pytest.param(
            [[1.5, -2], [3, 4.25]],
            [[0, 0], [0, 0]],
            id="zero",
        ),
        pytest.param(
            [[0.1, 0.2]],
            [[0.3], [0.4]],
            id="fractional",
        ),
        # Larger than the default block size (64), so tiling and the
        # partial edge tiles are exercised.
        pytest.param(
            random_matrix(65, 65, seed=1),
            random_matrix(65, 65, seed=2),
            id="65x65-by-65x65",
        ),
        pytest.param(
            random_matrix(129, 129, seed=3),
            random_matrix(129, 129, seed=4),
            id="129x129-by-129x129",
        ),
        pytest.param(
            random_matrix(65, 129, seed=5),
            random_matrix(129, 7, seed=6),
            id="65x129-by-129x7",
        ),
    ],
)
@KERNELS
def test_matmul_matches_numpy(a, b, kernel):
    actual, _ = cotorch.benchmark_matmul(a, b, kernel)

    expected = (
            np.asarray(a, dtype=np.float32)
            @ np.asarray(b, dtype=np.float32)
    ).tolist()

    assert_matrices_equal(actual, expected)


@KERNELS
def test_known_result(kernel):
    a = [[1, 2, 3], [4, 5, 6]]
    b = [[7, 8], [9, 10], [11, 12]]

    assert_matrices_equal(
        cotorch.benchmark_matmul(a, b, kernel)[0],
        [[58, 64], [139, 154]],
    )


@pytest.mark.parametrize(
    ("a", "b"),
    [
        pytest.param(
            [[1, 2, 3], [4, 5, 6]],
            [[1, 2], [3, 4]],
            id="incompatible-dimensions",
        ),
        pytest.param(
            [[1, 2, 3], [4, 5, 6]],
            [[1, 2, 3], [4, 5, 6]],
            id="same-incompatible-shapes",
        ),
        pytest.param([], [[1, 2], [3, 4]], id="empty-left"),
        pytest.param([[1, 2], [3, 4]], [], id="empty-right"),
        pytest.param([[]], [[1, 2], [3, 4]], id="no-columns-left"),
        pytest.param([[1, 2], [3, 4]], [[]], id="no-columns-right"),
        pytest.param([], [], id="both-empty"),
        pytest.param(
            [[1, 2], [3]],
            [[1, 2], [3, 4]],
            id="irregular-left",
        ),
        pytest.param(
            [[1, 2], [3, 4]],
            [[1, 2], [3]],
            id="irregular-right",
        ),
        pytest.param(
            [[1, 2], [3, 4], [5, 6, 7]],
            [[1, 2], [3, 4]],
            id="longer-row-left",
        ),
        pytest.param(
            [[1, 2], [3, 4]],
            [[1, 2], [3, 4], [5, 6, 7]],
            id="longer-row-right",
        ),
    ],
)
def test_invalid_inputs(a, b):
    with pytest.raises(ValueError):
        cotorch.matmul(a, b)
