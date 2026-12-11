"""Compare integer port arithmetic with Pillow, including identity and downsampling."""

import pytest

from applications.camera_pv.esp32_bilinear import coefficients, reference_resize


@pytest.mark.parametrize(
    "shape",
    [(1, 1), (2, 3), (17, 33), (96, 96), (53, 96), (96, 51), (120, 144), (41, 211), (240, 320)],
)
def test_integer_port_matches_independent_pillow_resize(shape):
    np = pytest.importorskip("numpy")
    Image = pytest.importorskip("PIL.Image")
    pixels = np.random.default_rng(7).integers(0, 256, (*shape, 3), dtype=np.uint8)
    pixels[: shape[0] // 3, : shape[1] // 2] = 0
    expected = np.asarray(Image.fromarray(pixels).resize((96, 96), Image.Resampling.BILINEAR))
    np.testing.assert_array_equal(reference_resize(pixels), expected)


def test_coefficient_bounds_and_refusal():
    for length in (1, 17, 96, 320):
        assert all(
            0 <= start < length and start + len(w) <= length and all(v >= 0 for v in w)
            for start, w in coefficients(length)
        )
    with pytest.raises(ValueError):
        coefficients(0)
