"""PixelLab grayscale acceptance tests. Run from the project root."""
from pathlib import Path

import cv2
import numpy as np
import pytest

from transform.grayscale import GrayScale


METHODS = ['AvgGray', 'LightGray', 'WeightedGray']


@pytest.fixture
def gray():
    return GrayScale()


@pytest.fixture
def write_image(tmp_path):
    def write(array, name='input.png'):
        path = tmp_path / name
        assert cv2.imwrite(str(path), array), 'Could not create test image'
        return path
    return write


# Expected results use truncation for Average/Lightness and rounding for Weighted.
@pytest.mark.parametrize('bgr,expected', [
    ((0, 0, 0), (0, 0, 0)),
    ((255, 255, 255), (255, 255, 255)),
    ((255, 0, 0), (85, 127, 29)),
    ((0, 255, 0), (85, 127, 150)),
    ((0, 0, 255), (85, 127, 76)),
    ((200, 150, 100), (150, 150, 141)),
    ((40, 200, 60), (100, 120, 140)),
    ((255, 255, 0), (170, 127, 179)),
    ((100, 100, 100), (100, 100, 100)),
    ((0, 0, 2), (0, 1, 1)),
])
@pytest.mark.parametrize('method', METHODS)
def test_pixel_values(gray, write_image, method, bgr, expected):
    image = np.full((3, 5, 3), bgr, dtype=np.uint8)
    result = getattr(gray, method)(write_image(image))
    assert isinstance(result, np.ndarray)
    np.testing.assert_array_equal(result, np.full((3, 5), expected[METHODS.index(method)], dtype=np.uint8))


@pytest.mark.parametrize('method,expected', [
    ('AvgGray', [[150, 100, 255], [0, 85, 60]]),
    ('LightGray', [[150, 120, 255], [0, 127, 60]]),
    ('WeightedGray', [[141, 140, 255], [0, 150, 66]]),
])
def test_nonuniform_image(gray, write_image, method, expected):
    image = np.array([[[200,150,100], [40,200,60], [255,255,255]],
                      [[0,0,0], [0,255,0], [30,60,90]]], dtype=np.uint8)
    result = getattr(gray, method)(write_image(image))
    np.testing.assert_array_equal(result, np.array(expected, dtype=np.uint8))


@pytest.mark.parametrize('method', METHODS)
def test_output_shape(gray, write_image, method):
    result = getattr(gray, method)(write_image(np.zeros((4, 7, 3), dtype=np.uint8)))
    assert result.ndim == 2
    assert result.shape == (4, 7)


@pytest.mark.parametrize('method', METHODS)
def test_output_dtype(gray, write_image, method):
    result = getattr(gray, method)(write_image(np.zeros((2, 3, 3), dtype=np.uint8)))
    assert result.dtype == np.uint8


@pytest.mark.parametrize('method', METHODS)
def test_grayscale_input_rejected(gray, write_image, method):
    path = write_image(np.zeros((4, 7), dtype=np.uint8))
    with pytest.raises(ValueError):
        getattr(gray, method)(path)


@pytest.mark.parametrize('method', METHODS)
def test_bgra_input_rejected(gray, write_image, method):
    path = write_image(np.zeros((4, 7, 4), dtype=np.uint8))
    with pytest.raises(ValueError):
        getattr(gray, method)(path)


@pytest.mark.parametrize('method', METHODS)
def test_missing_file(gray, tmp_path, method):
    with pytest.raises(FileNotFoundError):
        getattr(gray, method)(tmp_path / 'missing.png')


@pytest.mark.parametrize('method', METHODS)
def test_invalid_path_type(gray, method):
    with pytest.raises(TypeError):
        getattr(gray, method)('input.png')


@pytest.mark.parametrize('method', METHODS)
def test_unsupported_extension(gray, tmp_path, method):
    path = tmp_path / 'image.txt'
    path.write_text('not an image')
    with pytest.raises(ValueError):
        getattr(gray, method)(path)


@pytest.mark.parametrize('method', METHODS)
def test_corrupted_image(gray, tmp_path, method):
    path = tmp_path / 'broken.png'
    path.write_bytes(b'not an image')
    with pytest.raises(OSError):
        getattr(gray, method)(path)


@pytest.mark.parametrize('method', METHODS)
def test_16bit_input_rejected(gray, write_image, method):
    path = write_image(np.full((3, 4, 3), 1000, dtype=np.uint16))
    with pytest.raises(ValueError):
        getattr(gray, method)(path)


@pytest.mark.parametrize('method', METHODS)
def test_repeated_calls_use_current_image(gray, write_image, method):
    first = write_image(np.zeros((2, 3, 3), dtype=np.uint8), 'black.png')
    second = write_image(np.full((4, 5, 3), 255, dtype=np.uint8), 'white.png')
    a = getattr(gray, method)(first)
    b = getattr(gray, method)(second)
    np.testing.assert_array_equal(a, np.zeros((2, 3), dtype=np.uint8))
    np.testing.assert_array_equal(b, np.full((4, 5), 255, dtype=np.uint8))


@pytest.mark.parametrize('method', METHODS)
def test_original_file_unchanged(gray, write_image, method):
    image = np.array([[[200,150,100], [255,255,255]]], dtype=np.uint8)
    path = write_image(image)
    before = path.read_bytes()
    getattr(gray, method)(path)
    assert path.read_bytes() == before
    np.testing.assert_array_equal(cv2.imread(str(path), cv2.IMREAD_UNCHANGED), image)


@pytest.mark.parametrize('method', METHODS)
def test_source_array_unchanged(gray, write_image, method, monkeypatch):
    # Observe the exact array returned by the current image loader.
    from utility.image_io import ValidationHelper
    source = np.array([[[200,150,100], [255,255,255]]], dtype=np.uint8)
    before = source.copy()
    def fake_load(self, image_path):
        return source
    monkeypatch.setattr(ValidationHelper, 'load_image', fake_load)
    result = getattr(gray, method)(Path('unused.png'))
    np.testing.assert_array_equal(source, before)
    assert not np.shares_memory(result, source)


def test_switching_algorithms_uses_current_image(gray, write_image):
    first = write_image(np.zeros((2, 3, 3), dtype=np.uint8), 'black.png')
    second = write_image(np.full((4, 5, 3), (200,150,100), dtype=np.uint8), 'color.png')
    gray.AvgGray(first)
    np.testing.assert_array_equal(gray.WeightedGray(second), np.full((4, 5), 141, dtype=np.uint8))
    np.testing.assert_array_equal(gray.LightGray(first), np.zeros((2, 3), dtype=np.uint8))
