"""Acceptance tests for PixelLab's midpoint-based contrast transformation."""
from pathlib import Path

import cv2
import numpy as np
import pytest

from transform.contrast import ImgContrast
from utility.image_io import ValidationHelper


@pytest.fixture
def contrast():
    return ImgContrast()


def save_png(tmp_path, image, name='image.png'):
    path = tmp_path / name
    assert cv2.imwrite(str(path), image)
    return path


@pytest.mark.parametrize('pixel,alpha,expected', [
    (0, 0, 128), (255, 0, 128), (0, 1, 0), (255, 1, 255),
    (50, 2, 0), (100, 2, 72), (128, 2, 128), (150, 2, 172),
    (200, 2, 255), (100, .5, 114), (200, .5, 164),
    (0, .5, 64), (255, .5, 191), (127, .5, 127),
    (129, .5, 128), (100, 3, 44), (150, 3, 194),
    (0, 3, 0), (255, 3, 255), (128, 0, 128),
])
def test_pixel_accuracy(contrast, tmp_path, pixel, alpha, expected):
    image = np.full((3, 4), pixel, dtype=np.uint8)
    result = contrast.adjust_contrast(save_png(tmp_path, image), alpha)
    np.testing.assert_array_equal(result, np.full_like(image, expected))
    assert result.dtype == np.uint8


@pytest.mark.parametrize('alpha', [0, .25, .5, 1, 1.5, 2, 3])
def test_all_intensities(contrast, tmp_path, alpha):
    image = np.arange(256, dtype=np.uint8).reshape(16, 16)
    # Independent scalar reference; these binary-exact factors avoid
    # float32 versus float64 boundary discrepancies.
    expected = np.array([int(max(0, min(255, alpha * (int(p)-128)+128)))
                         for p in image.flat], dtype=np.uint8).reshape(image.shape)
    result = contrast.adjust_contrast(save_png(tmp_path, image), alpha)
    np.testing.assert_array_equal(result, expected)
    assert result.shape == image.shape
    assert result.dtype == np.uint8


@pytest.mark.parametrize('alpha', [0, .5, 2])
def test_bgr(contrast, tmp_path, alpha):
    image = np.array([[[0, 50, 255], [100, 128, 200]],
                      [[150, 20, 220], [255, 0, 128]]], dtype=np.uint8)
    expected = np.array([int(max(0, min(255, alpha*(int(p)-128)+128)))
                         for p in image.flat], dtype=np.uint8).reshape(image.shape)
    result = contrast.adjust_contrast(save_png(tmp_path, image), alpha)
    np.testing.assert_array_equal(result, expected)
    assert result.shape == image.shape
    assert result.dtype == np.uint8


@pytest.mark.parametrize('alpha', [True, False, '2', None, [], 1+0j, np.int32(1), np.float32(1)])
def test_invalid_alpha_type(contrast, tmp_path, alpha):
    path = save_png(tmp_path, np.zeros((2, 2), dtype=np.uint8))
    with pytest.raises(TypeError):
        contrast.adjust_contrast(path, alpha)


@pytest.mark.parametrize('alpha', [-1, -.01, 3.01, 4, float('nan'), float('inf'), float('-inf')])
def test_invalid_alpha_value(contrast, tmp_path, alpha):
    path = save_png(tmp_path, np.zeros((2, 2), dtype=np.uint8))
    with pytest.raises(ValueError):
        contrast.adjust_contrast(path, alpha)


@pytest.mark.parametrize('shape', [(4,), (2, 2, 0), (2, 2, 2), (2, 2, 5), (2, 2, 3, 1)])
def test_unsupported_layout(contrast, monkeypatch, shape):
    image = np.zeros(shape, dtype=np.uint8)
    monkeypatch.setattr(ValidationHelper, 'load_image', lambda self, path: image)
    with pytest.raises(ValueError):
        contrast.adjust_contrast(Path('mock.png'), 2)


def test_bgra_rejected(contrast, tmp_path):
    path = save_png(tmp_path, np.zeros((2, 2, 4), dtype=np.uint8))
    with pytest.raises(ValueError):
        contrast.adjust_contrast(path, 2)


def test_single_channel_3d(contrast, monkeypatch):
    image = np.array([[[50], [200]]], dtype=np.uint8)
    monkeypatch.setattr(ValidationHelper, 'load_image', lambda self, path: image)
    result = contrast.adjust_contrast(Path('mock.png'), 2)
    np.testing.assert_array_equal(result, np.array([[[0], [255]]], dtype=np.uint8))
    assert result.dtype == np.uint8


def test_invalid_loaded_object(contrast, monkeypatch):
    monkeypatch.setattr(ValidationHelper, 'load_image', lambda self, path: None)
    with pytest.raises(TypeError):
        contrast.adjust_contrast(Path('mock.png'), 1)


def test_original_array_preserved(contrast, monkeypatch):
    image = np.array([[50, 200]], dtype=np.uint8)
    original = image.copy()
    monkeypatch.setattr(ValidationHelper, 'load_image', lambda self, path: image)
    result = contrast.adjust_contrast(Path('mock.png'), 2)
    np.testing.assert_array_equal(image, original)
    assert not np.shares_memory(result, image)


def test_original_file_preserved(contrast, tmp_path):
    path = save_png(tmp_path, np.array([[50, 200]], dtype=np.uint8))
    original = path.read_bytes()
    contrast.adjust_contrast(path, 2)
    assert path.read_bytes() == original


def test_repeated_calls(contrast, tmp_path):
    first = save_png(tmp_path, np.full((2, 2), 50, dtype=np.uint8), 'first.png')
    second = save_png(tmp_path, np.full((3, 4), 200, dtype=np.uint8), 'second.png')
    np.testing.assert_array_equal(contrast.adjust_contrast(first, 2), np.zeros((2, 2), dtype=np.uint8))
    np.testing.assert_array_equal(contrast.adjust_contrast(second, 2), np.full((3, 4), 255, dtype=np.uint8))


def test_missing_file(contrast, tmp_path):
    with pytest.raises(FileNotFoundError):
        contrast.adjust_contrast(tmp_path / 'missing.png', 1)


def test_invalid_path_type(contrast):
    with pytest.raises(TypeError):
        contrast.adjust_contrast('image.png', 1)


def test_unsupported_extension(contrast, tmp_path):
    path = tmp_path / 'image.txt'
    path.write_text('not an image')
    with pytest.raises(ValueError):
        contrast.adjust_contrast(path, 1)


def test_corrupted_file(contrast, tmp_path):
    path = tmp_path / 'broken.png'
    path.write_bytes(b'not a png')
    with pytest.raises(OSError):
        contrast.adjust_contrast(path, 1)


def test_16bit_rejected(contrast, tmp_path):
    path = save_png(tmp_path, np.full((2, 2), 1000, dtype=np.uint16))
    with pytest.raises(ValueError):
        contrast.adjust_contrast(path, 1)
