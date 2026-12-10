"""PixelLab Image I/O acceptance tests. Run from the project root."""
from pathlib import Path
from unittest.mock import Mock

import cv2
import numpy as np
import pytest
from PIL import Image

import utility.image_io as image_io
from utility.image_io import ValidationHelper


@pytest.fixture
def helper():
    return ValidationHelper()


# -------------------- load_image --------------------
@pytest.mark.parametrize('extension', ['jpg', 'jpeg', 'png', 'JPG'])
def test_load_color(helper, tmp_path, extension):
    path = tmp_path / f'color.{extension}'
    Image.new('RGB', (7, 5), (20, 40, 60)).save(path)
    result = helper.load_image(path)
    assert isinstance(result, np.ndarray)
    assert result.shape == (5, 7, 3)
    assert result.dtype == np.uint8
    assert helper.read_image is result


def test_load_bgr_order(helper, tmp_path):
    path = tmp_path / 'color.png'
    Image.new('RGB', (7, 5), (20, 40, 60)).save(path)
    assert helper.load_image(path)[0, 0].tolist() == [60, 40, 20]


@pytest.mark.parametrize('mode,shape', [('L', (5, 7)), ('RGBA', (5, 7, 4))])
def test_load_other_modes(helper, tmp_path, mode, shape):
    path = tmp_path / 'image.png'
    Image.new(mode, (7, 5)).save(path)
    result = helper.load_image(path)
    assert result.shape == shape
    assert result.dtype == np.uint8


def test_load_missing(helper, tmp_path):
    with pytest.raises(FileNotFoundError):
        helper.load_image(tmp_path / 'missing.png')


@pytest.mark.parametrize('contents', [b'', b'not an image'])
def test_load_invalid_file(helper, tmp_path, contents):
    path = tmp_path / 'invalid.png'
    path.write_bytes(contents)
    with pytest.raises(OSError):
        helper.load_image(path)


def test_load_unsupported_extension(helper, tmp_path):
    path = tmp_path / 'image.txt'
    path.write_text('test')
    with pytest.raises(ValueError):
        helper.load_image(path)


def test_load_invalid_type(helper):
    with pytest.raises(TypeError):
        helper.load_image('image.png')


def test_load_16bit(helper, tmp_path):
    path = tmp_path / '16bit.png'
    Image.fromarray(np.zeros((5, 7), dtype=np.uint16)).save(path)
    with pytest.raises(ValueError):
        helper.load_image(path)


def test_load_decode_failure(helper, tmp_path, monkeypatch):
    path = tmp_path / 'valid.png'
    Image.new('RGB', (7, 5)).save(path)
    monkeypatch.setattr(cv2, 'imread', lambda *a, **kw: None)
    with pytest.raises(OSError):
        helper.load_image(path)


# -------------------- save_image --------------------
@pytest.fixture
def output_dir(tmp_path, monkeypatch):
    """Redirect the current hardcoded output path; never write to E: during tests."""
    destination = tmp_path / 'output'
    destination.mkdir()
    real_path = Path

    def redirected_path(*args, **kwargs):
        if len(args) == 1 and str(args[0]).replace('\\', '/').replace('//', '/').rstrip('/').lower() == 'e:/pixellab/output':
            return destination
        return real_path(*args, **kwargs)

    monkeypatch.setattr(image_io, 'Path', redirected_path)
    return destination


@pytest.mark.parametrize('filename,shape', [
    ('result.png', (5, 7, 3)), ('result.jpg', (5, 7, 3)),
    ('result.jpeg', (5, 7, 3)), ('gray.png', (5, 7)),
    ('alpha.png', (5, 7, 4)), ('my.photo.PNG', (5, 7, 3)),
])
def test_save_roundtrip(helper, output_dir, filename, shape):
    helper.read_image = np.full(shape, 123, dtype=np.uint8)
    original = helper.read_image.copy()
    assert helper.save_image(filename) is True
    path = output_dir / filename
    assert path.is_file()
    decoded = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
    assert decoded is not None
    assert decoded.shape == shape
    assert decoded.dtype == np.uint8
    if path.suffix.lower() == '.png':
        np.testing.assert_array_equal(decoded, original)
    else:
        np.testing.assert_allclose(decoded, original, atol=2)
    np.testing.assert_array_equal(helper.read_image, original)


@pytest.mark.parametrize('filename', [None, 123, Path('test.png')])
def test_save_invalid_type(helper, output_dir, filename):
    with pytest.raises(TypeError):
        helper.save_image(filename)


@pytest.mark.parametrize('filename', ['', '   ', 'test.txt', 'no_extension'])
def test_save_invalid_name(helper, output_dir, filename):
    with pytest.raises(ValueError):
        helper.save_image(filename)


def test_save_missing_directory(helper, output_dir):
    helper.read_image = np.zeros((5, 7), dtype=np.uint8)
    with pytest.raises(FileNotFoundError):
        helper.save_image('missing/result.png')


def test_save_parent_not_directory(helper, output_dir):
    helper.read_image = np.zeros((5, 7), dtype=np.uint8)
    (output_dir / 'file').write_text('not a directory')
    with pytest.raises(NotADirectoryError):
        helper.save_image('file/result.png')


def test_save_before_load(helper, output_dir):
    assert helper.read_image is None
    assert helper.save_image('result.png') is False
    assert not (output_dir / 'result.png').exists()


def test_save_returns_false(helper, output_dir, monkeypatch):
    helper.read_image = np.zeros((5, 7), dtype=np.uint8)
    writer = Mock(return_value=False)
    monkeypatch.setattr(cv2, 'imwrite', writer)
    assert helper.save_image('result.png') is False
    writer.assert_called_once()


def test_save_opencv_error(helper, output_dir, monkeypatch):
    helper.read_image = np.zeros((5, 7), dtype=np.uint8)
    monkeypatch.setattr(cv2, 'imwrite', Mock(side_effect=cv2.error('write failed')))
    assert helper.save_image('result.png') is False


# -------------------- display_image --------------------
@pytest.fixture
def gui(monkeypatch):
    show, wait, close = Mock(), Mock(return_value=32), Mock()
    monkeypatch.setattr(cv2, 'imshow', show)
    monkeypatch.setattr(cv2, 'waitKey', wait)
    monkeypatch.setattr(cv2, 'destroyAllWindows', close)
    return show, wait, close


@pytest.mark.parametrize('shape', [(5, 7), (5, 7, 3), (5, 7, 4)])
def test_display_image(helper, gui, shape):
    show, wait, close = gui
    helper.read_image = np.zeros(shape, dtype=np.uint8)
    assert helper.display_image('Preview') is None
    show.assert_called_once()
    assert show.call_args.args[0] == 'Preview'
    assert show.call_args.args[1] is helper.read_image
    wait.assert_called_once_with(0)
    close.assert_called_once_with()


@pytest.mark.parametrize('name', ['', '   '])
def test_display_invalid_name(helper, gui, name):
    with pytest.raises(ValueError):
        helper.display_image(name)
    gui[0].assert_not_called()


def test_display_invalid_type(helper, gui):
    with pytest.raises(TypeError):
        helper.display_image(123)
    gui[0].assert_not_called()


def test_display_before_load(helper, gui):
    assert helper.read_image is None
    with pytest.raises(ValueError):
        helper.display_image('Preview')
    gui[0].assert_not_called()


def test_display_opencv_error(helper, gui, capsys):
    helper.read_image = np.zeros((5, 7), dtype=np.uint8)
    gui[0].side_effect = cv2.error('display failed')
    assert helper.display_image('Preview') is None
    assert 'Display failed:' in capsys.readouterr().out
    gui[1].assert_not_called()


# -------------------- get_image_info --------------------
@pytest.mark.parametrize('shape,channels', [((5, 7), 1), ((5, 7, 3), 3), ((5, 7, 4), 4)])
def test_image_info(helper, shape, channels):
    helper.read_image = np.full(shape, 100, dtype=np.uint8)
    original = helper.read_image.copy()
    info = helper.get_image_info()
    assert isinstance(info, dict)
    assert info['width'] == 7
    assert info['height'] == 5
    assert info['channel'] == channels
    assert info['dimension'] == len(shape)
    assert info['data_type'] == np.uint8
    assert info['total_pixel'] == 35
    assert info['total_element'] == 35 * channels
    assert info['shape'] == shape
    assert info['memory_consumption'] == 35 * channels
    assert info['bytes_per_element'] == 1
    assert info['min_intensity'] == 100
    assert info['max_intensity'] == 100
    assert info['mean_intensity'] == pytest.approx(100)
    np.testing.assert_array_equal(helper.read_image, original)


def test_image_info_statistics(helper):
    helper.read_image = np.array([[0, 10], [100, 255]], dtype=np.uint8)
    info = helper.get_image_info()
    assert info['min_intensity'] == 0
    assert info['max_intensity'] == 255
    assert info['mean_intensity'] == pytest.approx(91.25)


def test_image_info_before_load(helper):
    assert helper.read_image is None
    with pytest.raises(ValueError):
        helper.get_image_info()
