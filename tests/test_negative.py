"""PixelLab negative transformation acceptance tests (run from project root)."""
import inspect

import cv2
import numpy as np
import pytest

from transform import negative as negative_module
from utility.image_io import ValidationHelper


@pytest.fixture
def processor():
    # Discover the class because its name was not specified.
    classes = [cls for _, cls in inspect.getmembers(negative_module, inspect.isclass)
               if cls.__module__ == negative_module.__name__
               and callable(getattr(cls, 'negative_image', None))]
    assert len(classes) == 1, 'Expected one class with negative_image() in transform/negative.py'
    return classes[0]()


@pytest.fixture
def write_image(tmp_path):
    def write(array, name='input.png'):
        path = tmp_path / name
        assert cv2.imwrite(str(path), array)
        return path
    return write


@pytest.mark.parametrize('value,expected', [(0,255),(1,254),(50,205),(100,155),(127,128),(128,127),(150,105),(200,55),(254,1),(255,0)])
@pytest.mark.parametrize('shape', [(3,5), (3,5,3)], ids=['gray','bgr'])
def test_intensity(processor, write_image, value, expected, shape):
    result = processor.negative_image(write_image(np.full(shape,value,dtype=np.uint8)))
    np.testing.assert_array_equal(result, np.full(shape,expected,dtype=np.uint8))


def test_bgr_channels(processor, write_image):
    image = np.array([[[200,150,100],[0,128,255]],[[1,2,3],[255,254,253]]],dtype=np.uint8)
    expected = np.array([[[55,105,155],[255,127,0]],[[254,253,252],[0,1,2]]],dtype=np.uint8)
    np.testing.assert_array_equal(processor.negative_image(write_image(image)), expected)


def test_all_256_intensities(processor, write_image):
    image = np.arange(256,dtype=np.uint8).reshape(16,16)
    expected = np.arange(255,-1,-1,dtype=np.int16).astype(np.uint8).reshape(16,16)
    np.testing.assert_array_equal(processor.negative_image(write_image(image)), expected)


@pytest.mark.parametrize('shape', [(1,1),(4,7),(4,7,3)])
def test_output_contract(processor, write_image, shape):
    result = processor.negative_image(write_image(np.zeros(shape,dtype=np.uint8)))
    assert isinstance(result,np.ndarray)
    assert result.shape == shape
    assert result.dtype == np.uint8


@pytest.mark.parametrize('shape', [(5,7),(5,7,3)])
def test_double_negative(processor, write_image, shape):
    image = np.random.default_rng(42).integers(0,256,size=shape,dtype=np.uint8)
    first = processor.negative_image(write_image(image,'original.png'))
    second = processor.negative_image(write_image(first,'negative.png'))
    np.testing.assert_array_equal(second,image)


def test_repeated_calls(processor, write_image):
    first = processor.negative_image(write_image(np.zeros((2,3,3),dtype=np.uint8),'first.png'))
    second = processor.negative_image(write_image(np.full((4,2),255,dtype=np.uint8),'second.png'))
    np.testing.assert_array_equal(first,np.full((2,3,3),255,dtype=np.uint8))
    np.testing.assert_array_equal(second,np.zeros((4,2),dtype=np.uint8))


def test_original_file_preserved(processor, write_image):
    path = write_image(np.arange(12,dtype=np.uint8).reshape(2,2,3))
    before = path.read_bytes()
    processor.negative_image(path)
    assert path.read_bytes() == before


def test_original_array_preserved(processor, monkeypatch, tmp_path):
    image = np.arange(12,dtype=np.uint8).reshape(2,2,3)
    before = image.copy()
    monkeypatch.setattr(ValidationHelper,'load_image',lambda self,path:image)
    result = processor.negative_image(tmp_path/'mock.png')
    np.testing.assert_array_equal(image,before)
    assert not np.shares_memory(result,image)


def test_bgra_rejected(processor, write_image):
    with pytest.raises(ValueError):
        processor.negative_image(write_image(np.zeros((3,4,4),dtype=np.uint8)))


@pytest.mark.parametrize('shape', [(5,), (2,3,1),(2,3,2),(2,3,5),(2,3,4,1)])
def test_invalid_layout(processor, monkeypatch, tmp_path, shape):
    monkeypatch.setattr(ValidationHelper,'load_image',lambda self,path:np.zeros(shape,dtype=np.uint8))
    with pytest.raises(ValueError):
        processor.negative_image(tmp_path/'mock.png')


def test_invalid_loaded_type(processor, monkeypatch, tmp_path):
    monkeypatch.setattr(ValidationHelper,'load_image',lambda self,path:None)
    with pytest.raises(TypeError):
        processor.negative_image(tmp_path/'mock.png')


def test_missing_file(processor,tmp_path):
    with pytest.raises(FileNotFoundError):
        processor.negative_image(tmp_path/'missing.png')


def test_invalid_path_type(processor):
    with pytest.raises(TypeError):
        processor.negative_image('input.png')


def test_unsupported_extension(processor,tmp_path):
    path = tmp_path/'input.txt'
    path.write_text('not an image')
    with pytest.raises(ValueError):
        processor.negative_image(path)


def test_corrupted_image(processor,tmp_path):
    path = tmp_path/'broken.png'
    path.write_bytes(b'not a valid PNG')
    with pytest.raises(OSError):
        processor.negative_image(path)


def test_uint16_rejected(processor,write_image):
    with pytest.raises(ValueError):
        processor.negative_image(write_image(np.full((3,4),1000,dtype=np.uint16)))
