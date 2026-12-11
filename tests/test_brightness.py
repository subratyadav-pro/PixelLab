"""PixelLab brightness acceptance tests. Run from the repository root."""
import cv2
import numpy as np
import pytest
from transform.brightness import ImageBright
from utility.image_io import ValidationHelper


@pytest.fixture
def processor():
    return ImageBright()


def save_png(tmp_path, array, name='image.png'):
    path = tmp_path / name
    assert cv2.imwrite(str(path), array)
    return path


@pytest.mark.parametrize('pixel,beta,expected', [
    (100,50,150),(200,100,255),(30,-50,0),(150,-50,100),
    (100,0,100),(255,255,255),(0,-255,0),(255,-255,0),
    (0,255,255),(0,0,0),(255,0,255),(1,-1,0),
    (254,1,255),(254,2,255),(1,-2,0),(128,-128,0),
    (128,127,255),(128,-127,1),(0,1,1),(255,-1,254),
])
def test_pixel_accuracy(processor,tmp_path,pixel,beta,expected):
    path = save_png(tmp_path,np.full((2,3),pixel,dtype=np.uint8))
    result = processor.adjust_brightness(path,beta)
    np.testing.assert_array_equal(result,np.full((2,3),expected,dtype=np.uint8))


@pytest.mark.parametrize('beta',[-255,-100,-1,0,1,100,255])
def test_all_intensities(processor,tmp_path,beta):
    image = np.arange(256,dtype=np.uint8).reshape(16,16)
    result = processor.adjust_brightness(save_png(tmp_path,image),beta)
    expected = np.array([max(0,min(255,int(v)+beta)) for v in image.flat],dtype=np.uint8).reshape(image.shape)
    np.testing.assert_array_equal(result,expected)


@pytest.mark.parametrize('beta',[-100,0,100])
def test_bgr(processor,tmp_path,beta):
    image = np.array([[[0,100,255],[200,30,150]],[[1,254,128],[90,80,70]]],dtype=np.uint8)
    result = processor.adjust_brightness(save_png(tmp_path,image),beta)
    expected = np.array([max(0,min(255,int(v)+beta)) for v in image.flat],dtype=np.uint8).reshape(image.shape)
    np.testing.assert_array_equal(result,expected)
    assert result.shape == image.shape
    assert result.dtype == np.uint8


@pytest.mark.parametrize('beta',[True,False,1.5,'50',None,np.int32(50),np.int64(50),[50]])
def test_invalid_beta_type(processor,tmp_path,beta):
    path = save_png(tmp_path,np.zeros((2,2),dtype=np.uint8))
    with pytest.raises(TypeError):
        processor.adjust_brightness(path,beta)


@pytest.mark.parametrize('beta',[-256,256,-1000,1000])
def test_invalid_beta_range(processor,tmp_path,beta):
    path = save_png(tmp_path,np.zeros((2,2),dtype=np.uint8))
    with pytest.raises(ValueError):
        processor.adjust_brightness(path,beta)


@pytest.mark.parametrize('shape',[(4,), (2,2,2), (2,2,4), (2,2,5), (2,2,3,1)])
def test_unsupported_layout(processor,monkeypatch,shape):
    monkeypatch.setattr(ValidationHelper,'load_image',lambda *args: np.zeros(shape,dtype=np.uint8))
    with pytest.raises(ValueError):
        processor.adjust_brightness(None,10)


def test_single_channel_3d(processor,monkeypatch):
    image = np.array([[[10],[250]],[[0],[100]]],dtype=np.uint8)
    monkeypatch.setattr(ValidationHelper,'load_image',lambda *args: image)
    result = processor.adjust_brightness(None,20)
    np.testing.assert_array_equal(result,np.array([[[30],[255]],[[20],[120]]],dtype=np.uint8))
    assert result.shape == image.shape
    assert result.dtype == np.uint8


def test_invalid_loaded_type(processor,monkeypatch):
    monkeypatch.setattr(ValidationHelper,'load_image',lambda *args: None)
    with pytest.raises(TypeError):
        processor.adjust_brightness(None,10)


def test_original_array_preserved(processor,monkeypatch):
    image = np.array([[0,100,255]],dtype=np.uint8)
    original = image.copy()
    monkeypatch.setattr(ValidationHelper,'load_image',lambda *args: image)
    result = processor.adjust_brightness(None,50)
    np.testing.assert_array_equal(image,original)
    assert not np.shares_memory(result,image)


def test_original_file_preserved(processor,tmp_path):
    path = save_png(tmp_path,np.array([[0,100,255]],dtype=np.uint8))
    original = path.read_bytes()
    processor.adjust_brightness(path,100)
    assert path.read_bytes() == original


def test_repeated_calls(processor,tmp_path):
    a = save_png(tmp_path,np.full((2,3),100,dtype=np.uint8),'a.png')
    b = save_png(tmp_path,np.full((3,2),200,dtype=np.uint8),'b.png')
    first = processor.adjust_brightness(a,50)
    second = processor.adjust_brightness(b,-50)
    np.testing.assert_array_equal(first,np.full((2,3),150,dtype=np.uint8))
    np.testing.assert_array_equal(second,np.full((3,2),150,dtype=np.uint8))


def test_missing_file(processor,tmp_path):
    with pytest.raises(FileNotFoundError):
        processor.adjust_brightness(tmp_path/'missing.png',10)


def test_invalid_path_type(processor):
    with pytest.raises(TypeError):
        processor.adjust_brightness('image.png',10)


def test_unsupported_extension(processor,tmp_path):
    with pytest.raises(ValueError):
        processor.adjust_brightness(tmp_path/'image.txt',10)


def test_corrupted_image(processor,tmp_path):
    path = tmp_path/'corrupted.png'
    path.write_bytes(b'not an image')
    with pytest.raises(OSError):
        processor.adjust_brightness(path,10)


def test_16bit_image(processor,tmp_path):
    path = save_png(tmp_path,np.full((2,2),1000,dtype=np.uint16))
    with pytest.raises(ValueError):
        processor.adjust_brightness(path,10)


def test_bgra_file(processor,tmp_path):
    path = save_png(tmp_path,np.full((2,2,4),255,dtype=np.uint8))
    with pytest.raises(ValueError):
        processor.adjust_brightness(path,10)
