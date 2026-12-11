"""Contrast """

from utility.image_io import ValidationHelper
import numpy as np
import cv2

class ImgContrast:
    """ s= a(r-128) +128 . where r is the original image and a is contrast factor which is alph"""
    def __init__(self):
        pass
    
    def adjust_contrast(self, image_path, alpha):
        read_image = ValidationHelper.load_image(self, image_path)
        if not isinstance(read_image, np.ndarray):
            raise TypeError(f"{read_image} should be type of np.ndarray")
        if type(alpha) not in (float, int):
            raise TypeError(f"{alpha} should be type of integer or floating point number ")
        if alpha < 0 or alpha > 3:
            raise ValueError(f"{alpha} should be in between 0 and 3")
        if not np.isfinite(alpha):
            raise ValueError("Alpha must be a finite number")

        dimension = read_image.ndim
        if dimension not in (2, 3):
            raise ValueError("Image should be 2 or 3 dimensional image")
        if dimension>2:
            channel = read_image.shape[2]
            if channel not in (1,3):
                raise ValueError("Image should be 1 or 3 channel ")
        contrast_image = read_image.astype(np.float32)
        contrast_image = alpha *(contrast_image -128) + 128
        contrast_image = np.clip(contrast_image, 0, 255)
        contrast_image = contrast_image.astype(np.uint8)
        return contrast_image