"""Negative Image """

from utility.image_io import ValidationHelper
import cv2
import numpy as np


class NegativeImage:
    def __init__(self):
        pass
    
    def negative_image(self, image_path):
        read_image = ValidationHelper.load_image(self, image_path)
        if not isinstance(read_image, np.ndarray):
            raise TypeError(f"{read_image} should be type of np.ndarray")
        if read_image.ndim not in (2, 3):
            raise ValueError("Unsupported image dimensions")

        if read_image.ndim == 3 and read_image.shape[2] != 3:
            raise ValueError("Only 3-channel color images are supported")
        L = 2**(read_image.itemsize *8)

        negative = L-1 -read_image
        return negative 
        