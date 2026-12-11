"""Brightness """

from utility.image_io import ValidationHelper
import numpy as np
# formula => s = r+ b, where r is the original pixel intensity and b is the brightness adjustment value

class ImageBright:
    def __init__(self):
        pass
    def adjust_brightness(self, image_path, beta):
        read_image = ValidationHelper.load_image(self, image_path)
        if not isinstance(read_image, np.ndarray):
            raise TypeError(f"{read_image} should be type of np.ndarray")
        if type(beta) is not int:
            raise TypeError(f"{beta} should be type of integer ")
        if beta < -255 or beta >255:
            raise ValueError(f"{beta} should be in between -255 to 255 ")
        
        dimension  = read_image.ndim
        if dimension  not in (2, 3):
            raise ValueError(f"Image should be 2 or 3 dimensional image ")
        if dimension>2:
            channel = read_image.shape[2]
            if channel not in (1,3):
                raise ValueError(f"Image should be 1 or 3 channel image ")

        bright_image = read_image.astype(np.int16)

        bright_image = bright_image + beta
        bright_image = np.clip(bright_image, 0, 255)
        bright_image = bright_image.astype(np.uint8)

        return bright_image
        

        