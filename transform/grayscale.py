"""Image -> GrayScale"""

from pathlib import Path
import cv2
import numpy as np
from utility.image_io import ValidationHelper


class GrayScale:
    def __init__(self):
        self.b = None
        self.g = None
        self.r = None
        self.max = None
        self.min = None
        
    
    def AvgGray(self, image_path):
        read_image = ValidationHelper.load_image(self, image_path)
        if not isinstance(read_image, np.ndarray):
            raise TypeError(f"{read_image} should be type of ndarray")
        d = read_image.ndim
        if d == 2:
            raise ValueError("It already a gray scale image")
        if d == 3 and read_image.shape[2] == 3 :
            self.b , self.g, self.r = cv2.split(read_image)
        

        if d == 3 and read_image.shape[2] == 4:
            raise ValueError("It does not support the 4 channels  ")
        self.b = self.b.astype(np.uint16)
        self.g = self.g.astype(np.uint16)
        self.r = self.r.astype(np.uint16)
        avg_gray = (self.b+self.g+self.r)/3
        avg_gray = avg_gray.astype(np.uint8)

        return avg_gray
    
    def LightGray(self, image_path):
        read_image = ValidationHelper.load_image(self, image_path)
        if not isinstance(read_image, np.ndarray):
            raise TypeError(f"{read_image} should be type of ndarray")
        d = read_image.ndim
        if d == 2:
            raise ValueError("It already a gray scale image")
        if  d == 3 and read_image.shape[2] == 3:
            self.max , self.min = read_image.max(axis=2), read_image.min(axis=2)
        if d == 3 and read_image.shape[2] ==4:
            raise ValueError("It does not support the 4 channels")
        self.max = self.max.astype(np.uint16)
        self.min = self.min.astype(np.uint16)
        
        light_gray = (self.max + self.min)/2
        light_gray = light_gray.astype(np.uint8)
        return light_gray
    
    def WeightedGray(self, image_path):
        read_image = ValidationHelper.load_image(self, image_path)
        if not isinstance(read_image, np.ndarray):
            raise TypeError(f"{read_image} should be type of ndarray")
        d = read_image.ndim
        if d == 2:
            raise ValueError("It already a gray scale image")
        
        if read_image.ndim !=3:
            raise ValueError(f"{read_image.ndim} is not allowed ")
        if read_image.shape[2] !=3:
            raise ValueError(f"{read_image.shape[2] } should be exactly 3")
        self.b , self.g , self.r = cv2.split(read_image) 

        self.b = self.b.astype(np.float32)
        self.g = self.g.astype(np.float32)
        self.r = self.r.astype(np.float32)
        weight_gray = 0.299*self.r + 0.587*self.g +0.114*self.b
        weight_gray = np.round(weight_gray)
        weight_gray = weight_gray.astype(np.uint8)
        return weight_gray

