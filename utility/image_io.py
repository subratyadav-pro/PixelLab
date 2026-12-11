"Common Image Operations"

from pathlib import Path
import cv2
from PIL import Image, UnidentifiedImageError
import numpy as np


class ValidationHelper:
    
    def __init__(self):
        self.read_image = None
     
    def load_image(self, image_path):
        if not isinstance(image_path, Path):
            raise TypeError(f"{image_path} is not a type of {Path}")
        if image_path.suffix.lower() not in (".jpeg", ".jpg", ".png"):
            raise ValueError(f"Image file should be png , jpeg or jpg")
        if not image_path.exists():
            raise FileNotFoundError("File is not exists")
        if not image_path.is_file():
            raise ValueError("This is not the file")
        # For Corrupted or Unreadable file
        try:
            with Image.open(image_path) as img:
                img.verify()
            with Image.open(image_path) as img:
                img.load()
            success  = True
        except (UnidentifiedImageError, OSError, SyntaxError) as e:
            print(f"Unreadable or corrupted file '{image_path}' : '{e}'")
            success = False
        
        
        if success:
            read_image = cv2.imread(str(image_path), cv2.IMREAD_UNCHANGED)
        else:
            raise OSError(f"file is corrupted or unreadable ")
        
        if read_image is None:
            raise OSError("Failed to decode image")
        
        if not isinstance(read_image, np.ndarray):
            raise TypeError("Image is not a valid Numpy array")
        if read_image.size == 0:
            raise ValueError("Image is empty")
        if read_image.ndim not in (2,3):
            raise ValueError("Image must have 2 or 3 dimensions")
        if read_image.dtype != np.uint8:
            raise ValueError("Image should be uint8")
        
        self.read_image = read_image
        
        return self.read_image
           
    def save_image(self, file_name):
        if not isinstance(file_name, str):
            raise TypeError(f"Filename should be string ")
        if not file_name.strip():
            raise ValueError("filname should contain someting ,it cannot be empty or only contain whitespaced")
        endpoint = Path(file_name).suffix
        if endpoint.lower() not in(".jpeg", ".jpg", ".png"):
            raise ValueError(f"We cannot save the image in {endpoint} ")
        full_path = Path(r"E://PixelLab//output") / file_name
        if not full_path.parent.exists():
            raise FileNotFoundError(f"{full_path} does not exists "  )
        if not full_path.parent.is_dir():
            raise NotADirectoryError(f"{full_path} is not a parent directory")
        
        try:
            if self.read_image is not None:
                saved_image = cv2.imwrite(filename=full_path, img=self.read_image)   
                if not saved_image:
                    print("Image is not saved")
                    return False
                else:
                    print("Image is successfully")
                    return True
            else:
                raise ValueError("Call load_image function ")
            

        except Exception as e:
            print(e)   
            return False
       
    def display_image(self,  window_name):
        if not isinstance(window_name, str):
            raise TypeError(f"Window name should be string ")
        if not window_name.strip():
            raise ValueError("Window name should contain someting ,it cannot be empty or only contain whitespaced")
        try:
            if self.read_image is not None:
                cv2.imshow(window_name, self.read_image)
                cv2.waitKey(0)
                cv2.destroyAllWindows()
            else:
                raise ValueError("Try to call the load image function first ")
            
        except cv2.error as e:
            print("Display failed:", e)
    
    def get_image_info(self) -> dict:
        if self.read_image is None:
            raise ValueError("Try to load the image using load_image function ")
        # Split the image in bgr format
        
        
        d = self.read_image.ndim
        if d == 3:
            h, w, c = self.read_image.shape
            total_element = h*w*c
        elif d == 2:
            h, w = self.read_image.shape
            c = 1
            total_element = h*w
        else:
            raise ValueError("Undefined image dimension")
        data_type = self.read_image.dtype
        total_pixel = h*w
        # memory_consumption = h*w*c*(itemsize or sizeof in c++)

        memory_consumption = self.read_image.nbytes
        bytes_per_element = self.read_image.itemsize
        min_intens = self.read_image.min()
        max_intens = self.read_image.max()
        mean_intens = self.read_image.mean()
        shape = self.read_image.shape
        info = {
            "bgr" : (b, g, r), 
            "width" : w,
            "height" : h,
            "channel" : c,
            "dimension" : d,
            "data_type" : data_type,
            "total_pixel" : total_pixel,
            "total_element": total_element,
            "shape" : shape, 
            "memory_consumption": memory_consumption,
            "bytes_per_element": bytes_per_element,
            "min_intensity" : min_intens,
            "max_intensity"  : max_intens,
            "mean_intensity" : mean_intens          
            
        }
        return info
        
         