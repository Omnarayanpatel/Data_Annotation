import numpy as np
import cv2

def read_image_from_bytes(file_bytes: bytes):
    return cv2.imdecode(np.frombuffer(file_bytes, np.uint8), cv2.IMREAD_COLOR)
