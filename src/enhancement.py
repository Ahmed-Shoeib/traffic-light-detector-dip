import cv2
import numpy as np

def enhance_image(img):
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    h, s, v = cv2.split(hsv)
    
    v = cv2.equalizeHist(v)
    final_hsv = cv2.merge((h, s, v))
    
    enhanced_img = cv2.cvtColor(final_hsv, cv2.COLOR_HSV2BGR)
    return enhanced_img
