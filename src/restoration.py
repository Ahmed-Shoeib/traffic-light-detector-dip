import cv2

def denoise_image(img):
    denoised = cv2.medianBlur(img, 5)
    return denoised
