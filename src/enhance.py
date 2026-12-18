import cv2, numpy as np

def _lab_l(img, fn):
    l, a, b = cv2.split(cv2.cvtColor(img, cv2.COLOR_BGR2LAB))
    return cv2.cvtColor(cv2.merge([fn(l), a, b]), cv2.COLOR_LAB2BGR)

def he(img):
    return _lab_l(img, cv2.equalizeHist)

def clahe(img, clip=2.0, grid=8):
    c = cv2.createCLAHE(clipLimit=clip, tileGridSize=(grid, grid))
    return _lab_l(img, c.apply)

def gamma(img, g):
    lut = (255 * (np.arange(256) / 255.0) ** g).astype(np.uint8)
    return cv2.LUT(img, lut)

def gaussian(img):
    return cv2.GaussianBlur(img, (5, 5), 0)

def median(img):
    return cv2.medianBlur(img, 5)

def bilateral(img):
    return cv2.bilateralFilter(img, 7, 50, 50)

def entropy(gray):
    p = np.bincount(gray.ravel(), minlength=256) / gray.size
    p = p[p > 0]
    return float(-(p * np.log2(p)).sum())