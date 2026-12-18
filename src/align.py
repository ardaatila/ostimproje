import cv2, numpy as np

TPL_X, TPL_Y = (0.35, 0.65), 0.38   # sol göz x, sağ göz x ve ortak y (oransal)

def similarity_from_eyes(l, r, out=192):
    (lx, ly), (rx, ry) = l, r
    tl = (TPL_X[0] * out, TPL_Y * out)
    tr = (TPL_X[1] * out, TPL_Y * out)
    ang = np.degrees(np.arctan2(ry - ly, rx - lx))
    sc = (tr[0] - tl[0]) / np.hypot(rx - lx, ry - ly)
    c = ((lx + rx) / 2, (ly + ry) / 2)
    M = cv2.getRotationMatrix2D(c, ang, sc)
    M[0, 2] += out * 0.5 - c[0]
    M[1, 2] += tl[1] - c[1]
    return M, ang, sc

def warp_to_template(img, l, r, out=192):
    M, ang, sc = similarity_from_eyes(l, r, out)
    if sc < 0.75:                       # büyük küçültmede aliasing'i önle
        f = sc / 0.75
        img = cv2.resize(img, None, fx=f, fy=f, interpolation=cv2.INTER_AREA)
        l = (l[0] * f, l[1] * f)
        r = (r[0] * f, r[1] * f)
        M, _, _ = similarity_from_eyes(l, r, out)
    face = cv2.warpAffine(img, M, (out, out), flags=cv2.INTER_CUBIC,
                          borderMode=cv2.BORDER_REFLECT)
    return face, ang, sc

def square_crop(img, box, out=192, k=1.5):   # göz bulunamazsa yedek
    x, y, w, h = box
    side = k * max(w, h)
    cx, cy = x + w / 2, y + h / 2
    H, W = img.shape[:2]
    x1, y1 = int(max(cx - side / 2, 0)), int(max(cy - side / 2, 0))
    x2, y2 = int(min(cx + side / 2, W)), int(min(cy + side / 2, H))
    return cv2.resize(img[y1:y2, x1:x2], (out, out), interpolation=cv2.INTER_AREA)