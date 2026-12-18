import numpy as np, cv2
from config import *
from data_loader import load_split

ASSETS_DIR.mkdir(parents=True, exist_ok=True)
X, df = load_split('train', size=MASTER_SIZE, only_aligned=True)
mean_face = X.astype(np.float64).mean(axis=0).astype(np.uint8)
cv2.imwrite(str(ASSETS_DIR / 'mean_face.png'), cv2.cvtColor(mean_face, cv2.COLOR_RGB2BGR))

xl, xr, ey = int(0.35 * MASTER_SIZE), int(0.65 * MASTER_SIZE), int(0.38 * MASTER_SIZE)
def patch(cx):
    return X[:, ey - 16:ey + 16, cx - 32:cx + 32].astype(np.float64).mean(axis=0).astype(np.uint8)
cv2.imwrite(str(ASSETS_DIR / 'eye_left.png'), cv2.cvtColor(patch(xl), cv2.COLOR_RGB2BGR))
cv2.imwrite(str(ASSETS_DIR / 'eye_right.png'), cv2.cvtColor(patch(xr), cv2.COLOR_RGB2BGR))

S = MASTER_SIZE
def box(y0, y1, x0, x1):
    m = np.zeros((S, S), np.uint8)
    m[int(y0 * S):int(y1 * S), int(x0 * S):int(x1 * S)] = 255
    return m
cv2.imwrite(str(ASSETS_DIR / 'mask_eyes.png'), box(0.28, 0.48, 0.15, 0.85))
cv2.imwrite(str(ASSETS_DIR / 'mask_nose.png'), box(0.45, 0.68, 0.35, 0.65))
cv2.imwrite(str(ASSETS_DIR / 'mask_mouth.png'), box(0.65, 0.85, 0.30, 0.70))
print('varlıklar yazıldı:', len(X), 'görüntüden')