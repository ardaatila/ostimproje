import zlib
import cv2, numpy as np, pandas as pd
from config import *

def darken(img, rng=None):
    return cv2.convertScaleAbs(img, alpha=0.4, beta=0)

def brighten(img, rng=None):
    return cv2.convertScaleAbs(img, alpha=1.0, beta=80)

def low_contrast(img, rng=None):
    return cv2.convertScaleAbs(img, alpha=0.5, beta=60)

def blur(img, rng=None):
    return cv2.GaussianBlur(img, (9, 9), 0)

def noise(img, rng):
    n = rng.normal(0, 25, img.shape)
    return np.clip(img.astype(np.float32) + n, 0, 255).astype(np.uint8)

def jpeg_low(img, rng=None):
    _, enc = cv2.imencode('.jpg', img, [cv2.IMWRITE_JPEG_QUALITY, 10])
    return cv2.imdecode(enc, cv2.IMREAD_COLOR)

def side_shadow(img, rng=None):
    mask = np.linspace(0.2, 1.0, img.shape[1])[None, :, None]
    return (img * mask).astype(np.uint8)

CONDITIONS = {'orijinal': lambda img, rng=None: img, 'karanlik': darken,
              'asiri_parlak': brighten, 'dusuk_kontrast': low_contrast,
              'bulanik': blur, 'gurultulu': noise, 'dusuk_jpeg': jpeg_low,
              'yan_golge': side_shadow}

def apply(cond, img, img_id):
    rng = np.random.default_rng(zlib.crc32((img_id + '-' + cond).encode()))
    return CONDITIONS[cond](img, rng)

if __name__ == '__main__':
    rob = pd.read_csv(SPLITS_DIR / 'robust_subset.csv')
    for cond in CONDITIONS:
        d = ROBUST_DIR / cond
        d.mkdir(parents=True, exist_ok=True)
        rows = []
        for _, r in rob.iterrows():
            img = cv2.imread(str(ROOT / r['master_path']))
            out = apply(cond, img, r['img_id'])
            p = d / (r['img_id'] + '.png')
            cv2.imwrite(str(p), out)
            rows.append(dict(img_id=r['img_id'], condition=cond, path=p.relative_to(ROOT).as_posix(),
                             age=r['age'], gender=r['gender']))
        pd.DataFrame(rows).to_csv(d / 'manifest.csv', index=False)
        print(cond, len(rows))