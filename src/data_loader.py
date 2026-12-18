import json
import cv2, numpy as np, pandas as pd
from config import *

def _prep(path, size, grayscale, clahe):
    img = cv2.imread(str(ROOT / path))
    if size != MASTER_SIZE:
        interp = cv2.INTER_AREA if size < MASTER_SIZE else cv2.INTER_CUBIC
        img = cv2.resize(img, (size, size), interpolation=interp)
    if clahe:
        l, a, b = cv2.split(cv2.cvtColor(img, cv2.COLOR_BGR2LAB))
        l = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(l)
        img = cv2.cvtColor(cv2.merge([l, a, b]), cv2.COLOR_LAB2BGR)
    if grayscale:
        return cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

def cache_path(split, size, grayscale):
    return CACHE_DIR / (split + '_' + ('gray' if grayscale else 'rgb') + str(size) + '.npy')

def load_split(split, size=MASTER_SIZE, grayscale=False, clahe=False,
               only_aligned=False, use_cache=True):
    # split: train | val | test. Döner: X (uint8), df (etiketler ve metadata)
    df = pd.read_csv(SPLITS_DIR / (split + '.csv'))
    cp = cache_path(split, size, grayscale)
    if use_cache and not clahe and cp.exists():
        X = np.load(cp)
    else:
        X = np.stack([_prep(p, size, grayscale, clahe) for p in df['master_path']])
    if only_aligned:
        m = (df['status'] == 'ok_aligned').to_numpy()
        return X[m], df[m].reset_index(drop=True)
    return X, df

def normalize(x, mean=None, std=None):
    x = x.astype(np.float32) / 255.0
    if mean is not None and std is not None:
        x = (x - mean) / std
    return x

def compute_train_stats(size=128):
    # yalnızca train'den, parça parça (RAM'i şişirmemek için)
    X, _ = load_split('train', size=size)
    n, s, ss = 0, np.zeros(3), np.zeros(3)
    for i in range(0, len(X), 2000):
        x = X[i:i + 2000].astype(np.float64) / 255.0
        n += x.shape[0] * x.shape[1] * x.shape[2]
        s += x.sum(axis=(0, 1, 2))
        ss += (x ** 2).sum(axis=(0, 1, 2))
    mean = s / n
    std = np.sqrt(ss / n - mean ** 2)
    ASSETS_DIR.mkdir(parents=True, exist_ok=True)
    (ASSETS_DIR / 'train_stats.json').write_text(json.dumps(dict(size=size, mean=mean.tolist(), std=std.tolist())))
    return mean, std

def build_cache(sizes=(128,)):
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    for split in ('train', 'val', 'test'):
        for size in sizes:
            for gray in (False, True):
                X, _ = load_split(split, size=size, grayscale=gray, use_cache=False)
                np.save(cache_path(split, size, gray), X)
                print(split, size, gray, X.shape, round(X.nbytes / 2**20, 1), 'MB')

if __name__ == '__main__':
    build_cache()
    print(compute_train_stats())