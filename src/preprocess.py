import time
from functools import partial as fpartial
from multiprocessing import Pool
import cv2, numpy as np, pandas as pd
from tqdm import tqdm
from config import *
from align import warp_to_template, square_crop

_C = {}

def init_worker():                      # her işlem kendi cascade'lerini yükler
    cv2.setNumThreads(1)                # adil 1-vs-N ölçümü için
    d = cv2.data.haarcascades
    _C['face'] = [cv2.CascadeClassifier(d + n) for n in
                  ('haarcascade_frontalface_default.xml', 'haarcascade_frontalface_alt2.xml')]
    _C['eye'] = [cv2.CascadeClassifier(d + n) for n in
                 ('haarcascade_eye.xml', 'haarcascade_eye_tree_eyeglasses.xml')]

def detect_faces(gray, cfg):
    mp = max(cfg['min_px'], int(cfg['min_frac'] * min(gray.shape)))
    for i, c in enumerate(_C['face'][:cfg.get('chain', 2)]):
        f = c.detectMultiScale(gray, cfg['scale'], cfg['min_neighbors'], minSize=(mp, mp))
        if len(f):
            return [tuple(int(v) for v in b) for b in f], i
    return [], -1

def choose_face(boxes, W, H, ratio):
    half = np.hypot(W, H) / 2
    def sc(b):
        x, y, w, h = b
        return w * h * (1 - np.hypot(x + w / 2 - W / 2, y + h / 2 - H / 2) / half)
    s = sorted(boxes, key=sc, reverse=True)
    return s[0], (len(s) > 1 and sc(s[1]) > ratio * sc(s[0]))

def find_eyes(img, box):
    H, W = img.shape[:2]
    x, y, w, h = [int(v) for v in box]
    x, y = max(x, 0), max(y, 0)
    w = min(w, W - x)
    y0 = y + int(0.15 * h)
    roi = cv2.cvtColor(img[y0:y + int(0.60 * h), x:x + w], cv2.COLOR_BGR2GRAY)
    if roi.size == 0:
        return None, 'goz_yok'
    for casc in _C['eye']:              # önce normal, sonra gözlüklü
        e = casc.detectMultiScale(roi, 1.1, 5, minSize=(max(w // 10, 8), max(w // 10, 8)))
        c = [(x + ex + ew / 2, y0 + ey + eh / 2, ew) for ex, ey, ew, eh in e]
        L = [t for t in c if t[0] < x + w / 2]
        R = [t for t in c if t[0] >= x + w / 2]
        if L and R:
            l = max(L, key=lambda t: t[2])
            r = max(R, key=lambda t: t[2])
            d = np.hypot(r[0] - l[0], r[1] - l[1])
            a = np.degrees(np.arctan2(r[1] - l[1], r[0] - l[0]))
            if not (0.25 * w < d < 0.60 * w):
                return None, 'mesafe'
            if abs(a) > 25:
                return None, 'aci'
            return ((l[0], l[1]), (r[0], r[1])), 'ok'
    return None, 'goz_yok'

def quality(gray):
    return dict(brightness=float(gray.mean()), contrast=float(gray.std()),
                sharpness=float(cv2.Laplacian(gray, cv2.CV_64F).var()))

def save_rejected(img, img_id, status):
    d = ROOT / 'data' / 'rejected' / status
    d.mkdir(parents=True, exist_ok=True)
    s = 160 / max(img.shape[:2])
    cv2.imwrite(str(d / (img_id + '.jpg')), cv2.resize(img, None, fx=s, fy=s, interpolation=cv2.INTER_AREA))

def process_one(task, cfg=DET, write=True, pre=None):
    T = {}
    rec = dict(img_id=task['img_id'], part=task['part'], status=None,
               n_faces=0, multi_face_resolved=0, low_res=0)
    t = time.perf_counter()
    img = cv2.imread(str(ROOT / task['path']))
    T['t_read'] = time.perf_counter() - t
    if img is None:
        rec['status'] = 'skipped_unreadable'
        return {**rec, **T}
    if pre is not None:                 # deneylerde ham görüntüye bozulma/iyileştirme
        img = pre(img)
    H, W = img.shape[:2]
    rec.update(width_px=W, height_px=H)

    t = time.perf_counter()
    s = min(1.0, cfg['max_side'] / max(H, W))
    small = cv2.resize(img, None, fx=s, fy=s, interpolation=cv2.INTER_AREA) if s < 1 else img
    boxes, det_i = detect_faces(cv2.cvtColor(small, cv2.COLOR_BGR2GRAY), cfg)
    T['t_face'] = time.perf_counter() - t
    rec.update(n_faces=len(boxes), detector=det_i)
    if not boxes:
        rec['status'] = 'skipped_no_face'
        if write:
            save_rejected(img, task['img_id'], rec['status'])
        return {**rec, **T}
    box, amb = choose_face(boxes, small.shape[1], small.shape[0], cfg['amb_ratio'])
    if amb:
        rec['status'] = 'skipped_multi_face'
        if write:
            save_rejected(img, task['img_id'], rec['status'])
        return {**rec, **T}
    box = tuple(v / s for v in box)
    x, y, w, h = box
    rec.update(face_x=x, face_y=y, face_w=w, face_h=h, face_px=int(min(w, h)),
               low_res=int(min(w, h) < cfg['lowres_px']),
               multi_face_resolved=int(len(boxes) > 1))

    t = time.perf_counter()
    eyes, why = find_eyes(img, box)
    T['t_eyes'] = time.perf_counter() - t

    t = time.perf_counter()
    if eyes:
        face, ang, sc = warp_to_template(img, eyes[0], eyes[1], out=MASTER_SIZE)
        rec.update(status='ok_aligned', align_method='haar_eyes',
                   rot_angle_deg=ang, scale=sc, eye_reason='ok')
    else:
        face = square_crop(img, box, MASTER_SIZE)
        rec.update(status='ok_unaligned', align_method='none',
                   rot_angle_deg=np.nan, scale=np.nan, eye_reason=why)
    T['t_warp'] = time.perf_counter() - t
    rec.update(quality(cv2.cvtColor(face, cv2.COLOR_BGR2GRAY)))

    t = time.perf_counter()
    if write:
        out = MASTER_DIR / (task['img_id'] + '.png')
        cv2.imwrite(str(out), face, [cv2.IMWRITE_PNG_COMPRESSION, 3])
        rec['master_path'] = out.relative_to(ROOT).as_posix()
    T['t_write'] = time.perf_counter() - t
    return {**rec, **T}

def run(df, workers, name, partial=None, prev=None, write=True):
    from bench import PeakMem, save_run
    MASTER_DIR.mkdir(parents=True, exist_ok=True)
    tasks = df[['img_id', 'part', 'path']].to_dict('records')
    fn = fpartial(process_one, write=write)
    res = [] if prev is None else prev.to_dict('records')
    t0 = time.perf_counter()
    with PeakMem() as pm, Pool(workers, initializer=init_worker) as pool:
        it = pool.imap_unordered(fn, tasks, chunksize=16)
        for i, r in enumerate(tqdm(it, total=len(tasks)), 1):
            res.append(r)
            if partial is not None and i % 2000 == 0:
                pd.DataFrame(res).to_csv(partial, index=False)
    el = time.perf_counter() - t0
    out = pd.DataFrame(res)
    if partial is not None:
        out.to_csv(partial, index=False)
    new = out.iloc[(0 if prev is None else len(prev)):]
    save_run(name, dict(workers=workers, n=len(tasks), total_s=round(el, 2),
                        img_per_s=round(len(tasks) / el, 2),
                        peak_ram_total_mb=round(pm.peak, 1),
                        status_counts=new['status'].value_counts().to_dict(),
                        stage_mean_ms={c: round(new[c].mean() * 1000, 2) for c in new if c.startswith('t_')}))
    return out

if __name__ == '__main__':             # Windows'ta zorunlu
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument('--n', type=int, default=0)
    ap.add_argument('--workers', type=int, default=4)
    ap.add_argument('--resume', action='store_true')
    ap.add_argument('--name', default='preprocess_full')
    ap.add_argument('--out', default='processed_labels.csv')
    a = ap.parse_args()
    df = pd.read_csv(ROOT / 'data' / 'labels_raw.csv')
    if a.n:
        df = df.head(a.n)
    partial = INTERIM_DIR / 'preprocess_partial.csv'
    prev, todo = None, df
    if a.resume and partial.exists():
        prev = pd.read_csv(partial)
        todo = df[~df.img_id.isin(prev.img_id)]
    res = run(todo, a.workers, a.name, partial, prev)
    out = df.merge(res, on=['img_id', 'part'])
    SPLITS_DIR.mkdir(parents=True, exist_ok=True)
    out.to_csv(SPLITS_DIR / a.out, index=False)
    print(out['status'].value_counts())
    print(out['eye_reason'].value_counts())