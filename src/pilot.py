import numpy as np, pandas as pd, cv2
from sklearn.model_selection import train_test_split
from config import *
import preprocess as P

def make_pilot():
    df = pd.read_csv(ROOT / 'data' / 'labels_raw.csv')
    s = df['part'] + '_' + df['gender'].astype(str)
    _, pil = train_test_split(df, test_size=1000, stratify=s, random_state=SEED)
    SPLITS_DIR.mkdir(parents=True, exist_ok=True)
    pil.to_csv(SPLITS_DIR / 'pilot_subset.csv', index=False)
    return pil

def evaluate(tasks, cfg):
    r = pd.DataFrame([P.process_one(t, cfg, write=False) for t in tasks])
    ms = r[[c for c in r if c.startswith('t_')]].sum(axis=1) * 1000
    ok = r.status.fillna('').str.startswith('ok')
    m = dict(face_found=(r.n_faces > 0).mean(),
             no_face=(r.status == 'skipped_no_face').mean(),
             multi_skip=(r.status == 'skipped_multi_face').mean(),
             multi_resolved=r.multi_face_resolved.mean(),
             aligned=(r.status == 'ok_aligned').mean(),
             ok_total=ok.mean(), ms_median=ms.median(), ms_p95=ms.quantile(0.95))
    by_part = r.assign(ok=ok, al=(r.status == 'ok_aligned')).groupby('part')[['ok', 'al']].mean()
    return m, by_part

def contact_sheet(tasks, cfg, prefix, name, n=40, cell=160, cols=8):
    tiles = []
    for t in tasks:
        r = P.process_one(t, cfg, write=False)
        if not str(r['status']).startswith(prefix):
            continue
        img = cv2.imread(str(ROOT / t['path']))
        if r.get('face_x') is not None:
            x, y, w, h = [int(r[k]) for k in ('face_x', 'face_y', 'face_w', 'face_h')]
            cv2.rectangle(img, (x, y), (x + w, y + h), (0, 255, 0), max(2, img.shape[1] // 150))
        img = cv2.resize(img, (cell, cell))
        cv2.putText(img, str(r['status'])[:14], (4, 14), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 0, 255), 1)
        tiles.append(img)
        if len(tiles) == n:
            break
    if not tiles:
        return
    while len(tiles) % cols:
        tiles.append(np.zeros_like(tiles[0]))
    rows = [np.hstack(tiles[i:i + cols]) for i in range(0, len(tiles), cols)]
    cv2.imwrite(str(INTERIM_DIR / ('sheet_' + name + '.jpg')), np.vstack(rows))

if __name__ == '__main__':
    P.init_worker()
    pil = make_pilot()
    tasks = pil[['img_id', 'part', 'path']].to_dict('records')
    out = []
    for chain in (1, 2):
        for mn in (3, 5, 6):
            for mf in (0.05, 0.08, 0.12):
                cfg = {**DET, 'chain': chain, 'min_neighbors': mn, 'min_frac': mf}
                m, bp = evaluate(tasks[:500], cfg)
                out.append(dict(chain=chain, min_neighbors=mn, min_frac=mf, **m))
                print(out[-1])
    pd.DataFrame(out).to_csv(INTERIM_DIR / 'pilot_grid.csv', index=False)
    # Izgaradan en iyisini DET'e yazdıktan sonra: part kırılımı + contact sheet'ler
    m, bp = evaluate(tasks, DET)
    print(m)
    print(bp)
    for prefix, nm in (('skipped_no_face', 'no_face'), ('skipped_multi_face', 'multi_face'),
                       ('ok_aligned', 'aligned'), ('ok_unaligned', 'unaligned')):
        contact_sheet(tasks, DET, prefix, nm)