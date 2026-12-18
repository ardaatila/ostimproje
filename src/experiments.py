import sys
import cv2, numpy as np, pandas as pd
from config import *
import preprocess as P
import enhance as E
import degrade as D

def run_variants(tasks, variants, cfg=DET):
    P.init_worker()
    rows = []
    for name, fn in variants.items():
        recs, ent, con = [], [], []
        for t in tasks:
            recs.append(P.process_one(t, cfg, write=False, pre=fn))
        for t in tasks[:100]:
            g = cv2.cvtColor(fn(cv2.imread(str(ROOT / t['path']))), cv2.COLOR_BGR2GRAY)
            ent.append(E.entropy(g))
            con.append(float(g.std()))
        r = pd.DataFrame(recs)
        ms = r[[c for c in r if c.startswith('t_')]].sum(axis=1) * 1000
        rows.append(dict(varyant=name, face_found=(r.n_faces > 0).mean(),
                         aligned=(r.status == 'ok_aligned').mean(),
                         unaligned=(r.status == 'ok_unaligned').mean(),
                         no_face=(r.status == 'skipped_no_face').mean(),
                         multi_skip=(r.status == 'skipped_multi_face').mean(),
                         entropy=np.mean(ent), contrast=np.mean(con), ms=ms.mean()))
        print(rows[-1])
    return pd.DataFrame(rows)

def tasks_robust():
    d = pd.read_csv(SPLITS_DIR / 'robust_subset.csv')
    return d[['img_id', 'part', 'path']].to_dict('records')

def exp_6a():
    v = {'ham': lambda x: x, 'HE': E.he, 'gamma_0.6': lambda x: E.gamma(x, 0.6),
         'gamma_1.5': lambda x: E.gamma(x, 1.5)}
    for clip in (1, 2, 3, 4):
        for grid in (4, 8, 16):
            v['CLAHE_c%d_g%d' % (clip, grid)] = (lambda c, g: (lambda x: E.clahe(x, c, g)))(clip, grid)
    res = run_variants(tasks_robust(), v)
    res.to_csv(ROOT / 'outputs' / 'iyilestirme_karsilastirma.csv', index=False)

def exp_6b():
    rng = np.random.default_rng(SEED)
    out = []
    for cond in ('gurultulu', 'dusuk_jpeg'):
        deg = D.CONDITIONS[cond]
        v = {cond + '+yok': lambda x: deg(x, rng), cond + '+gaussian': lambda x: E.gaussian(deg(x, rng)),
             cond + '+median': lambda x: E.median(deg(x, rng)),
             cond + '+bilateral': lambda x: E.bilateral(deg(x, rng))}
        out.append(run_variants(tasks_robust(), v))
    pd.concat(out).to_csv(ROOT / 'outputs' / 'gurultu_azaltma.csv', index=False)

def exp_protokol_b():
    rng = np.random.default_rng(SEED)
    v = {}
    for cond, deg in D.CONDITIONS.items():
        v[cond + '|clahe_yok'] = (lambda d: (lambda x: d(x, rng)))(deg)
        v[cond + '|clahe_var'] = (lambda d: (lambda x: E.clahe(d(x, rng))))(deg)
    run_variants(tasks_robust(), v).to_csv(ROOT / 'outputs' / 'protokolB_dayaniklilik.csv', index=False)

if __name__ == '__main__':
    {'6a': exp_6a, '6b': exp_6b, 'B': exp_protokol_b}[sys.argv[1]]()