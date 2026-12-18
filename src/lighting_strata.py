import json
import pandas as pd
from config import *

tr = pd.read_csv(SPLITS_DIR / 'train.csv')
th = {c: tr[c].quantile([1 / 3, 2 / 3]).tolist() for c in ('brightness', 'contrast')}
(ASSETS_DIR / 'lighting_thresholds.json').write_text(json.dumps(th))

def grp(v, t):
    return 'dusuk' if v < t[0] else ('orta' if v < t[1] else 'yuksek')

out = []
for s in ('train', 'val', 'test'):
    d = pd.read_csv(SPLITS_DIR / (s + '.csv'))
    d['brightness_group'] = d['brightness'].apply(lambda v: grp(v, th['brightness']))
    d['contrast_group'] = d['contrast'].apply(lambda v: grp(v, th['contrast']))
    out.append(d[['img_id', 'split', 'brightness', 'contrast', 'brightness_group', 'contrast_group']])
pd.concat(out).to_csv(SPLITS_DIR / 'lighting_strata.csv', index=False)