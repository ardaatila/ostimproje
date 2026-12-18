import json
import psutil, pandas as pd
from config import *
import preprocess as P

if __name__ == '__main__':
    df = pd.read_csv(SPLITS_DIR / 'pilot_subset.csv')
    ws = sorted({1, 2, 4, psutil.cpu_count(logical=False), psutil.cpu_count()})
    rows = []
    for w in ws:
        for rep in (1, 2):          # 1. koşu disk önbelleğini ısıtır, 2.'yi raporla
            P.run(df, w, 'scaling_w' + str(w), write=False)
        m = json.loads((ROOT / 'outputs' / 'benchmarks' / ('scaling_w' + str(w) + '.json')).read_text())
        rows.append(dict(workers=w, total_s=m['total_s'], img_per_s=m['img_per_s'], peak_ram_total_mb=m['peak_ram_total_mb']))
    t = pd.DataFrame(rows)
    t['speedup'] = t['img_per_s'] / t.loc[t.workers == 1, 'img_per_s'].iloc[0]
    t['efficiency'] = t['speedup'] / t['workers']
    t.to_csv(ROOT / 'outputs' / 'benchmarks' / 'scaling_ozet.csv', index=False)
    print(t)
    for ms in (640, 1000, 2000):    # max_side ablasyonu
        P.run(df, 4, 'maxside_' + str(ms), write=False, cfg={**DET, 'max_side': ms})