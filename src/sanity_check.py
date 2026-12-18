import pandas as pd
from config import *
from data_loader import load_split

ids = {}
for s in ('train', 'val', 'test'):
    X, df = load_split(s, size=128)
    print(s, X.shape, X.dtype, X.min(), X.max(), 'NaN etiket:', int(df[['age', 'gender']].isna().sum().sum()))
    assert len(X) == len(df)
    assert (ROOT / df['master_path'].iloc[0]).exists()
    ids[s] = set(df['img_id'])
assert not (ids['train'] & ids['val']) and not (ids['train'] & ids['test']) and not (ids['val'] & ids['test'])
Xg, _ = load_split('train', size=128, grayscale=True)
print('gri', Xg.shape)
print('Sanity check tamam.')