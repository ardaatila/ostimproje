import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from config import *

def elenme_analizi(allp):
    rows = []
    for col in ['gender', 'age_group', 'part', 'race']:     # race yalnızca raporlama
        t = pd.crosstab(allp[col], allp['status'], normalize='index')
        t.columns.name = None
        t['n'] = allp[col].value_counts()
        t['group_col'] = col
        rows.append(t.reset_index().rename(columns={col: 'group'}))
    res = pd.concat(rows)
    res.to_csv(SPLITS_DIR / 'elenme_analizi.csv', index=False)
    allp['kept'] = allp['status'].fillna('').str.startswith('ok')
    fig, ax = plt.subplots(1, 3, figsize=(14, 3.5))
    for a, col in zip(ax, ['age_group', 'gender', 'part']):
        (1 - allp.groupby(col)['kept'].mean()).plot(kind='bar', ax=a)
        a.set_ylabel('Elenme oranı')
        a.set_title(col)
    plt.tight_layout()
    plt.savefig(FIG_DIR / 'elenme_oranlari.png', dpi=200)
    plt.close()

def main():
    allp = pd.read_csv(SPLITS_DIR / 'processed_labels.csv')
    allp['age_group'] = allp['age_group'].astype(str)
    elenme_analizi(allp)
    ok = allp[allp['status'].fillna('').str.startswith('ok')].copy()
    ok['strata'] = ok['gender'].astype(str) + '_' + ok['age_group']
    cnt = ok['strata'].value_counts()
    print(cnt)
    assert cnt.min() >= 10, 'Küçük tabaka var: komşu yaş gruplarını birleştir'
    train, temp = train_test_split(ok, test_size=VAL_RATIO + TEST_RATIO,
                                   stratify=ok['strata'], random_state=SEED)
    val, test = train_test_split(temp, test_size=TEST_RATIO / (VAL_RATIO + TEST_RATIO),
                                 stratify=temp['strata'], random_state=SEED)
    parts = {'train': train, 'val': val, 'test': test}
    for k, v in parts.items():
        v['split'] = k
    assert not (set(train.img_id) & set(val.img_id))
    assert not (set(train.img_id) & set(test.img_id))
    assert not (set(val.img_id) & set(test.img_id))
    for k, v in parts.items():
        v.drop(columns=['strata']).to_csv(SPLITS_DIR / (k + '.csv'), index=False)
        print(k, len(v))
    both = pd.concat(parts.values()).drop(columns=['strata'])
    both.to_csv(SPLITS_DIR / 'all_splits.csv', index=False)
    # Denge kontrolleri: yalnızca kontrol, tabakalamaya katılmaz
    ctrl = []
    for col in ['part', 'align_method', 'low_res', 'multi_face_resolved', 'race', 'gender']:
        t = pd.crosstab(both['split'], both[col], normalize='index')
        t.columns = [col + '=' + str(c) for c in t.columns]
        ctrl.append(t)
    c = pd.concat(ctrl, axis=1)
    c.to_csv(SPLITS_DIR / 'denge_kontrol.csv')
    print(c.round(3).T)

if __name__ == '__main__':
    main()