import pandas as pd
from sklearn.model_selection import train_test_split
from config import *

test = pd.read_csv(SPLITS_DIR / 'test.csv')
test['strata'] = test['gender'].astype(str) + '_' + test['age_group'].astype(str)
bench, _ = train_test_split(test, train_size=1000, stratify=test['strata'], random_state=SEED)
rob, _ = train_test_split(bench, train_size=500, stratify=bench['strata'], random_state=SEED)
bench.drop(columns='strata').to_csv(SPLITS_DIR / 'benchmark_subset.csv', index=False)
rob.drop(columns='strata').to_csv(SPLITS_DIR / 'robust_subset.csv', index=False)
print(len(bench), len(rob))