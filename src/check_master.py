import pandas as pd, cv2, numpy as np
from config import *

df = pd.read_csv(SPLITS_DIR / 'processed_labels.csv')
ok = df[df['status'].fillna('').str.startswith('ok')].sample(100, random_state=SEED)
tiles = [cv2.resize(cv2.imread(str(ROOT / p)), (128, 128)) for p in ok['master_path']]
rows = [np.hstack(tiles[i:i + 10]) for i in range(0, 100, 10)]
cv2.imwrite(str(INTERIM_DIR / 'sheet_master.jpg'), np.vstack(rows))