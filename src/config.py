from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RAW_DIR = ROOT / 'data' / 'raw' / 'UTKface_int'
INTERIM_DIR = ROOT / 'data' / 'interim'
MASTER_DIR = ROOT / 'data' / 'processed' / 'master192'
ROBUST_DIR = ROOT / 'data' / 'processed' / 'test_robust'
CACHE_DIR = ROOT / 'data' / 'cache'
SPLITS_DIR = ROOT / 'data' / 'splits'
ASSETS_DIR = ROOT / 'data' / 'assets'
FIG_DIR = ROOT / 'outputs' / 'figures'

MASTER_SIZE = 192
SEED = 42
VAL_RATIO = 0.15
TEST_RATIO = 0.15

AGE_BINS = [0, 12, 19, 35, 50, 65, 120]
AGE_LABELS = ['0-12', '13-19', '20-35', '36-50', '51-65', '66+']

# Başlangıç değerleri. Pilot (Adım 2) sonrası kesinleşir.
# DET = dict(max_side=1000, scale=1.1, min_neighbors=5, min_frac=0.08,
#           min_px=40, lowres_px=64, amb_ratio=0.7, chain=2)
DET = dict(max_side=1000, scale=1.1, min_neighbors=6, min_frac=0.05,
           min_px=40, lowres_px=64, amb_ratio=0.7, chain=2)