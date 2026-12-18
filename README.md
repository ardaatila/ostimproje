## Veri Hazırlama (Arda)
Sıra: audit.py -> (pilot.py) -> preprocess.py -> split_data.py -> data_loader.py -> make_subsets.py -> degrade.py
Hazır veri (zip): <Drive linki>  ->  data/processed/ ve data/cache/ içine çıkarın
Yükleme: from data_loader import load_split
  X, df = load_split('train', size=128, grayscale=True)   # (N,128,128) uint8
  X, df = load_split('train', size=192)                   # (N,192,192,3) RGB uint8
Hedefler: age, gender. race yalnızca metadata, model girdisi veya hedefi DEĞİL.
Master: 192x192 PNG, gözler (67,73) ve (125,73) piksel civarında. 224 sürümü yeni bilgi eklemez.
Split: 70/15/15, seed=42, tabakalı (cinsiyet x yaş grubu), yalnızca ok_* durumlu görüntüler.
ok_aligned: gözlerle hizalanmış. ok_unaligned: göz bulunamadı, kare kırpılmış. only_aligned=True ile süzülebilir.