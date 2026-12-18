import pandas as pd, numpy as np, cv2
import matplotlib.pyplot as plt
from config import *

FIG_DIR.mkdir(parents=True, exist_ok=True)
df = pd.read_csv(SPLITS_DIR / 'processed_labels.csv')

plt.figure(figsize=(6, 3.5))
df['rot_angle_deg'].dropna().hist(bins=50)
plt.xlabel('Hizalama öncesi göz çizgisi açısı (derece)')
plt.ylabel('Görüntü')
plt.tight_layout()
plt.savefig(FIG_DIR / 'rotasyon_acisi.png', dpi=200)
plt.close()

plt.figure(figsize=(6, 3.5))
df['status'].value_counts().plot(kind='bar')
plt.ylabel('Görüntü')
plt.tight_layout()
plt.savefig(FIG_DIR / 'status_dagilimi.png', dpi=200)
plt.close()

df.boxplot(column='face_px', by='part', figsize=(5, 4))
plt.suptitle('')
plt.ylabel('Yüz küçük kenarı (px)')
plt.tight_layout()
plt.savefig(FIG_DIR / 'yuz_boyutu_part.png', dpi=200)
plt.close()

s = df[df['status'] == 'ok_aligned'].sample(8, random_state=SEED)
fig, ax = plt.subplots(2, 8, figsize=(16, 4.4))
for i, (_, r) in enumerate(s.iterrows()):
    ax[0, i].imshow(cv2.cvtColor(cv2.imread(str(ROOT / r['path'])), cv2.COLOR_BGR2RGB))
    ax[1, i].imshow(cv2.cvtColor(cv2.imread(str(ROOT / r['master_path'])), cv2.COLOR_BGR2RGB))
    ax[0, i].axis('off')
    ax[1, i].axis('off')
ax[0, 0].set_title('Ham (üst) / Master (alt)', fontsize=8)
plt.tight_layout()
plt.savefig(FIG_DIR / 'once_sonra.png', dpi=200)
plt.close()