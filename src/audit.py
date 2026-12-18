import re, hashlib
import pandas as pd
from PIL import Image
from tqdm import tqdm
from config import *
from bench import PeakMem, StageTimer, save_run

PAT = re.compile(r'^([0-9]{1,3})_([01])_([0-4])_([0-9]{8,17})[.]jpg([.]chip[.]jpg)?$', re.I)

def md5(p, chunk=1 << 20):
    h = hashlib.md5()
    with open(p, 'rb') as f:
        while True:
            b = f.read(chunk)
            if not b:
                break
            h.update(b)
    return h.hexdigest()

def main():
    timer, rows, bad = StageTimer(), [], []
    files = sorted(p for p in RAW_DIR.rglob('*') if p.suffix.lower() == '.jpg')
    print('Dosya sayısı:', len(files))
    with PeakMem() as pm:
        for p in tqdm(files):
            part = p.relative_to(RAW_DIR).parts[0]
            m = PAT.match(p.name)
            if not m:
                bad.append(dict(filename=p.name, part=part, reason='ad_formati/eksik_etiket'))
                continue
            age, gender, race = int(m.group(1)), int(m.group(2)), int(m.group(3))
            if not 1 <= age <= 116:
                bad.append(dict(filename=p.name, part=part, reason='etiket_aralik_disi'))
                continue
            try:
                with timer.stage('baslik+verify'):
                    with Image.open(p) as im:
                        w, h, mode = im.width, im.height, im.mode
                        im.verify()
                with timer.stage('md5'):
                    digest = md5(p)
            except Exception as e:
                bad.append(dict(filename=p.name, part=part, reason='bozuk_dosya:' + str(e)))
                continue
            rows.append(dict(img_id=p.stem, filename=p.name, part=part,
                             path=p.relative_to(ROOT).as_posix(), age=age, gender=gender,
                             race=race, width=w, height=h, mode=mode,
                             megapixels=round(w * h / 1e6, 3),
                             file_kb=round(p.stat().st_size / 1024, 1), md5=digest))
    df = pd.DataFrame(rows)
    dup = df.duplicated('md5', keep='first')
    first = df.drop_duplicates('md5').set_index('md5')['filename']
    for _, r in df[dup].iterrows():
        bad.append(dict(filename=r.filename, part=r.part, reason='duplicate_of=' + first[r.md5]))
    df = df[~dup].reset_index(drop=True)
    assert df['img_id'].is_unique, 'Aynı ad farklı içerik: img_id basina part eki ekle'
    df['age_group'] = pd.cut(df['age'], AGE_BINS, labels=AGE_LABELS)
    INTERIM_DIR.mkdir(parents=True, exist_ok=True)
    df.to_csv(ROOT / 'data' / 'labels_raw.csv', index=False)
    pd.DataFrame(bad).to_csv(ROOT / 'data' / 'bad_files.csv', index=False)
    print(df.groupby('part')[['width', 'height', 'megapixels', 'file_kb']].describe().T)
    print(df.groupby('part')['gender'].value_counts(normalize=True))
    print(df['age_group'].value_counts().sort_index())
    print('geçerli:', len(df), ' kötü:', len(bad), ' toplam:', len(df) + len(bad))
    save_run('audit', dict(n_files=len(files), n_valid=len(df), n_bad=len(bad),
                           stages=timer.summary(), peak_ram_mb=round(pm.peak, 1)))

if __name__ == '__main__':
    main()