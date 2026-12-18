Aşağıdaki bloğun sağ üst köşesindeki **Kopyala** simgesine tıklayıp doğrudan `PILOT_KARAR.md` dosyanın içine yapıştırabilirsin:


# PILOT_KARAR.md — Pilot Test ve Parametre Seçim Kararı

## 1. Seçilen DET Değerleri ve Gerekçe
`src/config.py` içinde güncellenen değerler:

```python
DET = dict(max_side=1000, scale=1.1, min_neighbors=6, min_frac=0.05,
           min_px=40, lowres_px=64, amb_ratio=0.7, chain=2)

```

**Gerekçe:**

* `chain=2` (`haarcascade_frontalface_default` + `alt2`), `chain=1`'e göre `ms_median` süresinde belirgin bir kayıp yaratmadan (47,7 ms → 48,1 ms) `ok_total` oranını +%2,2 artırdı.
* `min_neighbors=6`, `min_neighbors=5`'e göre toplam kabul oranını neredeyse koruyarak (`%93,0` → `%92,8`) yanlış çoklu yüz elemelerini (`multi_skip`) yarı yarıya düşürdü (`%2,0` → `%1,0`) ve hizalanmış yüz oranını (`aligned`) en yüksek seviyeye (`%75,8`) çıkardı.
* `min_frac=0.05`, küçük yüzleri yakalarken `min_neighbors=6` ile birlikte arka plan gürültüsünü bastırdı.

## 2. Izgara Tablosunun Özeti (`pilot_grid.csv`, ilk 500 görüntü)

| chain | min_neighbors | min_frac | face_found | no_face | multi_skip | multi_resolved | aligned | ok_total | ms_median | ms_p95 |
|  ---  |      ---      |   ----   |   -----    |  -----  |    -----   |      -----     |  -----  |   -----  |   -----   | ------ |
|   2   |       5       |   0.05   |   0.950    |  0.050  |    0.020   |      0.134     |  0.754  |  *0.930* |   48.19   | 129.34 |
|  *2*  |      *6*      |  *0.05*  |  *0.938*   | *0.062* |   *0.010*  |     *0.112*    | *0.758* |  *0.928* |  *48.08*  |*141.40*|
|   2   |       3       |   0.08   |   0.964    |  0.036  |    0.038   |      0.184     |  0.740  |   0.926  |   43.77   | 95.69  |
|   2   |       6       |   0.08   |   0.934    |  0.066  |    0.010   |      0.098     |  0.758  |   0.924  |   45.89   | 111.44 |
|   1   |       5       |   0.05   |   0.936    |  0.064  |    0.020   |      0.134     |  0.750  |   0.916  |   49.95   | 132.05 |

## 3. Part Bazında Oranlar

`config.DET` güncellenip 1.000 görüntülük final pilot (`pilot.py`) çalıştırıldığında terminal çıktısındaki `by_part` tablosu buraya eklenecektir.

## 4. Elle Doğruluk Oranı (Contact Sheet İncelemesi)

* **`sheet_aligned.jpg` (40 görüntü):** 40/40 doğru kişi (%100). Yeşil kutular yüzü ve göz bölgesini kapsıyor.
* **`sheet_multi_face.jpg` (19 görüntü):** ~4 görüntü gerçekten çoklu/belirsiz yüz; ~15 görüntüde tek baskın yüz olmasına rağmen arka plan/doku yanlış pozitif olarak yakalanmış (`min_neighbors=6` ile azaltıldı).
* **`sheet_no_face.jpg` (40 görüntü):** Görüntülerin tamamına yakınında gerçek yüz mevcut. Kaçırma nedenleri: yan profil, baş eğikliği, bebek yüzleri, el/nesne ile kısmi kapanma ve düşük kontrast/gölge.

## 5. Eleme Politikası

Bölüm 4.1 tablosu aynen korunmuştur:

* Decode hatası -> `skipped_unreadable`
* 0 yüz -> `skipped_no_face`
* 1 yüz -> `ok_*`
* Çoklu yüz, baskın kişi var -> skor = `alan * (1 - merkeze uzaklık)`, `multi_face_resolved=1`
* İkinci skor > `0.7 * birinci_skor` -> `skipped_multi_face`
* Yüz < 64 px -> `low_res=1` (tutulur)

## 6. `amb_ratio` Kalibrasyonu

`amb_ratio=0.7` değeri korundu. Çoklu yüz elemesindeki yanlış pozitiflerin temel kaynağı `amb_ratio` değil `min_neighbors=5` iken üretilen küçük yanlış kutular olduğu için `min_neighbors=6`'ya çekildi.

## 7. Yedek Dedektör Kararı

Seçilen ayarlarda `no_face` oranı **%6,2** olarak ölçüldü. Bu değer %10 eşiğinin altında kaldığı için ve ders klasik görüntü işleme odaklı olduğu için **yedek DNN (YuNet) kullanılmayacak**, ana hat saf Haar cascade olarak kalacaktır.