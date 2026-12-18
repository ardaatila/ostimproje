1.  Tek master paket (192×192 PNG), tek split (70/15/15, seed=42). Herkes aynı dosyalardan okur.
2.  Hız, bellek ve doğruluk ölçümlerinde aynı sabit benchmark_subset.csv (test’ten 1.000 görüntü).
3.  Normalizasyon istatistikleri (mean, std) yalnızca train’den hesaplanır.
4.  Veri artırma yalnızca train’de ve model tarafında yapılır. Val ve test’e dokunulmaz.
5.  Modeller arasında değişebilecek tek şey, belgelenmiş dönüşümlerdir (gri/RGB, boyut, CLAHE açık/kapalı).
6.  Hedefler: yaş (regresyon ve yaş grubu) ve cinsiyet. race yalnızca metadata.
7.  Dönüşüm sırası: yeniden boyutlandırma, CLAHE (isteğe bağlı), gri dönüşüm, normalizasyon.