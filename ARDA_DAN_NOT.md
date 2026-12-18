README.md'ye en başından beri ne yazmam gerekiyorsa yazmadım. yazmam belirtmem gereken şeylerin hepsini kopyala yapıştır şeklinde yaz. belirtilmesi gereken bilgilerin nerede bulunduklarını da yaz iletiyim ona göre eklersin. 

Drive'a yüklenen zipler README'ye eklenecek.

zipleri sil




data\interim\sheet_master.jpg

23.770 görüntüyü baştan koşmana gerek yok. %98 elle doğruluk oranı klasik Haar cascade için gayet yüksek ve tam da raporda / sunumda göstermek için altın değerinde bir bulgu.

İki seçeneğin var:

    Olduğu gibi devam et (önerilen):
    Bu sheet_master.jpg görselini ve %2'lik yanlış pozitif oranını (özellikle o sağ alt köşedeki komik örneği) sunumda ve raporda "Klasik Haar cascade'in gölge/simetri kaynaklı yanlış pozitif sınırı" diye doğrudan anlatabilirsin; hoca bu tarz gerçek hata analizlerini çok sever.

    İlla o tarz yanlışları elemek istiyorsan:
    split_data.py çalışmadan önce processed_labels.csv içinde o img_id'yi bulup status'ünü manuel olarak skipped_false_positive yapabilirsin (sadece bilinen birkaç hatalı satırı temizlemiş olursun).
 ------------------------------------------------------------------------
outputs\figures

 Sayı olarak Üye 5-6’ya ver: status kırılımı, eye_reason kırılımı (goz_yok, aci, mesafe), multi_face_resolved ve low_res sayıları, part bazında face_px medyanı, aşama bazlı ms ve toplam süre.
 
 Dikkat edilecekler
• Çoklu işlemde ana işlem + çocuk işlemlerin toplam RAM’i peak_ram_total_mb olarak kaydedilir. Raporda bunu açıkla.
• Master PNG kayıpsızdır ama kaynak zaten JPEG’dir, JPEG artıkları master’da kalır. Raporda belirt.

------------------------------------------------------------------------


"Gün 2-3: align, preprocess, pilot"

(Not: Gönderdiğin 3 madde kod yazma görevi değil, raporda belirteceğin kurallardır—master'a CLAHE uygulanmadı, kaynak JPEG olduğu için JPEG artıkları kalır, ok_unaligned için loader'da only_aligned seçeneği olacak.)

------------------------------------------------------------------------

outputs\figures\elenme_oranlari.png — Rapora Yazabileceğin Bulgular

* Yaş grubu (age_group): En yüksek elenme 0–12 yaş (~%16) ve 66+ yaş (~%12) gruplarında; en düşük elenme ise 36–50 yaş (~%4,5) grubunda. (Klasik Haar cascade yetişkin yüzlerinde daha iyi çalışıyor, bebek/çocuk ve yaşlı yüz hatlarında daha fazla kaçırıyor — sorumlu yapay zekâ bölümü için çok net bir bulgu.)

* Cinsiyet (gender): İki grupta da elenme oranı birbirine çok yakın (~%8,2 vs ~%9,0), belirgin bir yanlılık yok.

* Part: part1 (~%10) > part2 (~%7,7) > part3 (~%7,0).

** UTKFace’te kişi kimliği yok, aynı kişinin farklı fotoğrafları farklı kümelere düşebilir. Bunu sınırlılık olarak yaz.