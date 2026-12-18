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
