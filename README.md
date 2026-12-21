# GameInsight
Steam oyun verileriyle sınıflandırma, kümeleme ve birliktelik analizi için Türkçe Streamlit uygulaması.

## Kurulum
Python 3.12 ile PowerShell içinde:

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m streamlit run app.py
.\.venv\Scripts\python.exe -m pytest -q
```

## GitHub üzerinden kurulum
Depo klonlandıktan sonra bağımlılıkları kurun. Veri dosyası boyutu nedeniyle depoya eklenmez. Kaggle verisini indirmek için aşağıdaki komutu çalıştırın.

```powershell
.\.venv\Scripts\python.exe scripts/download_data.py
```

İndirme başarısız olursa Kaggle sayfasından steam.csv dosyasını indirip data/raw/ içine koyabilirsiniz.

## Veri
Kaynak [Kaggle Steam Store Games](https://www.kaggle.com/datasets/nikdavis/steam-store-games). Kaggle steam.csv dosyasını indirme betiğiyle edinebilirsiniz. Başka bir CSV dosyasını data/raw içine koyun veya sol menüden yükleyin. Gerekli sütunlar appid, name, positive_ratings, negative_ratings, price, genres, platforms ve categories. required_age ve achievements eksikse sıfır kullanılır. Farklı sütun adları için CSV başlıklarını uyarlayın. Uygulama veri yokken sonuç üretmez.

## Yöntem
Pozitif oran pozitif yorumların toplam yorumlara bölümüdür. Varsayılan eşikler 0,60 ve 0,85, minimum yorum sayısı 20'dir. Eşikler arayüzden değiştirilebilir. Yorumlar, sahip sayısı ve oynama süresi girdi değildir. Veri sabit tohumla %75/%25 sınıflı bölünür. Dönüşümler yalnızca eğitim kümesine uydurulur. Karşılaştırmalar en fazla 3000 kayıtlık sınıflı örneklem kullanır. Precision, recall ve F1 macro ortalamadır.

ID3 eğitim çeyreklikleriyle ayrıklaştırılmış özelliklerde bilgi kazancı ve çok dallı bölünme kullanır. C4.5 öğretim sürümü kazanç oranıyla ikili eşik arar. Budama ve özgün C4.5'in tüm sezgiselleri uygulanmaz. Gini safsızlık azalmasını, Twoing sınıf dağılımlarının farkına dayalı ikili skoru kullanır. Sürekli eşik araması en fazla 25 yüzdelik noktasıyla sınırlandırılır. KNN ölçeklenmiş uzaklık, Random Forest rastgele ağaç topluluğu, XGBoost ardışık güçlendirme kullanır.

Kümeleme en fazla 1500 rastgele kayıt üzerinde çalışır. Single Linkage Öklid uzaklığı kullanır. Grafikler PCA ile iki boyuta indirgenir. Apriori en fazla 10000 kayıt ve üç öğeli kümelerle sınırlıdır. Bu sınırlar hesaplama maliyetini azaltır. Sonuçlar örnekleme bağlıdır.

## Dosyalar
- app.py: arayüz ve dışa aktarım
- gameinsight/data.py: doğrulama, temizleme ve özellikler
- gameinsight/trees.py: öğretim ağaçları ve bölünme hesapları
- gameinsight/models.py: dönüşümler, eğitim ve değerlendirme
- gameinsight/analysis.py: kümeleme ve Apriori
- tests/: matematik, eğitim ve analiz testleri

Deney raporları oturum boyunca tutulur ve JSON veya CSV olarak indirilebilir. Testlerde üretilen küçük veri yalnızca test amaçlıdır.

## Doğrulama
17 test geçti. Streamlit ekranları, gerçek veri üzerinde Random Forest tahmini, ID3 laboratuvarı ve Gini/KNN karşılaştırması kontrol edildi. Küçük test verisindeki tekrarlı özellikler K-Means uyarıları üretebilir. MLxtend ve pandas sürümlerinden kaynaklanan çalışma zamanı ve gelecek sürüm uyarıları görüldü.
Modeller oturum içindeki çalıştırma sırasında eğitilir. Kalıcı model dosyası oluşturulmaz. Veri ve yerel Python ortamı sürüm kontrolüne dahil edilmez.
