<div align="center">

# SentinelLab

### TON_IoT Ağ Trafiğinde Makine Öğrenmesi ile Saldırı Tespiti ve Trafik Davranışı Analizi

**Ağ trafiği sınıflandırma · Saldırı türü tespiti · Davranışsal kümeleme · CSV analiz arayüzü**

<br>

**Geliştirici:**Ömer Cengiz
**Veri Seti:** [TON_IoT – UNSW Research](https://research.unsw.edu.au/projects/toniot-datasets)

</div>

---

## İçindekiler

- [1. Proje Özeti](#1-proje-ozeti)
- [2. Projenin Amaçları](#2-projenin-amaclari)
- [3. Veri Seti](#3-veri-seti)
- [4. Veri Ön İşleme ve Özellik Mühendisliği](#4-veri-on-isleme-ve-ozellik-muhendisligi)
- [5. Makine Öğrenmesi Yöntemleri](#5-makine-ogrenmesi-yontemleri)
- [6. Deneysel Sonuçlar](#6-deneysel-sonuclar)
- [7. Streamlit Arayüzü](#7-streamlit-arayuzu)
- [8. Teknolojiler](#8-teknolojiler)
- [9. Proje Klasör Yapısı](#9-proje-klasor-yapisi)
- [10. Kurulum](#10-kurulum)
- [11. Çalıştırma](#11-calistirma)
- [12. Sınırlılıklar ve Gelecek Çalışmalar](#12-sinirliliklar-ve-gelecek-calismalar)
- [13. Veri Seti Kaynağı](#13-veri-seti-kaynagi)

---

## 1. Proje Özeti

SentinelLab, ağ trafiği kayıtlarını makine öğrenmesi yöntemleriyle analiz ederek normal ve saldırı trafiğini tespit etmeyi, saldırı türlerini sınıflandırmayı ve trafik davranışlarını kümeleme yöntemleriyle incelemeyi amaçlayan bir siber güvenlik projesidir.

Projede UNSW Canberra tarafından yayımlanan TON_IoT veri setinin ağ trafiği bölümü kullanılmıştır. İkili sınıflandırma, çok sınıflı sınıflandırma ve kümeleme deneylerine ek olarak, eğitilmiş modellerle CSV dosyaları üzerinde tahmin yapılmasını sağlayan bir Streamlit arayüzü geliştirilmiştir.

> **Projenin temel iş akışı:** Veri hazırlama → Model eğitimi ve değerlendirme → Trafik tahmini → Sonuçların görselleştirilmesi

---

## 2. Projenin Amaçları

- Ağ trafiğindeki normal ve saldırı kayıtlarını tespit etmek.
- Saldırı türlerini çok sınıflı sınıflandırma ile belirlemek.
- Farklı sınıflandırma algoritmalarının performanslarını karşılaştırmak.
- Veri dengesizliğinin model performansına etkisini incelemek.
- Kümeleme algoritmalarıyla ağ trafiğindeki davranış gruplarını keşfetmek.
- Model sonuçlarını uygun performans metrikleriyle değerlendirmek.
- Eğitilmiş modelleri yeni CSV dosyaları üzerinde kullanabilen bir arayüz sunmak.

## 3. Veri Seti

Projede [UNSW Canberra TON_IoT veri setinin](https://research.unsw.edu.au/projects/toniot-datasets) ağ trafiği bölümü kullanılmıştır.

| Bilgi | Değer |
|---|---:|
| Kullanılan dosya | `train_test_network.csv` |
| Başlangıç kayıt sayısı | 211.043 |
| Ham sütun sayısı | 44 |
| İkili hedef değişken | `label` |
| Çok sınıflı hedef değişken | `type` |

Ham veri dosyası GitHub deposuna eklenmez. Veri setini resmî kaynaktan edindikten sonra aşağıdaki konuma yerleştirin:

```text
data/
└── raw/
    └── ton_iot/
        └── network/
            └── train_test_network.csv
```

## 4. Veri Ön İşleme ve Özellik Mühendisliği

Veri hazırlama aşamasında aşağıdaki işlemler gerçekleştirilmiştir:

- Eksik ve geçersiz değerlerin incelenmesi.
- Tekrarlanan kayıtların belirlenmesi ve temizlenmesi.
- Kategorik verilerin düzenlenmesi.
- Yüksek oranda boş değer içeren özelliklerin değerlendirilmesi.
- Yeni ağ trafiği özelliklerinin oluşturulması.
- Gereksiz ve yüksek korelasyonlu özelliklerin çıkarılması.
- Eğitim ve test verilerinin ayrılması.

### Oluşturulan özellikler

| Özellik | Açıklama |
|---|---|
| `total_bytes` | Kaynak ve hedef yönündeki toplam veri miktarı |
| `total_packets` | Kaynak ve hedef yönündeki toplam paket sayısı |
| `packet_ratio` | Kaynak ve hedef paket sayısı oranı |
| `byte_ratio` | Kaynak ve hedef veri miktarı oranı |
| `bytes_per_second` | Saniye başına veri miktarı |
| `src_packet_share` | Kaynak paketlerin toplam paketlere oranı |
| `duration_zero` | Süresi sıfır veya negatif olan kayıt göstergesi |
| `log_total_bytes` | Toplam veri miktarının logaritmik dönüşümü |
| `log_total_packets` | Toplam paket sayısının logaritmik dönüşümü |
| `log_bytes_per_second` | Saniye başına veri miktarının logaritmik dönüşümü |

`avg_packet_size` özelliği, `total_bytes` ile çok yüksek korelasyon gösterdiği (Spearman 0.994) için model özelliklerinden çıkarılmıştır.

### Tekrarlanan kayıtların temizlenmesi

| İşlem | Kayıt sayısı |
|---|---:|
| Başlangıç | 211.043 |
| Temizleme sonrası | 190.460 |
| Çıkarılan tekrarlı kayıt | 20.583 |

Tekrarlanan kayıt grupları hedef etiketleri açısından da incelenmiş; aynı özelliklere sahip kayıtlar arasında çelişkili `label` veya `type` değerine rastlanmamıştır.

### Eğitim-test ayrımı

Veri, çok sınıflı hedef değişkene göre tabakalı olarak %80 eğitim ve %20 test şeklinde ayrılmıştır. İkili ve çok sınıflı sınıflandırmada aynı kayıt bölünmesi kullanılmıştır.

| Bölüm | Kayıt sayısı |
|---|---:|
| Eğitim | 152.368 |
| Test | 38.092 |
| **Toplam** | **190.460** |

## 5. Makine Öğrenmesi Yöntemleri

### 5.1. Sınıflandırma

Projede iki sınıflandırma problemi ele alınmıştır.

**İkili sınıflandırma**

- Normal trafik: `0`
- Saldırı trafiği: `1`

**Çok sınıflı sınıflandırma**

Veri setindeki 10 trafik sınıfı kullanılmıştır: Normal, Backdoor, DDoS, DoS, Injection, MITM, Password, Ransomware, Scanning ve XSS.

**Karşılaştırılan algoritmalar**

- Logistic Regression
- Random Forest

**Denenen veri dengeleme yaklaşımları**

- Baseline
- Class Weight
- Random Over Sampling

Model seçimi doğrulama verisi üzerinden yapılmış, nihai test kümesi model seçimi sırasında kullanılmamıştır.

**Seçilen nihai modeller**

| Problem | Algoritma | Yaklaşım |
|---|---|---|
| İkili sınıflandırma | Random Forest | Baseline |
| Çok sınıflı sınıflandırma | Random Forest | Class Weight (`balanced`) |

Her iki nihai model de 120 ağaç ve `random_state=42` ile yapılandırılmıştır.

### 5.2. Kümeleme

Ağ trafiği kayıtlarındaki benzer davranış gruplarını incelemek için K-Means (MiniBatchKMeans) ve DBSCAN algoritmaları kullanılmıştır.

**K-Means parametreleri**

| Parametre | Değer |
|---|---:|
| Küme sayısı | 7 |
| `batch_size` | 4096 |
| `n_init` | 10 |
| `max_iter` | 150 |
| `random_state` | 42 |

**DBSCAN parametreleri**

| Parametre | Değer |
|---|---:|
| `eps` | 1.4 |
| `min_samples` | 10 |
| Mesafe ölçütü | Euclidean |

K-Means eğitim verisinin tamamında çalıştırılmıştır. DBSCAN deneyleri hesaplama maliyetini kontrol etmek için eğitim verisinden seçilen 5.000 kayıtlık örnek üzerinde gerçekleştirilmiştir.

**Kümeleme sonuçları**

| Algoritma | Silhouette | ARI | NMI |
|---|---:|---:|---:|
| K-Means | 0.7485 | 0.2325 | 0.4467 |
| DBSCAN (`eps=1.4`) | 0.6692 | 0.3671 | 0.6442 |

**Değerlendirme notları**

- DBSCAN için Silhouette hesaplanırken gürültü olarak işaretlenen kayıtlar (`-1`) hariç tutulmuştur.
- ARI ve NMI hesaplamalarında bütün örnek kayıtlar kullanılmıştır.
- Bu nedenle DBSCAN ve K-Means Silhouette değerleri tamamen eşdeğer koşullarda hesaplanmamıştır.
- K-Means ve DBSCAN sonuçları gerçek sınıflarla birebir eşleşen küme sayıları olarak yorumlanmamalıdır.
- DBSCAN parametre değerlendirmesinde ARI ve NMI sonuçlarından da yararlanılmıştır. Bu nedenle parametre seçimi tamamen etiketlerden bağımsız değildir.

## 6. Deneysel Sonuçlar

Sonuçlar, ayrılmış 38.092 kayıtlık nihai test kümesinde kaydedilmiş modellerin değerlendirilmesiyle elde edilmiştir.

### 6.1. İkili sınıflandırma

| Metrik | Test sonucu |
|---|---:|
| Accuracy | **0.9986** |
| Macro Precision | 0.9982 |
| Macro Recall | 0.9976 |
| Macro F1-score | 0.9979 |

**Confusion Matrix**

```text
                 Tahmin
               0       1
Gerçek 0     8370      35
Gerçek 1       20   29667
```

<p align="center">
  <img src="docs/figures/binary_classification_metrics.png" alt="Binary classification metrics" width="82%">
</p>

### 6.2. Çok sınıflı sınıflandırma

| Metrik | Test sonucu |
|---|---:|
| Accuracy | **0.9864** |
| Macro Precision | 0.9592 |
| Macro Recall | 0.9703 |
| Macro F1-score | 0.9643 |

**MITM sınıfının test sonuçları**

| Metrik | Test sonucu |
|---|---:|
| Precision | 0.71 |
| Recall | 0.83 |
| F1-score | 0.77 |
| Support | 208 |

MITM sınıfının örnek sayısı diğer sınıflara göre düşüktür ve sınıf bazlı sonuçları diğer saldırı türlerinden daha zayıftır. Bu durum sonuçlar yorumlanırken dikkate alınmalıdır.

<p align="center">
  <img src="docs/figures/multiclass_classification_metrics.png" alt="Multiclass classification metrics" width="82%">
</p>

### 6.3. Kümeleme görselleri

**K-Means**

<p align="center">
  <img src="docs/figures/kmeans_cluster_sizes.png" alt="K-Means cluster sizes" width="82%">
</p>

<p align="center">
  <img src="docs/figures/kmeans_cluster_type_heatmap.png" alt="K-Means cluster type heatmap" width="82%">
</p>

**DBSCAN**

<p align="center">
  <img src="docs/figures/dbscan_cluster_sizes.png" alt="DBSCAN cluster sizes" width="82%">
</p>

<p align="center">
  <img src="docs/figures/dbscan_cluster_type_heatmap.png" alt="DBSCAN cluster type heatmap" width="82%">
</p>

<p align="center">
  <img src="docs/figures/dbscan_cluster_noise_distribution.png" alt="DBSCAN noise distribution" width="82%">
</p>

## 7. Streamlit Arayüzü

Proje, eğitilmiş modelleri kullanarak CSV dosyaları üzerinde tahmin yapılmasını sağlayan bir Streamlit arayüzü içerir.

**Arayüz özellikleri**

- CSV dosyası yükleme.
- Her kayıt için normal trafik veya saldırı tahmini.
- Saldırı olarak sınıflandırılan kayıtlar için saldırı türü tahmini.
- Normal ve saldırı kayıtlarının sayısal özeti.
- Trafik sınıfları ve saldırı türleri için dağılım grafikleri.
- Tahmin sonuçlarını sınıfa göre filtreleme.
- Tahmin sonuçlarını CSV olarak indirme.

> **Veri uyumluluğu:** Arayüz, projede kullanılan TON_IoT ağ özellikleriyle uyumlu CSV şemasını bekler. Herhangi bir kaynaktan gelen ağ CSV dosyasının doğrudan uyumlu olduğu varsayılmamalıdır. Farklı veri kaynakları için sütun eşleştirme ve ön işleme uyarlaması gerekebilir.

Uygulama, `data/processed/final_models.joblib` dosyasında bulunan eğitilmiş modelleri kullanır; arayüz her çalıştırıldığında yeniden eğitim yapmaz.

## 8. Teknolojiler

| Teknoloji | Kullanım amacı |
|---|---|
| Python | Programlama dili |
| Pandas | Veri işleme |
| NumPy | Sayısal işlemler |
| SciPy | Bilimsel ve sayısal işlemler |
| Scikit-learn | Makine öğrenmesi ve değerlendirme |
| Imbalanced-learn | Veri dengeleme |
| Joblib | Eğitilmiş modelleri kaydetme ve yükleme |
| Streamlit | Kullanıcı arayüzü |
| Matplotlib | Grafik oluşturma |
| Seaborn | Veri görselleştirme |
| Jupyter / IPykernel | Notebook ortamı |
| Pytest | Otomatik testler |

## 9. Proje Klasör Yapısı

```text
SentinelLab/
├── app.py
├── data/
│   ├── raw/
│   │   └── ton_iot/
│   │       └── network/
│   │           └── train_test_network.csv   # Kullanıcı tarafından edinilir
│   ├── interim/
│   └── processed/
│       ├── classification_artifacts.joblib # Notebook ile oluşturulur
│       └── final_models.joblib              # Notebook ile oluşturulur
├── docs/
│   ├── dataset_reference/
│   │   ├── Network Features-Description.xlsx
│   │   └── Statistics of Network Records.xlsx
│   └── figures/
│       ├── binary_classification_metrics.png
│       ├── multiclass_classification_metrics.png
│       ├── kmeans_cluster_sizes.png
│       ├── kmeans_cluster_type_heatmap.png
│       ├── dbscan_cluster_sizes.png
│       ├── dbscan_cluster_type_heatmap.png
│       └── dbscan_cluster_noise_distribution.png
├── notebooks/
│   ├── 00_tum_kodlar.ipynb
│   ├── 01_veri_tanima.ipynb
│   ├── 02_veri_hazirlama.ipynb
│   ├── 03_siniflandirma.ipynb
│   └── 04_kumeleme.ipynb
├── src/
│   ├── data_processing/
│   │   └── data_loader.py
│   ├── feature_engineering/
│   │   └── feature_engineering.py
│   ├── models/
│   │   ├── classification.py
│   │   ├── clustering.py
│   │   └── prediction.py
│   └── evaluation/
│       └── evaluation.py
├── tests/
│   └── test_sentinelleb.py
├── .gitignore
├── requirements.txt
└── README.md
```

> `.venv`, `__pycache__` ve geçici çalışma dosyaları Git deposuna eklenmemelidir.

## 10. Kurulum

### 10.1. Depoyu klonlama

Aşağıdaki komutta `<REPOSITORY_URL>` alanını GitHub depo adresinizle değiştirin:

```bash
git clone <REPOSITORY_URL>
cd SentinelLab
```

### 10.2. Sanal ortam oluşturma

**Windows PowerShell**

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
```

### 10.3. Bağımlılıkları yükleme

```bash
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

## 11. Çalıştırma

### 11.1. Veri setini yerleştirme

TON_IoT ağ veri setini [resmî kaynaktan](https://research.unsw.edu.au/projects/toniot-datasets) edinin. `train_test_network.csv` dosyasını şu konuma yerleştirin:

```text
data/raw/ton_iot/network/train_test_network.csv
```

Ham veri dosyaları Git deposuna dahil edilmez. Veri dosyasının her yeni kurulumda kullanıcı tarafından edinilmesi gerekir.

### 11.2. Modelleri oluşturma

Eğitilmiş model ve ara çıktı dosyaları aşağıdaki notebook'lar çalıştırılarak oluşturulur:

| Notebook | Üretilen dosya |
|---|---|
| `02_veri_hazirlama.ipynb` | `data/processed/classification_artifacts.joblib` |
| `03_siniflandirma.ipynb` | `data/processed/final_models.joblib` |

Streamlit uygulamasını çalıştırmak için `data/processed/final_models.joblib` dosyasının mevcut olması gerekir. Model dosyası henüz oluşturulmadıysa veri setini edinin ve ilgili notebook'ları sırasıyla çalıştırın.

### 11.3. Streamlit arayüzünü başlatma

Proje ana dizininde ve sanal ortam aktifken:

```powershell
python -m streamlit run app.py
```

Tarayıcıda açılan yerel uygulamaya CSV dosyanızı yükleyin ve **Ağ Trafiğini Analiz Et** düğmesine basın. Tahmin sonuçları arayüzden görüntülenebilir ve CSV olarak indirilebilir.

### 11.4. Notebook çalışmalarını çalıştırma

Veri hazırlama ve deneyleri yeniden üretmek için notebook'ları sırasıyla çalıştırın:

1. `01_veri_tanima.ipynb`
2. `02_veri_hazirlama.ipynb`
3. `03_siniflandirma.ipynb`
4. `04_kumeleme.ipynb`

`00_tum_kodlar.ipynb`, önceki çalışmaların bir arada tutulduğu notebook'tur; normal çalışma sırasına dahil değildir.

### 11.5. Otomatik testleri çalıştırma

```bash
python -m pytest tests -v
```

## 12. Sınırlılıklar ve Gelecek Çalışmalar

Bu projede elde edilen sonuçlar, kullanılan TON_IoT veri seti ve mevcut eğitim-test ayrımı kapsamında değerlendirilmelidir. Farklı ağ ortamlarında, farklı zaman aralıklarında veya bağımsız bir veri setinde genelleme performansı henüz doğrulanmamıştır.

Ayrıca Streamlit arayüzünün mevcut sürümü TON_IoT veri şemasına uygun CSV dosyalarını hedefler. Farklı ağ kaynaklarından gelen dosyaların analizi için veri alanlarının eşleştirilmesi ve ön işleme adımlarının uyarlanması gerekir.

**Gelecekte gerçekleştirilebilecek çalışmalar**

- Farklı ağ veri setleri üzerinde dış doğrulama.
- Zamana dayalı eğitim-test ayrımı.
- MITM başta olmak üzere az örnekli sınıflar için hata analizinin ve performansın iyileştirilmesi.
- Model açıklanabilirliği yöntemlerinin uygulama arayüzüne eklenmesi.
- Farklı ağ veri kaynakları için sütun eşleştirme ve veri uyarlama katmanının geliştirilmesi.
- Gerçek zamanlı ağ trafiği akışının analiz edilmesi.

## 13. Veri Seti Kaynağı

**TON_IoT Datasets – UNSW Canberra**
[Resmî veri seti sayfası](https://research.unsw.edu.au/projects/toniot-datasets)

Veri setini kullanan kişiler, veri sağlayıcısının belirttiği kullanım koşullarına ve akademik atıf gerekliliklerine uymalıdır.

---

<div align="center">

**SentinelLab**
*Network Intrusion Detection and Traffic Behaviour Analysis*

</div>

## Application Preview

![SentinelLab Application](docs/figures/app_screenshot.png)
