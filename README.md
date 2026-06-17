# BTK Akademi Datathon 2026 - Career Success Score Prediction

Bu proje, BTK Akademi Datathon 2026 kapsamında öğrenci performans verileri ve mentörlerin Türkçe geri bildirim yorumlarını kullanarak öğrencilerin **Kariyer Başarı Skorlarını** (`career_success_score`) tahmin etmek amacıyla geliştirilmiştir. 

Projede veri sızıntısı (leakage) olmayan, 5-Fold Stratified Çapraz Doğrulama (CV) yapısında eğitilmiş 5 modelli gelişmiş bir **Stacked Ensemble** mimarisi kullanılmıştır.

## 🚀 Proje Mimarisi ve Modelleme Detayları

### 1. Veri Temizliği (Outlier / Typo Analizi)
Eğitim setindeki mantıksal çelişkileri ve bariz veri girişi hatalarını (typo) gidermek amacıyla en yüksek karesel hataya sahip **36 aykırı değer** elenmiştir. Bu temizlik, veri setindeki gürültüyü (noise) temizleyerek modelin genelleyici gücünü artırmıştır.

### 2. Özellik Mühendisliği (Feature Engineering)
`src/preprocessing.py` içerisinde geliştirilen `Preprocessor` sınıfı şu özellikleri üretmektedir:
* **`master_v4` (Rank Composite):** Tüm teknik ve sosyal skorların OLS katsayılarına göre ağırlıklı sıralama birleşimi.
* **`kw_sentiment` (Duygu Skoru):** Türkçe mentör geri bildirim metinlerinde geçen "mükemmel", "yetersiz", "başarılı" gibi anahtar kelimelerin frekans tabanlı duygu ağırlığı.
* **`role_tech_alignment_score`:** Hedeflenen role (örn. AI Engineer, DevOps) göre teknik puanların (coding, ml, sql) uyumluluk derecesi.
* **`experience_composite`:** Müşteri projeleri, freelance projeler, hackathon ödülleri ve staj sürelerinin birleşimi.
* **Etkileşim Özellikleri (Interactions):** `cgpa_x_tier`, `technical_interview_score_x_coding`, `hr_x_tech_interview` vb.

### 3. Doğal Dil İşleme (NLP)
Türkçe yorumlardaki kelime ve kelime öbeklerinin doğrudan hedefe doğrusal etkisini yakalamak için seyrek metin modelleri tercih edilmiştir:
* Global kelime (word) ve karakter (char) bazlı **TF-IDF Vectorizer** modelleri.
* TF-IDF matrisleri üzerinden eğitilen ve OOF (Out-of-Fold) tahminleri ağaç modellerine meta-özellik olarak aktarılan **Ridge Regresyon** modelleri.

### 4. Tavan Etkisi (Ceiling Effect) Yönetimi
Veri setinde tam 100.0 başarı puanı alan öğrencilerin yoğunluğunu (%7.73) yönetmek amacıyla iki aşamalı bir yapı kurulmuştur:
1. Öğrencinin 100 puan alma olasılığını tahmin eden bir **CatBoost Classifier** eğitilmiştir.
2. Regresyon harmanlamasından çıkan skorlar, bu olasılık değerine göre dinamik olarak 100.0 sınırına doğru kaydırılmıştır (Post-Processing Shift).

### 5. Stacked Ensemble & Optuna
Modelleme sürecinde 5 farklı model birleştirilmiştir:
1. **LightGBM** (Meta-özellikler dahil)
2. **XGBoost** (Meta-özellikler dahil)
3. **CatBoost Tabular** (Meta-özellikler dahil)
4. **CatBoost Text** (Doğal metin desteği ve ham geri bildirim metinleri ile)
5. **Combined Ridge** (Tablo + metin TF-IDF birleşimi)

Harmanlama (blend) ağırlıkları ve post-processing shift parametreleri **Optuna** ile 3000 deneme boyunca optimize edilmiştir.

---

## 📁 Klasör Yapısı

```text
datathon-2026/
│
├── src/
│   ├── preprocessing.py     # Veri ön işleme, eksik veri doldurma ve özellik mühendisliği
│   ├── train.py             # 5-Fold CV stacked model eğitimi ve Optuna optimizasyonu
│   └── predict.py           # Eğitilen modellerle test_x.csv üzerinde tahmin üretme
│
├── models/                  # Eğitilen model pickle (.pkl) dosyaları
│
├── train.csv                # Yarışma eğitim veri seti
├── test_x.csv               # Yarışma test veri seti
├── submission.csv           # Üretilen nihai tahmin dosyası
└── README.md                # Proje genel dökümantasyonu
```

---

## 🛠️ Nasıl Çalıştırılır?

### Kurulum
Gerekli kütüphaneleri yükleyin:
```bash
pip install pandas numpy scikit-learn lightgbm xgboost catboost optuna scipy
```

### Model Eğitimi (Training)
Eğitimi başlatmak, modelleri kaydetmek ve optimal ağırlıkları bulmak için:
```bash
python src/train.py
```
*Eğitim sonunda elde edilen en iyi yerel çapraz doğrulama skoru: **Best CV MSE: 70.1974 (RMSE: 8.3784)***

### Tahmin Üretme (Prediction)
Eğitilen modellerle `submission.csv` dosyasını oluşturmak için:
```bash
python src/predict.py
```
Tahminler veri sızıntısı olmadan fold-by-fold ortalamayla üretilir ve otomatik olarak `submission.csv` dosyasına yazılır.
