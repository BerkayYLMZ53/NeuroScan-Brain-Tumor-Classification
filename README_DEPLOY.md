# NeuroScan

YBS469 dersi için geliştirilen bu Streamlit uygulaması, Custom CNN ve MobileNetV2 ile dört sınıflı beyin MR sınıflandırmasını gösterir. Aynı görüntünün tahminlerini karşılaştırabilir, test metriklerini, hata matrislerini ve eğitim eğrilerini inceleyebilirsiniz.

## Yerel çalıştırma

Python 3.11 veya 3.12 kullanın.

```sh
python -m pip install -r requirements.txt
python -m streamlit run app.py
```

Model ağırlıkları ve eğitim günlükleri yayına ayrılan ZIP içindedir. Yerel örnek seçimini etkinleştirmek için kendi `Brain_Tumor_Dataset.zip` dosyanızı uygulama dizinine yerleştirebilirsiniz. Yayında MR görüntüleri dosya yükleyerek denenebilir.

## Streamlit Community Cloud

Dağıtım için bu deponun `main` dalını ve `app.py` dosyasını seçin. Python 3.12 kullanın.

Uygulama eğitim ve araştırma amaçlıdır. Tahmin çıktıları tıbbi tanı için kullanılmaz.
