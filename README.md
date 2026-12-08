# NeuroScan

**Custom CNN ve MobileNetV2 ile beyin MR görüntülerinin dört sınıfa ayrılması**

NeuroScan, YBS469 Yapay Zekâ ve Uygulamaları dersi kapsamında geliştirilmiş bir Streamlit uygulamasıdır. Bir MR görüntüsü için iki modelin tahminlerini yan yana gösterir ve proje raporundaki eğitim ve test sonuçlarını etkileşimli grafiklerle sunar.

[**Canlı demoyu aç**](https://berkay-neuroscan.streamlit.app/) · [Yerel kurulum](#yerel-kurulum) · [Test sonuçları](#test-sonuçları)

> [!NOTE]
> Uygulama eğitim ve araştırma amaçlıdır. Model çıktıları klinik tanı için kullanılmaz.

## Uygulamada neler var?

| Ekran | İçerik |
| --- | --- |
| **MR Analizi** | JPG veya PNG yükleme, tek model ya da iki modelle tahmin, dört sınıfın olasılıkları. |
| **Model Karşılaştırması** | Test metrikleri, sınıf bazında hata matrisleri ve doğruluk ile kayıp eğrileri. Eğitim grafikleri, eğrilerin ve dikey çizgilerin neyi gösterdiğini açıklar. |
| **Proje Hakkında** | Veri ayrımı, model mimarileri ve çalışmanın sınırlılıkları. |

## Veri ve modeller

Veri setinde **7.200 beyin MR görüntüsü** bulunur. Sınıflar **gliom, menenjiyom, hipofiz tümörü ve tümörsüz** görüntülerdir. Görüntüler 224 × 224 piksele boyutlandırılmış ve 4.480 eğitim, 1.120 doğrulama ve 1.600 test görüntüsü kullanılmıştır.

- **Custom CNN** dört evrişim bloğu, sekiz evrişim katmanı, Flatten ve dört sınıflı softmax çıkışı içerir.
- **MobileNetV2** ImageNet ağırlıkları üzerinden transfer öğrenmeyle uyarlanmış, Flatten ve dört sınıflı softmax çıkışıyla kullanılmıştır.

## Test sonuçları

İki model aynı G4 oturumunda ve aynı **1.600 test görüntüsü** üzerinde değerlendirilmiştir.

| Model | Doğruluk | Makro kesinlik | Makro F1 | Gliom duyarlılığı | Test kaybı | Tahmin süresi |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| **Custom CNN** | %93,00 | %93,27 | %92,86 | %80,00 | 1,1289 | 41,47 ms |
| **MobileNetV2** | %90,81 | %91,09 | %90,66 | %75,50 | 2,0049 | 43,00 ms |

![Custom CNN ve MobileNetV2’nin G4 test hata matrisleri yan yana](docs/g4-test-hata-matrisleri.png)

Gliom, her iki modelde de duyarlılığın en düşük olduğu sınıftır. Custom CNN 42 gliom görüntüsünü tümörsüz, MobileNetV2 ise 73 gliom görüntüsünü menenjiyom olarak sınıflandırmıştır. Tahmin süreleri bu G4 ölçümüne aittir. Veri kümelerinin hasta düzeyindeki bağımsızlığı doğrulanmamıştır.

## Yerel kurulum

Python **3.11** veya **3.12** kullanın.

```bash
git clone https://github.com/BerkayYLMZ53/NeuroScan-Brain-Tumor-Classification.git
cd NeuroScan-Brain-Tumor-Classification
python -m pip install -r requirements.txt
python -m streamlit run app.py
```

Uygulama model ağırlıklarını ve deney metriklerini [yayın arşivinden](beyin_tumoru_st727_fr.zip) okur. Hazır örnek seçimini yerelde etkinleştirmek için kendi `Brain_Tumor_Dataset.zip` dosyanızı proje klasörüne ekleyebilirsiniz. [Streamlit Community Cloud dağıtım notları](README_DEPLOY.md)

**Teknolojiler** — Python, Streamlit, TensorFlow/Keras, Plotly ve pandas
