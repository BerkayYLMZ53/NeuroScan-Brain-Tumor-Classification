import hashlib
import io
import shutil
import tempfile
from pathlib import Path
from zipfile import BadZipFile, ZipFile

import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st
from PIL import Image, UnidentifiedImageError

PROJE = Path(__file__).resolve().parent
RAPOR_ARSIVI = PROJE / "beyin_tumoru_st727_fr.zip"
VERI_ARSIVI = PROJE / "Brain_Tumor_Dataset.zip"
MODEL_DOSYALARI = {
    "Custom CNN": "custom_cnn_deney4.keras",
    "MobileNetV2": "mobilenet_model.keras",
}
SINIFLAR = {
    "glioma": "Gliom",
    "meningioma": "Menenjiyom",
    "notumor": "Tümörsüz",
    "pituitary": "Hipofiz tümörü",
}
SINIF_ADLARI = list(SINIFLAR.values())
RENKLER = {"Custom CNN": "#175563", "MobileNetV2": "#258b73"}

# Raporun test hata matrisleri. Sıra, veri yükleyicisinin sınıf sırasıyla aynıdır.
MATRISLER = {
    "Custom CNN": [[320, 33, 42, 5], [10, 372, 11, 7], [0, 1, 399, 0], [3, 0, 0, 397]],
    "MobileNetV2": [[302, 73, 20, 5], [22, 365, 4, 9], [1, 0, 399, 0], [3, 9, 1, 387]],
}
TEST_KAYBI = {"Custom CNN": 1.1289, "MobileNetV2": 2.0049}
ORNEKLER = {
    "glioma": "Te-gl_1.jpg",
    "meningioma": "Te-aug-me_1.jpg",
    "notumor": "Te-no_1.jpg",
    "pituitary": "Te-pi_1.jpg",
}

st.set_page_config(
    page_title="NeuroScan | YBS469", page_icon=":material/neurology:", layout="wide"
)
st.markdown("""
<style>
:root { --ns-ink: #172b37; --ns-muted: #4d656e; --ns-line: #dce6e7; --ns-accent: #136457; }
[data-testid="stHeader"] { background-color: transparent; }
.stMainBlockContainer { max-width: 1250px; padding: 2.1rem clamp(1rem, 3.5vw, 3.5rem) 2.5rem; }
[data-testid="stSidebar"] { border-right: 1px solid var(--ns-line); }
[data-testid="stSidebar"] [data-testid="stSidebarContent"] { padding: 0 1rem; }
.st-key-ns-brand .stMarkdown p { margin: 0; }
.ns-brand-name { font-size: 1.5rem; font-weight: 750; letter-spacing: -.045em; color: #143d39; }
.ns-brand-area { padding: .3rem 0 1.05rem; }
.ns-brand-symbol { display: inline-block; margin-right: .3rem; color: var(--ns-accent); }
.st-key-ns-nav .stButton > button { justify-content: flex-start; min-height: 2.55rem; border-radius: .55rem; padding-inline: .75rem; }
.st-key-ns-nav .stButton > button[kind="tertiary"] { color: #3b5560; }
.st-key-ns-nav .stButton > button[kind="tertiary"]:hover { background: #e2eeea; color: #164c42; }
.st-key-ns-nav .stButton > button[kind="primary"] { background: #d5ebe3; border-color: #d5ebe3; color: #134c40; }
.ns-hero {
    position: relative;
    overflow: hidden;
    border-radius: 1rem;
    margin-bottom: 1rem;
    background: linear-gradient(110deg, #122632 0%, #173944 58%, #12594e 100%);
    color: white;
    padding: clamp(1.05rem, 3vw, 2.05rem) clamp(1.2rem, 3.5vw, 2.4rem);
}
.ns-hero:after {
    content: "";
    position: absolute;
    width: 21rem; height: 21rem; right: -7rem; top: -8rem;
    border-radius: 50%; border: 1px solid #91e7bf40;
    box-shadow: 0 0 0 1.4rem #91e7bf17, 0 0 0 3rem #91e7bf0d;
    pointer-events: none;
}
.ns-hero h1 { position: relative; z-index: 1; color: #fff; font-size: clamp(1.75rem, 4vw, 2.7rem); letter-spacing: -.035em; margin: 0; padding: 0; }
.ns-hero p { position: relative; z-index: 1; color: #dfefee; margin: .45rem 0 0; font-size: .98rem; max-width: 53ch; }
div[data-testid="stMetric"] {
    min-height: 84px; background: #fff; border: 1px solid var(--ns-line);
    border-radius: .75rem; padding: .7rem .85rem;
}
div[data-testid="stMetricValue"] { color: #163f3c; font-weight: 720; font-size: 1.5rem; }
div[data-testid="stVerticalBlockBorderWrapper"] { border-color: var(--ns-line); background: white; border-radius: .8rem; }
[data-testid="stFileUploaderDropzone"] { background: #f4f8f8; border: 1px dashed #a2bdb9; }
.st-key-ns-preview img { border-radius: .65rem; object-fit: contain; background-color: #101b20; }
.st-key-ns-cnn div[data-testid="stMetric"], .st-key-ns-mobile div[data-testid="stMetric"] { background: #f2f8f6; border-color: #dfede8; min-height: auto; }
[data-testid="stProgress"] p { font-size: .82rem; }
.ns-chart-key { display: flex; flex-wrap: wrap; gap: .35rem 1.4rem; padding: .65rem .85rem;
    border: 1px solid var(--ns-line); border-radius: .55rem; background: #fff; color: var(--ns-ink); font-size: .84rem; }
.ns-chart-key span { display: inline-flex; align-items: center; gap: .45rem; }
.ns-chart-key i { display: inline-block; width: 1.5rem; border-top-width: 3px; border-top-style: solid; }
</style>
""", unsafe_allow_html=True)


def sayfa_basligi(baslik, aciklama):
    st.markdown(
        f'<div class="ns-hero"><h1>{baslik}</h1><p>{aciklama}</p></div>',
        unsafe_allow_html=True,
    )


def sayi(deger, basamak=2):
    return f"{deger:.{basamak}f}".replace(".", ",")


@st.cache_resource
def modeli_yukle(dosya_adi, arsiv_surumu):
    # Arşivden yalnızca istenen modeli, her Streamlit oturumundan bağımsız olarak yükle.
    import tensorflow as tf

    with tempfile.TemporaryDirectory(prefix="neuroscan-") as klasor:
        hedef = Path(klasor) / dosya_adi
        with ZipFile(RAPOR_ARSIVI) as zip_dosyasi:
            with zip_dosyasi.open(dosya_adi) as kaynak, hedef.open("wb") as cikti:
                shutil.copyfileobj(kaynak, cikti)
        return tf.keras.models.load_model(hedef, compile=False, safe_mode=True)


def resmi_ac(veri):
    with Image.open(io.BytesIO(veri)) as resim:
        if resim.format not in {"JPEG", "PNG"}:
            raise ValueError("JPG veya PNG biçiminde bir görüntü seç.")
        if resim.width * resim.height > 16_000_000:
            raise ValueError("En fazla 16 megapiksel boyutunda bir görüntü seç.")
        return resim.convert("RGB")


def tahmin_et(resim, model_adlari, arsiv_surumu):
    import tensorflow as tf

    # JPEG/PNG görüntüsünü eğitimdeki gibi 224 × 224 RGB girişe dönüştür.
    # Her Keras modelinin piksel ölçeklemesi kendi katmanında uygulanır.
    tens = tf.image.resize(np.asarray(resim), (224, 224))[None, ...]
    sonuclar = {}
    for ad in model_adlari:
        model = modeli_yukle(MODEL_DOSYALARI[ad], arsiv_surumu)
        olasiliklar = np.asarray(model(tens, training=False))[0]
        if olasiliklar.shape != (len(SINIFLAR),) or not np.isfinite(olasiliklar).all():
            raise ValueError(f"{ad} geçerli bir sınıf dağılımı üretmedi.")
        sonuclar[ad] = olasiliklar
    return sonuclar


def tahmin_karti(ad, olasiliklar):
    sinif = int(np.argmax(olasiliklar))
    ikon = ":material/layers:" if ad == "Custom CNN" else ":material/memory:"
    anahtar = "ns-cnn" if ad == "Custom CNN" else "ns-mobile"
    with st.container(border=True, key=anahtar):
        st.markdown(f"{ikon} **{ad}**")
        st.metric("Tahmin edilen sınıf", SINIF_ADLARI[sinif])
        st.caption("Dört sınıfın model olasılıkları")
        for etiket, olasilik in zip(SINIF_ADLARI, olasiliklar):
            st.progress(float(olasilik), text=f"{etiket} · %{sayi(olasilik * 100)}")


def mr_analizi():
    sayfa_basligi("Beyin MR analizi", "Custom CNN ve MobileNetV2 ile aynı MR görüntüsünde dört sınıfın tahminlerini incele.")

    sol, sag = st.columns([1, 1.85], gap="medium")
    with sol:
        with st.container(border=True):
            st.markdown("### :material/image_search: Görüntü seç")
            kaynaklar = ["Dosya yükle"]
            if VERI_ARSIVI.is_file():
                kaynaklar.append("Örnek görüntü")
            kaynak = st.segmented_control(
                "Görüntü kaynağı", kaynaklar, default=kaynaklar[0],
                required=True, key="goruntu-kaynagi",
                format_func={
                    "Dosya yükle": ":material/upload_file: Dosya yükle",
                    "Örnek görüntü": ":material/imagesmode: Örnek",
                }.get,
            )
            veri = None
            gercek_sinif = None
            resim = None
            try:
                if kaynak == "Örnek görüntü":
                    sinif = st.selectbox("Örnek sınıfı", list(SINIFLAR), format_func=SINIFLAR.get)
                    with ZipFile(VERI_ARSIVI) as arsiv:
                        veri = arsiv.read(f"Brain_Tumor_Dataset/Testing/{sinif}/{ORNEKLER[sinif]}")
                    gercek_sinif = SINIFLAR[sinif]
                else:
                    dosya = st.file_uploader("JPG veya PNG", type=["jpg", "jpeg", "png"])
                    if dosya is not None:
                        veri = dosya.getvalue()
                if veri is not None:
                    resim = resmi_ac(veri)
                    with st.container(key="ns-preview"):
                        st.image(resim, width="stretch")
                    if gercek_sinif:
                        st.caption(f"Veri kümesindeki etiket · {gercek_sinif}")
            except (BadZipFile, KeyError, OSError, UnidentifiedImageError, ValueError) as hata:
                st.error(f"Görüntü açılamadı. {hata}")

    with sag:
        st.markdown("### :material/analytics: Model tahminleri")
        secim = st.segmented_control(
            "Model seçimi", ["İki model", *MODEL_DOSYALARI], default="İki model",
            required=True, key="model-secimi",
            format_func={
                "İki model": ":material/compare_arrows: İki model",
                "Custom CNN": ":material/layers: Custom CNN",
                "MobileNetV2": ":material/memory: MobileNetV2",
            }.get,
        )
        model_adlari = list(MODEL_DOSYALARI) if secim == "İki model" else [secim]
        surum = RAPOR_ARSIVI.stat().st_mtime_ns if RAPOR_ARSIVI.is_file() else None
        anahtar = (hashlib.sha256(veri).hexdigest(), secim, surum) if resim is not None else None

        if surum is None:
            st.error(f"Model arşivi bulunamadı. {RAPOR_ARSIVI.name} dosyasını proje klasörüne ekle.")
        if st.button(
            "Tahminleri göster", type="primary", icon=":material/play_arrow:",
            disabled=resim is None or surum is None,
        ):
            st.session_state.pop("son_tahmin", None)
            with st.spinner("Modeller görüntüyü değerlendiriyor…"):
                try:
                    st.session_state["son_tahmin"] = (anahtar, tahmin_et(resim, model_adlari, surum))
                except (OSError, BadZipFile, KeyError, ValueError, ImportError) as hata:
                    st.error(f"Tahmin tamamlanamadı. {hata}")

        kayit = st.session_state.get("son_tahmin")
        if kayit is not None and kayit[0] == anahtar:
            for sutun, (ad, olasiliklar) in zip(st.columns(len(kayit[1])), kayit[1].items()):
                with sutun:
                    tahmin_karti(ad, olasiliklar)
        else:
            with st.container(border=True):
                st.markdown(":material/monitoring: **Tahmin sonuçları**")
                st.caption("Bir görüntü seçip tahmini başlattığında sonuçları burada göreceksin.")

        st.caption(":material/info: Eğitim amaçlı bir sınıflandırma prototipidir. Model çıktısı tıbbi tanı için kullanılmaz.")



@st.cache_data
def rapor_verilerini_yukle(arsiv_surumu):
    with ZipFile(RAPOR_ARSIVI) as arsiv:
        metrikler = pd.read_csv(arsiv.open("model_karsilastirma.csv")).set_index("Model")
        egitim = {
            "Custom CNN": pd.read_csv(arsiv.open("cnn_deney4_sonuclar.csv")),
            "MobileNetV2": pd.read_csv(arsiv.open("mobilenet_sonuclar.csv")),
        }
    return metrikler, egitim


def model_karsilastirmasi():
    sayfa_basligi("Model karşılaştırması", "Proje raporundaki G4 oturumu · 1.600 test görüntüsü · Sınıf başına 400 görüntü")
    try:
        metrikler, egitim = rapor_verilerini_yukle(RAPOR_ARSIVI.stat().st_mtime_ns)
    except (OSError, BadZipFile, KeyError, ValueError) as hata:
        st.error(f"Rapor arşivi okunamadı. {hata}")
        return

    sutunlar = st.columns(3)
    cnn = metrikler.loc["Custom CNN"]
    mobile = metrikler.loc["MobileNetV2"]
    sutunlar[0].metric("Custom CNN · test doğruluğu", f"%{sayi(cnn['Accuracy'] * 100)}")
    sutunlar[1].metric("MobileNetV2 · test doğruluğu", f"%{sayi(mobile['Accuracy'] * 100)}")
    sutunlar[2].metric("Doğruluk farkı", f"{sayi((cnn['Accuracy'] - mobile['Accuracy']) * 100)} puan")

    ozet = metrikler[["Accuracy", "Precision", "F1-Score"]].mul(100).rename(columns={
        "Accuracy": "Doğruluk (%)", "Precision": "Makro kesinlik (%)", "F1-Score": "Makro F1 (%)",
    })
    ozet["Gliom duyarlılığı (%)"] = [MATRISLER[ad][0][0] / 4 for ad in ozet.index]
    ozet["Test kaybı"] = [TEST_KAYBI[ad] for ad in ozet.index]
    ozet["Tahmin süresi (ms)"] = metrikler["Tahmin Suresi (ms)"]
    ozet.index.name = "Model"

    sonuc, sinif, egriler = st.tabs([
        ":material/leaderboard: Test özeti",
        ":material/grid_on: Hata matrisleri",
        ":material/show_chart: Eğitim eğrileri",
    ])
    with sonuc:
        tablo = ozet.style.format(
            precision=2, decimal=",", subset=ozet.columns.drop("Test kaybı"),
        ).format(precision=4, decimal=",", subset=["Test kaybı"])
        st.dataframe(tablo, column_config={
            "_index": st.column_config.Column("Model", width=101),
            "Doğruluk (%)": st.column_config.Column(width=93),
            "Makro kesinlik (%)": st.column_config.Column("Kesinlik (%)", width=92),
            "Makro F1 (%)": st.column_config.Column(width=96),
            "Gliom duyarlılığı (%)": st.column_config.Column("Gliom duyarlılığı (%)", width=145),
            "Test kaybı": st.column_config.Column(width=77),
            "Tahmin süresi (ms)": st.column_config.Column("Süre (ms)", width=84),
        })
        boyutlar = ["Doğruluk (%)", "Makro kesinlik (%)", "Makro F1 (%)", "Gliom duyarlılığı (%)"]
        veri = ozet[boyutlar].reset_index().melt(id_vars="Model", var_name="Ölçüt", value_name="Yüzde")
        grafik = px.bar(veri, x="Ölçüt", y="Yüzde", color="Model", barmode="group", color_discrete_map=RENKLER)
        grafik.update_layout(yaxis_range=[0, 105], xaxis_title=None, legend_title=None, height=350, margin=dict(t=24, b=30))
        st.plotly_chart(grafik)
        st.caption("Tahmin süreleri raporda yer alan G4 ölçümüne aittir.")

    with sinif:
        for sutun, (ad, matris) in zip(st.columns(2), MATRISLER.items()):
            with sutun:
                st.markdown(f"**{ad}**")
                grafik = px.imshow(
                    matris, x=SINIF_ADLARI, y=SINIF_ADLARI, text_auto=True,
                    zmin=0, zmax=400, aspect="auto", color_continuous_scale="Blues",
                    labels={"x": "Tahmin edilen", "y": "Gerçek sınıf", "color": "Görüntü"},
                )
                grafik.update_layout(height=385, margin=dict(t=10, b=0))
                st.plotly_chart(grafik, key=f"matris-{ad}")
        st.write("Gliom, iki modelde de duyarlılığın en düşük olduğu sınıf. Custom CNN 42 gliom görüntüsünü tümörsüz, MobileNetV2 ise 73 gliom görüntüsünü menenjiyom olarak sınıflandırdı.")

    with egriler:
        ad = st.selectbox("Eğitim günlüğü", list(egitim))
        gecmis = egitim[ad].assign(Epoch=range(1, len(egitim[ad]) + 1))
        egitim_rengi, dogrulama_rengi = "#175563", "#ab5726"
        if ad == "MobileNetV2":
            isaretler = [
                (5.5, "dash", "dashed", "#7746a4", "İnce ayar başlangıcı · 6. epoch"),
                (10.5, "dot", "dotted", "#52667c", "Ek eğitim başlangıcı · 11. epoch"),
            ]
        else:
            en_iyi = gecmis.loc[gecmis["val_loss"].idxmin()]
            epoch = int(en_iyi["Epoch"])
            isaretler = [
                (epoch, "dash", "dashed", "#7746a4", f"En düşük doğrulama kaybı · {epoch}. epoch"),
            ]

        anahtar = [
            ("solid", egitim_rengi, "Eğitim"),
            ("solid", dogrulama_rengi, "Doğrulama"),
            *((stil, renk, etiket) for _, _, stil, renk, etiket in isaretler),
        ]
        ogeler = "".join(
            f'<span><i aria-hidden="true" style="border-top-color:{renk};border-top-style:{stil}"></i>{etiket}</span>'
            for stil, renk, etiket in anahtar
        )
        st.markdown(f'<div class="ns-chart-key">{ogeler}</div>', unsafe_allow_html=True)

        for sutun, (baslik, egitim_kolon, dogrulama_kolon) in zip(
            st.columns(2), [("Doğruluk", "accuracy", "val_accuracy"), ("Kayıp", "loss", "val_loss")],
        ):
            with sutun:
                veri = gecmis.rename(columns={egitim_kolon: "Eğitim", dogrulama_kolon: "Doğrulama"})
                grafik = px.line(
                    veri, x="Epoch", y=["Eğitim", "Doğrulama"], title=baslik,
                    color_discrete_sequence=[egitim_rengi, dogrulama_rengi],
                    labels={"value": baslik, "variable": "Veri"},
                )
                grafik.update_traces(line_width=2.6)
                for konum, cizgi, _, renk, _ in isaretler:
                    grafik.add_vline(x=konum, line_dash=cizgi, line_color=renk, line_width=2)
                if baslik == "Doğruluk":
                    grafik.update_yaxes(tickformat=".0%")
                grafik.update_layout(height=325, showlegend=False, hovermode="x unified")
                st.plotly_chart(grafik, key=f"egitim-{baslik}")

        if ad == "MobileNetV2":
            st.caption("Sunum notu · 2–5. epoch arasında eğitim kaybı düşerken doğrulama kaybı yükseliyor. Bu, aşırı öğrenmeye işaret ediyor.")
        else:
            st.caption(
                f"Sunum notu · Son epoch’larda eğitim kaybı gerilerken doğrulama kaybı yataylaşıp dalgalanıyor. "
                f"Mor çizgi, en düşük doğrulama kaybının ({sayi(en_iyi['val_loss'], 4)}) görüldüğü {epoch}. epoch’u işaretliyor."
            )


def proje_hakkinda():
    sayfa_basligi("Proje hakkında", "Custom CNN ve MobileNetV2 ile dört sınıflı beyin MR sınıflandırması.")
    st.subheader(":material/dataset: Veri ayrımı")
    for sutun, (etiket, deger) in zip(st.columns(3), [("Eğitim", "4.480"), ("Doğrulama", "1.120"), ("Test", "1.600")]):
        sutun.metric(etiket, deger)
    st.subheader(":material/account_tree: Model mimarileri")
    cnn, mobile = st.columns(2)
    with cnn, st.container(border=True):
        st.markdown("**Custom CNN · Deney 4**")
        st.write("Dört evrişim bloğu, sekiz evrişim katmanı, Flatten ve dört sınıflı softmax çıkışı.")
    with mobile, st.container(border=True):
        st.markdown("**MobileNetV2**")
        st.write("ImageNet omurgası, Flatten ve dört sınıflı softmax çıkışı. Eğitimde gliom sınıfına 1,25 ağırlık verilen yapılandırma kullanıldı.")
    st.caption("Eğitim ve doğrulama ayrımı görüntü düzeyinde yapıldı. Kümelerin hasta düzeyindeki bağımsızlığı doğrulanmadı.")


SAYFALAR = {
    "MR Analizi": ":material/neurology:",
    "Model Karşılaştırması": ":material/leaderboard:",
    "Proje Hakkında": ":material/info:",
}


def sayfa_sec(ad):
    st.session_state["sayfa"] = ad


with st.sidebar:
    with st.container(key="ns-brand"):
        st.markdown(
            '<div class="ns-brand-area"><span class="ns-brand-symbol">◉</span>'
            '<span class="ns-brand-name">NeuroScan</span></div>',
            unsafe_allow_html=True,
        )
    st.caption("YBS469 · Yapay Zekâ ve Uygulamaları")
    sayfa = st.session_state.get("sayfa", "MR Analizi")
    with st.container(key="ns-nav"):
        for ad, ikon in SAYFALAR.items():
            st.button(ad, icon=ikon, type="primary" if ad == sayfa else "tertiary",
                      width="stretch", on_click=sayfa_sec, args=(ad,))

if sayfa == "MR Analizi":
    mr_analizi()
elif sayfa == "Model Karşılaştırması":
    model_karsilastirmasi()
else:
    proje_hakkinda()
