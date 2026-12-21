
from pathlib import Path
import io

import pandas as pd
import streamlit as st

from src.models.prediction import (
    load_final_models,
    predict_network_traffic,
)


# --------------------------------------------------
# SAYFA AYARLARI
# --------------------------------------------------

st.set_page_config(
    page_title="SentinelLab | Network Security",
    page_icon="🛡️",
    layout="wide",
)

st.title("🛡️ SentinelLab")
st.subheader("Ağ Trafiği Analiz ve Saldırı Tespit Sistemi")

st.write(
    "CSV formatındaki ağ trafiği verilerini yükleyin. "
    "Sistem kayıtları normal veya saldırı olarak sınıflandırır "
    "ve saldırı türünü tahmin eder."
)

st.info(
    "Bu uygulama, SentinelLab tarafından eğitilmiş mevcut "
    "Random Forest modellerini kullanır. Yeni model eğitimi yapmaz."
)


# --------------------------------------------------
# MODELİ BİR KEZ YÜKLE
# --------------------------------------------------

@st.cache_resource(show_spinner="Modeller yükleniyor...")
def get_models():
    return load_final_models()


# --------------------------------------------------
# DOSYA YÜKLEME
# --------------------------------------------------

uploaded_file = st.file_uploader(
    "Analiz edilecek ağ trafiği CSV dosyasını yükleyin",
    type=["csv"],
)

if uploaded_file is not None:

    st.write(f"**Dosya:** {uploaded_file.name}")

    try:
        file_bytes = uploaded_file.getvalue()

        try:
            df = pd.read_csv(io.BytesIO(file_bytes))
        except UnicodeDecodeError:
            df = pd.read_csv(
                io.BytesIO(file_bytes),
                encoding="latin-1",
            )

        if df.empty:
            st.error("Yüklenen CSV dosyası boş.")
            st.stop()

        st.success(
            f"Dosya başarıyla okundu. Kayıt sayısı: {len(df):,}"
        )

        with st.expander("Yüklenen veriyi incele"):
            st.write(f"Satır sayısı: {df.shape[0]:,}")
            st.write(f"Sütun sayısı: {df.shape[1]}")
            st.dataframe(df.head(10), use_container_width=True)

        # --------------------------------------------------
        # TAHMİN
        # --------------------------------------------------

        if st.button(
            "Ağ Trafiğini Analiz Et",
            type="primary",
            use_container_width=True,
        ):

            try:
                models = get_models()

                with st.spinner("Ağ trafiği analiz ediliyor..."):
                    results = predict_network_traffic(
                        df,
                        model_artifacts=models,
                    )

                if not {
                    "predicted_label",
                    "predicted_type",
                }.issubset(results.columns):
                    st.error(
                        "Tahmin sonuçlarında beklenen sütunlar bulunamadı."
                    )
                    st.stop()

                st.success("Analiz tamamlandı.")

                # --------------------------------------------------
                # SONUÇLAR
                # --------------------------------------------------

                labels = results["predicted_label"].astype(str).str.lower()

                attack_count = int((labels == "attack").sum())
                normal_count = int((labels == "normal").sum())
                total_count = len(results)

                attack_percentage = (
                    attack_count / total_count * 100
                    if total_count else 0
                )

                normal_percentage = (
                    normal_count / total_count * 100
                    if total_count else 0
                )

                st.header("Analiz Özeti")

                col1, col2, col3 = st.columns(3)

                col1.metric(
                    "Toplam Kayıt",
                    f"{total_count:,}",
                )

                col2.metric(
                    "Saldırı Tespit Edilen",
                    f"{attack_count:,}",
                    f"%{attack_percentage:.2f}",
                )

                col3.metric(
                    "Normal Trafik",
                    f"{normal_count:,}",
                    f"%{normal_percentage:.2f}",
                )

                # --------------------------------------------------
                # SINIF DAĞILIMI
                # --------------------------------------------------

                st.header("Trafik Sınıflandırma Dağılımı")

                label_distribution = (
                    results["predicted_label"]
                    .value_counts()
                    .rename_axis("Sınıf")
                    .reset_index(name="Kayıt Sayısı")
                )

                st.bar_chart(
                    label_distribution.set_index("Sınıf")
                )

                # --------------------------------------------------
                # SALDIRI TÜRLERİ
                # --------------------------------------------------

                st.header("Tespit Edilen Saldırı Türleri")

                attack_results = results[
                    labels == "attack"
                ]

                if not attack_results.empty:

                    type_distribution = (
                        attack_results["predicted_type"]
                        .value_counts()
                        .rename_axis("Saldırı Türü")
                        .reset_index(name="Kayıt Sayısı")
                    )

                    st.bar_chart(
                        type_distribution.set_index("Saldırı Türü")
                    )

                    st.dataframe(
                        type_distribution,
                        use_container_width=True,
                        hide_index=True,
                    )

                else:
                    st.info("Bu veri kümesinde saldırı tespit edilmedi.")

                # --------------------------------------------------
                # SONUÇ FİLTRELEME
                # --------------------------------------------------

                st.header("Tahmin Sonuçları")

                selected_filter = st.selectbox(
                    "Sonuçları filtrele",
                    [
                        "Tüm kayıtlar",
                        "Sadece saldırılar",
                        "Sadece normal trafik",
                    ],
                )

                if selected_filter == "Sadece saldırılar":
                    displayed_results = results[labels == "attack"]

                elif selected_filter == "Sadece normal trafik":
                    displayed_results = results[labels == "normal"]

                else:
                    displayed_results = results

                important_columns = [
                    "src_ip",
                    "src_port",
                    "dst_ip",
                    "dst_port",
                    "proto",
                    "service",
                    "predicted_label",
                    "predicted_type",
                ]

                visible_columns = [
                    col for col in important_columns
                    if col in displayed_results.columns
                ]

                st.dataframe(
                    displayed_results[visible_columns],
                    use_container_width=True,
                    hide_index=True,
                )

                with st.expander("Tüm tahmin sonuçlarını incele"):
                    st.dataframe(
                        displayed_results,
                        use_container_width=True,
                    )

                # --------------------------------------------------
                # SONUÇLARI İNDİR
                # --------------------------------------------------

                csv_data = results.to_csv(
                    index=False
                ).encode("utf-8-sig")

                st.download_button(
                    label="Tahmin Sonuçlarını CSV Olarak İndir",
                    data=csv_data,
                    file_name="sentinellab_predictions.csv",
                    mime="text/csv",
                    use_container_width=True,
                )

            except Exception as error:
                st.error(
                    f"Analiz sırasında hata oluştu: {error}"
                )

    except Exception as error:
        st.error(
            f"CSV dosyası okunamadı: {error}"
        )

else:
    st.warning("Başlamak için bir CSV dosyası yükleyin.")

    st.markdown(
        """
        **Uygulama özellikleri**
        - CSV dosyası yükleme
        - Normal / saldırı sınıflandırması
        - Saldırı türü tahmini
        - Grafiklerle sonuç analizi
        - Sonuçları filtreleme
        - Tahmin sonuçlarını CSV olarak indirme
        """
    )
