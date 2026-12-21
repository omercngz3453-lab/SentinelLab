import pandas as pd
import numpy as np


# ============================================================
# GEREKLİ SÜTUNLAR
# ============================================================

REQUIRED_COLUMNS = [
    "src_bytes",
    "dst_bytes",
    "src_pkts",
    "dst_pkts",
    "duration"
]


# ============================================================
# AĞ TRAFİĞİ ÖZELLİK MÜHENDİSLİĞİ
# ============================================================

def add_network_features(df, copy=True):
    """
    Ağ trafiği veri setine yeni özellikler ekler.

    Oluşturulan özellikler:
        - total_bytes
        - total_packets
        - packet_ratio
        - byte_ratio
        - duration_zero
        - bytes_per_second
        - src_packet_share
        - log_total_bytes
        - log_total_packets
        - log_bytes_per_second

    Parameters
    ----------
    df : pandas.DataFrame
        İşlenecek veri seti.

    copy : bool, default=True
        True ise orijinal veri seti değiştirilmez.

    Returns
    -------
    pandas.DataFrame
        Yeni özellikler eklenmiş veri seti.
    """

    # --------------------------------------------------------
    # 1. Veri kontrolü
    # --------------------------------------------------------

    if not isinstance(df, pd.DataFrame):
        raise TypeError("Girdi bir pandas DataFrame olmalıdır.")

    if df.empty:
        raise ValueError("Veri seti boş olamaz.")

    missing_columns = [
        col for col in REQUIRED_COLUMNS
        if col not in df.columns
    ]

    if missing_columns:
        raise ValueError(
            f"Gerekli sütunlar bulunamadı: {missing_columns}"
        )

    # --------------------------------------------------------
    # 2. Veriyi kopyalama
    # --------------------------------------------------------

    result = df.copy() if copy else df

    # --------------------------------------------------------
    # 3. Sayısal sütunları kontrol etme
    # --------------------------------------------------------

    for col in REQUIRED_COLUMNS:

        converted = pd.to_numeric(
            result[col],
            errors="coerce"
        )

        invalid_values = (
            result[col].notna() & converted.isna()
        )

        if invalid_values.any():
            raise ValueError(
                f"{col} sütununda sayısal olmayan değerler var."
            )

        result[col] = converted

    # --------------------------------------------------------
    # 4. Toplam trafik özellikleri
    # --------------------------------------------------------

    result["total_bytes"] = (
        result["src_bytes"] + result["dst_bytes"]
    )

    result["total_packets"] = (
        result["src_pkts"] + result["dst_pkts"]
    )

    # --------------------------------------------------------
    # 5. Trafik oranları
    # --------------------------------------------------------

    result["packet_ratio"] = (
        result["src_pkts"] / (result["dst_pkts"] + 1)
    )

    result["byte_ratio"] = (
        result["src_bytes"] / (result["dst_bytes"] + 1)
    )

    # --------------------------------------------------------
    # 6. Süre özellikleri
    # --------------------------------------------------------

    duration = result["duration"]

    result["duration_zero"] = (
        (duration <= 0).astype("int8")
    )

    result["bytes_per_second"] = (
        result["total_bytes"] / (duration + 0.001)
    )

    # Sıfır veya negatif süreli kayıtların
    # saniye başına trafik değeri sıfır olarak tutulur.
    result.loc[
        duration <= 0,
        "bytes_per_second"
    ] = 0.0

    # --------------------------------------------------------
    # 7. Kaynak paket payı
    # --------------------------------------------------------

    result["src_packet_share"] = (
        result["src_pkts"] / result["total_packets"]
    )

    result.loc[
        result["total_packets"] <= 0,
        "src_packet_share"
    ] = 0.0

    # --------------------------------------------------------
    # 8. Logaritmik dönüşümler
    # --------------------------------------------------------

    result["log_total_bytes"] = np.log1p(
        result["total_bytes"]
    )

    result["log_total_packets"] = np.log1p(
        result["total_packets"]
    )

    result["log_bytes_per_second"] = np.log1p(
        result["bytes_per_second"]
    )

    return result





def prepare_model_features(df, feature_columns):
    """
    Yeni ağ trafiği verisini SentinelLab modellerinin
    beklediği 49 özellikli giriş yapısına dönüştürür.
    """

    if not isinstance(df, pd.DataFrame):
        raise TypeError("Girdi pandas DataFrame olmalıdır.")

    if df.empty:
        raise ValueError("Veri seti boş olamaz.")

    feature_columns = list(feature_columns)

    if len(feature_columns) != len(set(feature_columns)):
        raise ValueError("Özellik listesinde tekrarlı sütunlar var.")

    # Eğitimde kullanılan türetilmiş özellikler
    derived_features = {
        "total_bytes",
        "total_packets",
        "packet_ratio",
        "byte_ratio",
        "bytes_per_second",
        "src_packet_share",
        "duration_zero",
        "log_total_bytes",
        "log_total_packets",
        "log_bytes_per_second"
    }

    # Protokol göstergeleri
    protocol_features = {
        "has_dns",
        "has_http",
        "has_ssl",
        "has_weird"
    }

    # Hedef port göstergeleri
    target_ports = [
        80, 53, 445, 8080, 443, 21, 5353,
        5355, 15600, 4444, 135, 25, 22
    ]

    port_features = {
        f"dst_is_{port}" for port in target_ports
    }
    port_features.add("dst_is_other")

    # Modelin doğrudan beklediği ham özellikler
    raw_model_features = [
        col for col in feature_columns
        if col not in derived_features
        and col not in protocol_features
        and col not in port_features
    ]

    # Türetilmiş özellikleri oluşturmak için gerekli ek sütunlar
    auxiliary_columns = [
        "dns_query",
        "http_method",
        "ssl_version",
        "weird_name",
        "dst_port"
    ]

    required_columns = list(dict.fromkeys(
        raw_model_features + auxiliary_columns
    ))

    missing_columns = [
        col for col in required_columns
        if col not in df.columns
    ]

    if missing_columns:
        raise ValueError(
            f"Yeni CSV dosyasında gerekli sütunlar eksik: "
            f"{missing_columns}"
        )

    result = df.copy()

    # Sayısal sütunları kontrol et
    numeric_columns = [
        "src_bytes",
        "dst_bytes",
        "src_pkts",
        "dst_pkts",
        "duration",
        "dst_port"
    ]

    for col in numeric_columns:
        converted = pd.to_numeric(
            result[col],
            errors="coerce"
        )

        invalid = result[col].notna() & converted.isna()

        if invalid.any():
            raise ValueError(
                f"{col} sütununda sayısal olmayan değerler var."
            )

        result[col] = converted

    # -------------------------------------------------
    # 1. PROTOKOL ÖZELLİKLERİ
    # Eğitimde kullanılan kurallar aynen uygulanır.
    # -------------------------------------------------

    result["has_dns"] = (
        result["dns_query"] != "-"
    ).astype("int8")

    result["has_http"] = (
        result["http_method"] != "-"
    ).astype("int8")

    result["has_ssl"] = (
        result["ssl_version"] != "-"
    ).astype("int8")

    result["has_weird"] = (
        result["weird_name"] != "-"
    ).astype("int8")

    # -------------------------------------------------
    # 2. TRAFİK ÖZELLİKLERİ
    # -------------------------------------------------

    result["total_bytes"] = (
        result["src_bytes"] + result["dst_bytes"]
    )

    result["total_packets"] = (
        result["src_pkts"] + result["dst_pkts"]
    )

    result["packet_ratio"] = (
        result["src_pkts"] / (result["dst_pkts"] + 1)
    )

    result["byte_ratio"] = (
        result["src_bytes"] / (result["dst_bytes"] + 1)
    )

    result["duration_zero"] = (
        result["duration"] <= 0
    ).astype("int8")

    result["bytes_per_second"] = (
        result["total_bytes"] / result["duration"]
    ).where(
        result["duration"] > 0,
        0
    )

    result["src_packet_share"] = (
        result["src_pkts"] / result["total_packets"]
    ).where(
        result["total_packets"] > 0,
        0
    )

    # Logaritmik dönüşümler
    result["log_total_bytes"] = np.log1p(
        result["total_bytes"]
    )

    result["log_total_packets"] = np.log1p(
        result["total_packets"]
    )

    result["log_bytes_per_second"] = np.log1p(
        result["bytes_per_second"]
    )

    # -------------------------------------------------
    # 3. HEDEF PORT ÖZELLİKLERİ
    # -------------------------------------------------

    for port in target_ports:
        result[f"dst_is_{port}"] = (
            result["dst_port"] == port
        ).astype("int8")

    result["dst_is_other"] = (
        ~result["dst_port"].isin(target_ports)
    ).astype("int8")

    # -------------------------------------------------
    # 4. MODELDE KULLANILMAYACAK SÜTUNLARI ÇIKAR
    # -------------------------------------------------

    drop_columns = [
        "src_ip",
        "dst_ip",
        "src_port",
        "dst_port",
        "dns_query",
        "label",
        "type"
    ]

    result = result.drop(
        columns=drop_columns,
        errors="ignore"
    )

    # -------------------------------------------------
    # 5. 49 ÖZELLİĞİ DOĞRU SIRAYLA HAZIRLA
    # -------------------------------------------------

    missing_features = [
        col for col in feature_columns
        if col not in result.columns
    ]

    if missing_features:
        raise ValueError(
            f"Model özellikleri oluşturulamadı: "
            f"{missing_features}"
        )

    X = result.loc[:, feature_columns].copy()

    if X.shape[1] != 49:
        raise ValueError(
            f"Beklenen 49 özellik, bulunan: {X.shape[1]}"
        )

    return X
