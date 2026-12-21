from pathlib import Path

import pandas as pd
from pandas.errors import EmptyDataError


# ============================================================
# PROJE VE VERİ SETİ YOLU
# ============================================================

# SentinelLab ana klasörünü bulur.
PROJECT_ROOT = Path(__file__).resolve().parents[2]

# Varsayılan veri seti konumu.
DEFAULT_DATA_PATH = (
    PROJECT_ROOT
    / "data"
    / "raw"
    / "ton_iot"
    / "network"
    / "train_test_network.csv"
)


# Projede bulunması gereken hedef sütunlar.
REQUIRED_COLUMNS = {"label", "type"}


# ============================================================
# VERİ SETİNİ YÜKLEME
# ============================================================

def load_network_data(
    file_path=None,
    nrows=None
):
    """
    TON_IoT ağ trafiği veri setini CSV dosyasından yükler.

    Parameters
    ----------
    file_path : str veya Path, optional
        CSV dosyasının yolu.
        Belirtilmezse varsayılan proje yolu kullanılır.

    nrows : int, optional
        Yalnızca belirtilen sayıda satırı yükler.
        Hızlı test için kullanılabilir.

    Returns
    -------
    pandas.DataFrame
        Yüklenen veri seti.
    """

    # --------------------------------------------------------
    # 1. Dosya yolunu belirleme
    # --------------------------------------------------------

    if file_path is None:
        csv_path = DEFAULT_DATA_PATH

    else:
        csv_path = Path(file_path).expanduser()

        # Göreceli yolları proje ana klasörüne göre çözer.
        if not csv_path.is_absolute():
            csv_path = PROJECT_ROOT / csv_path

    # --------------------------------------------------------
    # 2. Dosya kontrolü
    # --------------------------------------------------------

    if not csv_path.exists():
        raise FileNotFoundError(
            f"Veri seti bulunamadı: {csv_path}\n"
            "CSV dosyasının doğru klasörde olduğundan emin olun."
        )

    if not csv_path.is_file():
        raise ValueError(
            f"Belirtilen yol bir dosya değil: {csv_path}"
        )

    # --------------------------------------------------------
    # 3. Satır sayısı kontrolü
    # --------------------------------------------------------

    if nrows is not None and (
        not isinstance(nrows, int)
        or isinstance(nrows, bool)
        or nrows <= 0
    ):
        raise ValueError(
            "nrows pozitif bir tam sayı olmalıdır."
        )

    # --------------------------------------------------------
    # 4. CSV dosyasını okuma
    # --------------------------------------------------------

    try:
        df = pd.read_csv(
            csv_path,
            low_memory=False,
            nrows=nrows
        )

    except EmptyDataError as error:
        raise ValueError(
            "CSV dosyası boş veya okunabilir sütun içermiyor."
        ) from error

    # --------------------------------------------------------
    # 5. Veri kontrolü
    # --------------------------------------------------------

    if df.empty:
        raise ValueError(
            "Veri seti yüklendi ancak içerisinde kayıt bulunamadı."
        )

    missing_columns = REQUIRED_COLUMNS.difference(df.columns)

    if missing_columns:
        raise ValueError(
            f"Veri setinde gerekli sütunlar eksik: "
            f"{sorted(missing_columns)}"
        )

    # --------------------------------------------------------
    # 6. Yükleme raporu
    # --------------------------------------------------------

    print("=" * 55)
    print("SENTINELLAB - VERİ YÜKLEME RAPORU")
    print("=" * 55)

    print(f"Dosya yolu       : {csv_path}")
    print(f"Kayıt sayısı     : {df.shape[0]:,}")
    print(f"Sütun sayısı     : {df.shape[1]}")
    print(f"Bellek kullanımı : {df.memory_usage(deep=True).sum() / 1024**2:.2f} MB")

    print("=" * 55)

    return df