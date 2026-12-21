
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from ..feature_engineering.feature_engineering import (
    prepare_model_features
)


# ============================================================
# PROJE VE MODEL YOLU
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[2]

DEFAULT_MODEL_PATH = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "final_models.joblib"
)


# ============================================================
# KAYITLI MODELLERİ YÜKLE
# ============================================================

def load_final_models(model_path=None):
    """
    Daha önce eğitilmiş Binary ve Multiclass
    Random Forest pipeline'larını yükler.

    Yeniden eğitim gerçekleştirmez.
    """

    if model_path is None:
        path = DEFAULT_MODEL_PATH
    else:
        path = Path(model_path).expanduser()

        if not path.is_absolute():
            path = PROJECT_ROOT / path

    if not path.is_file():
        raise FileNotFoundError(
            f"Model dosyası bulunamadı: {path}"
        )

    artifacts = joblib.load(path)

    required_keys = {"models", "feature_columns"}

    if not isinstance(artifacts, dict):
        raise ValueError("Model dosyasının yapısı geçersiz.")

    if not required_keys.issubset(artifacts):
        raise ValueError(
            "Model dosyasında gerekli bilgiler eksik."
        )

    models = artifacts["models"]

    for name in ["Binary", "Multiclass"]:
        if name not in models:
            raise ValueError(
                f"{name} modeli kayıt dosyasında bulunamadı."
            )

        if not hasattr(
            models[name].named_steps["model"],
            "estimators_"
        ):
            raise ValueError(
                f"{name} modeli eğitilmiş değil."
            )

    return artifacts


# ============================================================
# AĞ TRAFİĞİ TAHMİNİ
# ============================================================

def predict_network_traffic(df, model_artifacts=None):
    """
    Yeni ağ trafiğini sınıflandırır.

    1. Binary model normal/saldırı ayrımı yapar.
    2. Saldırı olarak belirlenen kayıtlar Multiclass
       modeline gönderilir.
    3. Tahminler orijinal veriyle birleştirilir.

    Returns
    -------
    pandas.DataFrame
        Tahmin sütunları eklenmiş veri.
    """

    if not isinstance(df, pd.DataFrame):
        raise TypeError(
            "Girdi pandas DataFrame olmalıdır."
        )

    if df.empty:
        raise ValueError(
            "Tahmin yapılacak veri boş olamaz."
        )

    # Modelleri yükle
    if model_artifacts is None:
        model_artifacts = load_final_models()

    models = model_artifacts["models"]
    feature_columns = model_artifacts["feature_columns"]

    binary_model = models["Binary"]
    multiclass_model = models["Multiclass"]

    # Modelin beklediği 49 özelliği hazırla
    X = prepare_model_features(
        df,
        feature_columns
    )

    # --------------------------------------------------------
    # 1. BINARY TAHMİN
    # --------------------------------------------------------

    binary_predictions = binary_model.predict(X)

    if not np.isin(binary_predictions, [0, 1]).all():
        raise ValueError(
            "Binary model beklenmeyen sınıf etiketi üretti."
        )

    attack_mask = binary_predictions == 1

    # --------------------------------------------------------
    # 2. MULTICLASS TAHMİN
    # Yalnızca saldırı tespit edilen kayıtlar.
    # --------------------------------------------------------

    type_predictions = np.full(
        len(X),
        "normal",
        dtype=object
    )

    if attack_mask.any():

        attack_records = X.iloc[
            np.flatnonzero(attack_mask)
        ]

        attack_type_predictions = (
            multiclass_model.predict(attack_records)
        )

        type_predictions[attack_mask] = (
            attack_type_predictions
        )

    # --------------------------------------------------------
    # 3. SONUÇLARI OLUŞTUR
    # --------------------------------------------------------

    results = df.copy()

    results["predicted_label"] = np.where(
        binary_predictions == 1,
        "attack",
        "normal"
    )

    results["predicted_type"] = type_predictions

    return results



def predict_csv_file(
    input_path,
    output_path=None,
    model_path=None
):
    """
    Yeni ağ trafiği CSV dosyasını tahmin eder
    ve sonuçları CSV olarak kaydeder.
    """

    # Girdi dosyası
    source_path = Path(input_path).expanduser()

    if not source_path.is_absolute():
        source_path = PROJECT_ROOT / source_path

    if not source_path.is_file():
        raise FileNotFoundError(
            f"Girdi CSV bulunamadı: {source_path}"
        )

    # CSV okuma
    df = pd.read_csv(
        source_path,
        low_memory=False
    )

    if df.empty:
        raise ValueError("CSV dosyası boş.")

    # Tahmin
    artifacts = load_final_models(model_path)

    results = predict_network_traffic(
        df,
        model_artifacts=artifacts
    )

    # Gerçek hedef sütunlarını çıktıdan çıkar.
    # Böylece tahmin dosyası gerçek etiketleri içermez.
    results = results.drop(
        columns=["label", "type"],
        errors="ignore"
    )

    # Çıktı yolu
    if output_path is None:
        destination = (
            PROJECT_ROOT
            / "data"
            / "processed"
            / f"{source_path.stem}_predictions.csv"
        )
    else:
        destination = Path(output_path).expanduser()

        if not destination.is_absolute():
            destination = PROJECT_ROOT / destination

    if destination.resolve() == source_path.resolve():
        raise ValueError(
            "Çıktı dosyası girdi dosyasının üzerine yazamaz."
        )

    if destination.suffix.lower() != ".csv":
        raise ValueError("Çıktı dosyası .csv uzantılı olmalıdır.")

    destination.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    # CSV kaydet
    results.to_csv(
        destination,
        index=False,
        encoding="utf-8-sig"
    )

    print("=" * 55)
    print("SENTINELLAB - TAHMİN RAPORU")
    print("=" * 55)

    print("İşlenen kayıt:", len(results))
    print("\nBinary tahminler:")
    print(results["predicted_label"].value_counts())

    print("\nSaldırı türleri:")
    print(results["predicted_type"].value_counts())

    print("\nSonuç dosyası:", destination.resolve())
    print("=" * 55)

    return results, destination

