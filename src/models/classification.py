from sklearn.ensemble import RandomForestClassifier


# ============================================================
# İKİLİ SINIFLANDIRMA
# ============================================================

def build_binary_model():
    """
    İkili sınıflandırma için nihai Random Forest modelini oluşturur.

    Seçilen yöntem:
        Random Forest - Baseline
    """

    model = RandomForestClassifier(
        n_estimators=120,
        random_state=42,
        n_jobs=-1
    )

    return model


# ============================================================
# ÇOK SINIFLI SINIFLANDIRMA
# ============================================================

def build_multiclass_model():
    """
    Çok sınıflı sınıflandırma için nihai Random Forest modelini oluşturur.

    Seçilen yöntem:
        Random Forest - Class Weight
    """

    model = RandomForestClassifier(
        n_estimators=120,
        class_weight="balanced",
        random_state=42,
        n_jobs=-1
    )

    return model