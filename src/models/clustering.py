from sklearn.cluster import MiniBatchKMeans, DBSCAN


# ============================================================
# K-MEANS
# ============================================================

def build_kmeans_model():
    """
    Nihai K-Means kümeleme modelini oluşturur.

    Seçilen küme sayısı: 7
    """

    model = MiniBatchKMeans(
        n_clusters=7,
        batch_size=4096,
        n_init=10,
        max_iter=150,
        random_state=42
    )

    return model


# ============================================================
# DBSCAN
# ============================================================

def build_dbscan_model():
    """
    DBSCAN kümeleme modelini oluşturur.

    Önceki deneylerde seçilen parametreler:
        eps = 1.4
        min_samples = 10
    """

    model = DBSCAN(
        eps=1.4,
        min_samples=10,
        metric="euclidean"
    )

    return model