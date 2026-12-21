import numpy as np
import pandas as pd

from src.data_processing.data_loader import load_network_data
from src.feature_engineering.feature_engineering import add_network_features

from src.models.classification import (
    build_binary_model,
    build_multiclass_model
)

from src.models.clustering import (
    build_kmeans_model,
    build_dbscan_model
)

from src.evaluation.evaluation import (
    evaluate_classification,
    get_classification_report,
    get_confusion_matrix,
    evaluate_clustering
)


# ============================================================
# 1. VERİ YÜKLEME TESTİ
# ============================================================

def test_load_network_data(tmp_path):

    data = pd.DataFrame({
        "label": [0, 1],
        "type": ["normal", "dos"]
    })

    csv_path = tmp_path / "test_network.csv"
    data.to_csv(csv_path, index=False)

    loaded_data = load_network_data(csv_path)

    assert loaded_data.shape == (2, 2)
    assert "label" in loaded_data.columns
    assert "type" in loaded_data.columns


# ============================================================
# 2. ÖZELLİK MÜHENDİSLİĞİ TESTİ
# ============================================================

def test_add_network_features():

    data = pd.DataFrame({
        "src_bytes": [100, 0],
        "dst_bytes": [50, 0],
        "src_pkts": [2, 0],
        "dst_pkts": [1, 0],
        "duration": [1.0, 0.0]
    })

    result = add_network_features(data)

    assert result.loc[0, "total_bytes"] == 150
    assert result.loc[0, "total_packets"] == 3

    assert result.loc[1, "duration_zero"] == 1
    assert result.loc[1, "bytes_per_second"] == 0

    assert "log_total_bytes" in result.columns

    # Orijinal veri değişmemeli.
    assert "total_bytes" not in data.columns


# ============================================================
# 3. SINIFLANDIRMA MODEL TESTLERİ
# ============================================================

def test_classification_models():

    binary_model = build_binary_model()
    multiclass_model = build_multiclass_model()

    assert binary_model.n_estimators == 120
    assert binary_model.class_weight is None

    assert multiclass_model.n_estimators == 120
    assert multiclass_model.class_weight == "balanced"


# ============================================================
# 4. KÜMELEME MODEL TESTLERİ
# ============================================================

def test_clustering_models():

    kmeans = build_kmeans_model()
    dbscan = build_dbscan_model()

    assert kmeans.n_clusters == 7
    assert kmeans.batch_size == 4096

    assert dbscan.eps == 1.4
    assert dbscan.min_samples == 10


# ============================================================
# 5. SINIFLANDIRMA DEĞERLENDİRME TESTLERİ
# ============================================================

def test_classification_evaluation():

    y_true = [0, 0, 1, 1]
    y_pred = [0, 1, 1, 1]

    metrics = evaluate_classification(y_true, y_pred)

    assert 0 <= metrics["accuracy"] <= 1
    assert 0 <= metrics["macro_f1"] <= 1

    report = get_classification_report(y_true, y_pred)

    assert "precision" in report.columns
    assert "recall" in report.columns

    matrix = get_confusion_matrix(y_true, y_pred)

    assert matrix.shape == (2, 2)


# ============================================================
# 6. KÜMELEME DEĞERLENDİRME TESTİ
# ============================================================

def test_clustering_evaluation():

    X = np.array([
        [0.0, 0.0],
        [0.1, 0.0],
        [0.0, 0.1],
        [5.0, 5.0],
        [5.1, 5.0],
        [5.0, 5.1]
    ])

    cluster_labels = np.array([0, 0, 0, 1, 1, 1])
    y_true = np.array([0, 0, 0, 1, 1, 1])

    results = evaluate_clustering(
        X,
        cluster_labels,
        y_true=y_true
    )

    assert results["n_clusters"] == 2
    assert results["n_noise"] == 0
    assert results["silhouette"] is not None

    assert results["ari"] == 1.0
    assert results["nmi"] == 1.0