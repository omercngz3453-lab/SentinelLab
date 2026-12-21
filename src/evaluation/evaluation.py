import numpy as np
import pandas as pd
from pathlib import Path
import matplotlib.pyplot as plt
from sklearn.metrics import precision_recall_fscore_support

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    classification_report,
    confusion_matrix,
    silhouette_score,
    adjusted_rand_score,
    normalized_mutual_info_score
)


# ============================================================
# ORTAK VERİ KONTROLÜ
# ============================================================

def _validate_predictions(y_true, y_pred):

    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)

    if len(y_true) == 0:
        raise ValueError("Gerçek etiketler boş olamaz.")

    if len(y_true) != len(y_pred):
        raise ValueError(
            "Gerçek ve tahmin edilen etiketlerin uzunlukları eşit olmalıdır."
        )

    return y_true, y_pred


# ============================================================
# SINIFLANDIRMA METRİKLERİ
# ============================================================

def evaluate_classification(y_true, y_pred):
    """
    Sınıflandırma modelinin genel performans metriklerini hesaplar.

    Returns
    -------
    dict
        Accuracy, Macro Precision, Macro Recall,
        Macro F1 ve Weighted F1.
    """

    y_true, y_pred = _validate_predictions(y_true, y_pred)

    return {
        "accuracy": accuracy_score(y_true, y_pred),

        "macro_precision": precision_score(
            y_true, y_pred,
            average="macro",
            zero_division=0
        ),

        "macro_recall": recall_score(
            y_true, y_pred,
            average="macro",
            zero_division=0
        ),

        "macro_f1": f1_score(
            y_true, y_pred,
            average="macro",
            zero_division=0
        ),

        "weighted_f1": f1_score(
            y_true, y_pred,
            average="weighted",
            zero_division=0
        )
    }


# ============================================================
# SINIF BAZLI PERFORMANS RAPORU
# ============================================================

def get_classification_report(y_true, y_pred):
    """
    Her sınıf için Precision, Recall, F1-score ve Support
    değerlerini DataFrame olarak döndürür.
    """

    y_true, y_pred = _validate_predictions(y_true, y_pred)

    report = classification_report(
        y_true,
        y_pred,
        output_dict=True,
        zero_division=0
    )

    return pd.DataFrame(report).transpose()


# ============================================================
# CONFUSION MATRIX
# ============================================================

def get_confusion_matrix(y_true, y_pred, labels=None):
    """
    Confusion Matrix sonuçlarını DataFrame olarak döndürür.
    """

    y_true, y_pred = _validate_predictions(y_true, y_pred)

    if labels is None:
        labels = np.unique(
            np.concatenate((y_true, y_pred))
        )

    matrix = confusion_matrix(
        y_true,
        y_pred,
        labels=labels
    )

    return pd.DataFrame(
        matrix,
        index=labels,
        columns=labels
    )


# ============================================================
# KÜMELEME DEĞERLENDİRMESİ
# ============================================================

def evaluate_clustering(
    X,
    cluster_labels,
    y_true=None,
    noise_label=-1
):
    """
    Kümeleme modelinin performansını değerlendirir.

    Silhouette:
        Gürültü noktaları (-1) hariç hesaplanır.

    ARI ve NMI:
        Bütün kayıtlar üzerinden hesaplanır.
        Ayrıca gürültü dışındaki kayıtlar için
        yardımcı metrikler de sunulur.
    """

    cluster_labels = np.asarray(cluster_labels)

    if len(cluster_labels) == 0:
        raise ValueError("Küme etiketleri boş olamaz.")

    if X.shape[0] != len(cluster_labels):
        raise ValueError(
            "Veri sayısı ile küme etiketi sayısı eşleşmiyor."
        )

    noise_mask = cluster_labels != noise_label

    valid_labels = cluster_labels[noise_mask]
    valid_X = X[noise_mask]

    unique_clusters = np.unique(valid_labels)

    n_clusters = len(unique_clusters)
    n_noise = int(np.sum(~noise_mask))

    result = {
        "n_samples": len(cluster_labels),
        "n_clusters": n_clusters,
        "n_noise": n_noise,
        "noise_ratio": n_noise / len(cluster_labels),
        "silhouette": None,
        "silhouette_excludes_noise": True
    }

    # Silhouette için en az iki küme ve
    # küme sayısından fazla kayıt gerekir.
    if (
        n_clusters >= 2
        and len(valid_labels) > n_clusters
    ):
        result["silhouette"] = silhouette_score(
            valid_X,
            valid_labels
        )

    # Gerçek sınıf etiketleri verilmişse
    # dış değerlendirme metriklerini hesapla.
    if y_true is not None:

        y_true = np.asarray(y_true)

        if len(y_true) != len(cluster_labels):
            raise ValueError(
                "Gerçek sınıf etiketleri ile küme etiketleri eşleşmiyor."
            )

        # Bütün kayıtlar üzerinden.
        result["ari"] = adjusted_rand_score(
            y_true,
            cluster_labels
        )

        result["nmi"] = normalized_mutual_info_score(
            y_true,
            cluster_labels
        )

        # Gürültü dışındaki kayıtlar için yardımcı sonuçlar.
        if n_clusters >= 2 and np.sum(noise_mask) > 0:

            result["ari_without_noise"] = adjusted_rand_score(
                y_true[noise_mask],
                cluster_labels[noise_mask]
            )

            result["nmi_without_noise"] = normalized_mutual_info_score(
                y_true[noise_mask],
                cluster_labels[noise_mask]
            )

    return result




# ============================================================
# GRAFİK KAYIT YARDIMCISI
# ============================================================

def _save_figure(fig, save_path=None):
    """Grafiği isteğe bağlı olarak PNG dosyası şeklinde kaydeder."""

    if save_path is not None:
        path = Path(save_path)
        path.parent.mkdir(parents=True, exist_ok=True)

        fig.savefig(
            path,
            dpi=300,
            bbox_inches="tight"
        )

    return fig


# ============================================================
# 1. SINIF BAZLI PRECISION - RECALL - F1 GRAFİĞİ
# ============================================================

def plot_classification_metrics(
    y_true,
    y_pred,
    labels=None,
    class_names=None,
    title="Sınıf Bazlı Model Performansı",
    save_path=None
):
    """
    Her sınıfın Precision, Recall ve F1 değerlerini karşılaştırır.
    """

    y_true, y_pred = _validate_predictions(y_true, y_pred)

    if labels is None:
        labels = np.unique(
            np.concatenate([y_true, y_pred])
        )

    precision, recall, f1, _ = (
        precision_recall_fscore_support(
            y_true,
            y_pred,
            labels=labels,
            average=None,
            zero_division=0
        )
    )

    if class_names is None:
        class_names = [str(label) for label in labels]

    if len(class_names) != len(labels):
        raise ValueError(
            "Sınıf isimleri ile etiket sayısı eşleşmiyor."
        )

    x = np.arange(len(labels))
    width = 0.24

    fig, ax = plt.subplots(
        figsize=(max(9, len(labels) * 1.15), 5.5)
    )

    bars1 = ax.bar(
        x - width,
        precision,
        width,
        label="Precision"
    )

    bars2 = ax.bar(
        x,
        recall,
        width,
        label="Recall"
    )

    bars3 = ax.bar(
        x + width,
        f1,
        width,
        label="F1-score"
    )

    ax.set_title(title, fontsize=14, fontweight="bold")
    ax.set_xlabel("Sınıf")
    ax.set_ylabel("Skor")
    ax.set_ylim(0, 1.08)

    ax.set_xticks(x)
    ax.set_xticklabels(
        class_names,
        rotation=35,
        ha="right"
    )

    ax.legend(loc="lower right")
    ax.grid(axis="y", alpha=0.25)
    ax.set_axisbelow(True)

    ax.bar_label(bars1, fmt="%.2f", fontsize=7, padding=2)
    ax.bar_label(bars2, fmt="%.2f", fontsize=7, padding=2)
    ax.bar_label(bars3, fmt="%.2f", fontsize=7, padding=2)

    fig.tight_layout()

    _save_figure(fig, save_path)

    return fig, ax


# ============================================================
# 2. K-MEANS KÜME BÜYÜKLÜKLERİ GRAFİĞİ
# ============================================================

def plot_cluster_sizes(
    cluster_labels,
    title="K-Means Küme Dağılımı",
    save_path=None
):
    """Her kümede bulunan kayıt sayısını gösterir."""

    cluster_labels = np.asarray(cluster_labels)

    if len(cluster_labels) == 0:
        raise ValueError("Küme etiketleri boş olamaz.")

    cluster_sizes = (
        pd.Series(cluster_labels)
        .value_counts()
        .sort_index()
    )

    fig, ax = plt.subplots(figsize=(10, 5.5))

    bars = ax.bar(
        cluster_sizes.index.astype(str),
        cluster_sizes.values
    )

    ax.set_title(title, fontsize=14, fontweight="bold")
    ax.set_xlabel("Küme")
    ax.set_ylabel("Kayıt Sayısı")

    ax.bar_label(
        bars,
        labels=[
            f"{value:,}" for value in cluster_sizes.values
        ],
        padding=3,
        fontsize=9
    )

    ax.grid(axis="y", alpha=0.25)
    ax.set_axisbelow(True)

    fig.tight_layout()

    _save_figure(fig, save_path)

    return fig, ax


# ============================================================
# 3. KÜME - GERÇEK SINIF ISI HARİTASI
# ============================================================

def plot_cluster_type_heatmap(
    cluster_labels,
    y_true,
    normalize="index",
    title="Kümelerin Gerçek Sınıf Dağılımı",
    save_path=None
):
    """
    Küme ve gerçek sınıf ilişkisini ısı haritasında gösterir.

    normalize='index':
        Her kümenin kendi içindeki sınıf yüzdelerini gösterir.

    normalize=None:
        Ham kayıt sayılarını gösterir.
    """

    cluster_labels = np.asarray(cluster_labels)
    y_true = np.asarray(y_true)

    if len(cluster_labels) == 0:
        raise ValueError("Küme etiketleri boş olamaz.")

    if len(cluster_labels) != len(y_true):
        raise ValueError(
            "Küme ve gerçek sınıf etiketlerinin uzunlukları eşit olmalı."
        )

    if normalize not in ("index", None):
        raise ValueError(
            "normalize yalnızca 'index' veya None olabilir."
        )

    table = pd.crosstab(
        pd.Series(cluster_labels, name="cluster"),
        pd.Series(y_true, name="type")
    )

    if normalize == "index":
        plot_data = table.div(
            table.sum(axis=1),
            axis=0
        ).fillna(0)

        colorbar_label = "Küme içindeki oran"

    else:
        plot_data = table
        colorbar_label = "Kayıt sayısı"

    values = plot_data.to_numpy()

    fig, ax = plt.subplots(
        figsize=(
            max(10, len(table.columns) * 1.1),
            max(5, len(table.index) * 0.75)
        )
    )

    image = ax.imshow(
        values,
        aspect="auto",
        cmap="Blues"
    )

    ax.set_xticks(np.arange(len(table.columns)))
    ax.set_xticklabels(
        table.columns.astype(str),
        rotation=40,
        ha="right"
    )

    ax.set_yticks(np.arange(len(table.index)))
    ax.set_yticklabels(table.index.astype(str))

    ax.set_xlabel("Gerçek Saldırı Türü")
    ax.set_ylabel("Küme")
    ax.set_title(
        title,
        fontsize=14,
        fontweight="bold"
    )

    fig.colorbar(
        image,
        ax=ax,
        label=colorbar_label
    )

    # Her hücreye oran veya kayıt sayısını yaz.
    for i in range(values.shape[0]):
        for j in range(values.shape[1]):

            value = values[i, j]

            if normalize == "index":
                annotation = f"{value:.1%}"
            else:
                annotation = f"{int(value)}"

            ax.text(
                j,
                i,
                annotation,
                ha="center",
                va="center",
                fontsize=8,
                color="black"
            )

    fig.tight_layout()

    _save_figure(fig, save_path)

    return fig, ax
