"""
SentinelLab - Model değerlendirme modülü.
"""

from .evaluation import (
    evaluate_classification,
    get_classification_report,
    get_confusion_matrix,
    evaluate_clustering
)

__all__ = [
    "evaluate_classification",
    "get_classification_report",
    "get_confusion_matrix",
    "evaluate_clustering"
]