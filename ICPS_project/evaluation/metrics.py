import numpy as np
from scipy.spatial.distance import cosine
from sklearn.metrics import accuracy_score, f1_score, mean_absolute_error


class Metrics:
    """
    Collection of evaluation metrics.
    """

    @staticmethod
    def accuracy(y_true, y_pred):
        """Calculate accuracy."""
        if y_true is None or y_pred is None:
            return 0.0
        try:
            y_t = np.asarray(y_true).flatten()
            y_p = np.asarray(y_pred).flatten()
            n = min(len(y_t), len(y_p))
            if n == 0:
                return 0.0
            return float(accuracy_score(y_t[:n], y_p[:n]))
        except Exception:
            return 0.0

    @staticmethod
    def f1(y_true, y_pred, average='weighted'):
        """Calculate F1 score."""
        if y_true is None or y_pred is None:
            return 0.0
        try:
            y_t = np.asarray(y_true).flatten()
            y_p = np.asarray(y_pred).flatten()
            n = min(len(y_t), len(y_p))
            if n == 0:
                return 0.0
            return float(f1_score(y_t[:n], y_p[:n], average=average, zero_division=0))
        except Exception:
            return 0.0

    @staticmethod
    def mae(y_true, y_pred):
        """Calculate Mean Absolute Error."""
        if y_true is None or y_pred is None:
            return float('inf')
        try:
            y_t = np.asarray(y_true, dtype=float).flatten()
            y_p = np.asarray(y_pred, dtype=float).flatten()
            n = min(len(y_t), len(y_p))
            if n == 0:
                return float('inf')
            return float(mean_absolute_error(y_t[:n], y_p[:n]))
        except Exception:
            return float('inf')

    @staticmethod
    def coherence_score(original, reconstructed):
        """Measure coherence between original and reconstructed data."""
        if original is None or reconstructed is None:
            return 0.0
        try:
            v1 = np.asarray(original, dtype=float).flatten()
            v2 = np.asarray(reconstructed, dtype=float).flatten()
            n = min(len(v1), len(v2))
            if n == 0:
                return 0.0
            v1 = v1[:n]
            v2 = v2[:n]
            if np.allclose(v1, 0.0) or np.allclose(v2, 0.0):
                return 0.0
            sim = float(1.0 - cosine(v1, v2))
            if not np.isfinite(sim):
                return 0.0
            return float(np.clip(sim, 0.0, 1.0))
        except Exception:
            return 0.0