import time
import numpy as np
from evaluation.metrics import Metrics


class Comparator:

    def __init__(self):
        self.metrics = Metrics()
        self.results = {}

    def compare_image_classification(self, icps, vit, X_test, y_test, max_samples=50):
        print(" Comparing image classification...")

        if X_test is None or len(X_test) == 0:
            raise ValueError("X_test is empty or None.")

        n = min(max_samples, len(X_test), len(y_test))
        subset_X = X_test[:n]
        subset_y = y_test[:n]

        for i, img in enumerate(subset_X):
            if not hasattr(img, 'shape') or img.shape[:2] != (32, 32):
                raise ValueError(
                    f"Image at index {i} has shape {getattr(img, 'shape', None)}, expected (32, 32, ...)."
                )

        start_time = time.time()
        y_pred_icps = []
        for i, sample in enumerate(subset_X):
            if sample is None:
                raise ValueError(f"Sample at index {i} is None.")
            pred = icps.predict(sample)
            y_pred_icps.append(0 if pred is None else pred)
        icps_time = float(time.time() - start_time)

        start_time = time.time()
        y_pred_vit = vit.predict(subset_X)
        if y_pred_vit is None or len(y_pred_vit) == 0:
            raise RuntimeError("ViT prediction returned empty result.")
        vit_time = float(time.time() - start_time)

        self.results['image'] = {
            'ICPS': {
                'accuracy': self.metrics.accuracy(subset_y, y_pred_icps),
                'time': icps_time,
                'predictions': y_pred_icps
            },
            'ViT': {
                'accuracy': self.metrics.accuracy(subset_y, y_pred_vit),
                'time': vit_time,
                'predictions': y_pred_vit
            }
        }

        return self.results['image']

    def compare_text_classification(self, icps, roberta, X_test, y_test, max_samples=50):
        print(" Comparing text classification...")

        if X_test is None or len(X_test) == 0:
            raise ValueError("X_test is empty or None.")

        n = min(max_samples, len(X_test), len(y_test))
        subset_X = X_test[:n]
        subset_y = y_test[:n]

        start_time = time.time()
        y_pred_icps = []
        for text in subset_X:
            pred = icps.predict(text)
            y_pred_icps.append(0 if pred is None else pred)
        icps_time = float(time.time() - start_time)

        start_time = time.time()
        y_pred_roberta = roberta.predict(list(subset_X))
        if y_pred_roberta is None or len(y_pred_roberta) == 0:
            raise RuntimeError("RoBERTa prediction returned empty result.")
        roberta_time = float(time.time() - start_time)

        self.results['text'] = {
            'ICPS': {
                'accuracy': self.metrics.accuracy(subset_y, y_pred_icps),
                'time': icps_time,
                'predictions': y_pred_icps
            },
            'RoBERTa': {
                'accuracy': self.metrics.accuracy(subset_y, y_pred_roberta),
                'time': roberta_time,
                'predictions': y_pred_roberta
            }
        }

        return self.results['text']

    def compare_time_series(self, icps, sonnet, X_test, y_test, max_samples=50):
        print(" Comparing time series forecasting...")

        if X_test is None or len(X_test) == 0:
            raise ValueError("X_test is empty or None.")

        n = min(max_samples, len(X_test), len(y_test))
        subset_X = X_test[:n]
        subset_y = np.asarray(y_test[:n], dtype=float).flatten()

        start_time = time.time()
        y_pred_icps = []
        for sample in subset_X:
            pred = icps.predict(sample)
            try:
                val = float(pred) if pred is not None else 0.0
                if not np.isfinite(val):
                    val = 0.0
            except (TypeError, ValueError):
                val = 0.0
            y_pred_icps.append(val)
        icps_time = float(time.time() - start_time)

        start_time = time.time()
        raw_sonnet = sonnet.predict(subset_X)
        if raw_sonnet is None or len(raw_sonnet) == 0:
            raise RuntimeError("Sonnet prediction returned empty result.")
        y_pred_sonnet = np.asarray(raw_sonnet, dtype=float).flatten()[:n]
        if len(y_pred_sonnet) < n:
            padded = np.zeros(n, dtype=float)
            padded[:len(y_pred_sonnet)] = y_pred_sonnet
            y_pred_sonnet = padded
        sonnet_time = float(time.time() - start_time)

        self.results['time_series'] = {
            'ICPS': {
                'mae': self.metrics.mae(subset_y, y_pred_icps),
                'time': icps_time,
                'predictions': y_pred_icps
            },
            'Sonnet': {
                'mae': self.metrics.mae(subset_y, y_pred_sonnet),
                'time': sonnet_time,
                'predictions': y_pred_sonnet.tolist()
            }
        }

        return self.results['time_series']

    def get_all_results(self):
        return self.results