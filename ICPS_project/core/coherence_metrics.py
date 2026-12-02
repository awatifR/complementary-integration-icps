import numpy as np
from scipy.fft import fft, fft2, fftshift
from scipy.spatial.distance import cosine
from scipy.stats import pearsonr
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
import config


class CoherenceMetrics:

    @staticmethod
    def _safe_cosine_sim(v1, v2):
        v1 = np.asarray(v1, dtype=float).flatten()
        v2 = np.asarray(v2, dtype=float).flatten()
        min_len = min(len(v1), len(v2))
        if min_len == 0:
            return 0.0
        v1 = v1[:min_len]
        v2 = v2[:min_len]
        if np.allclose(v1, 0.0) or np.allclose(v2, 0.0):
            return 0.0
        if np.any(~np.isfinite(v1)) or np.any(~np.isfinite(v2)):
            return 0.0
        sim = 1.0 - cosine(v1, v2)
        if not np.isfinite(sim):
            return 0.0
        return float(np.clip(sim, 0.0, 1.0))

    @staticmethod
    def spatial_coherence(parts):
        if parts is None or len(parts) < 2:
            raise ValueError("Not enough parts for spatial coherence.")

        similarities = []
        for i in range(len(parts) - 1):
            sim = CoherenceMetrics._safe_cosine_sim(parts[i], parts[i + 1])
            similarities.append(sim)

        if not similarities:
            raise ValueError("No valid similarities computed.")

        return float(np.clip(np.mean(similarities), 0.0, 1.0))

    @staticmethod
    def frequency_coherence(parts):
        if parts is None or len(parts) < 2:
            raise ValueError("Not enough parts for frequency coherence.")
        try:
            freqs = []
            for part in parts:
                arr = np.asarray(part, dtype=float)
                if arr.size == 0:
                    continue
                if arr.ndim >= 2:
                    fft_vals = np.abs(fftshift(fft2(arr))).flatten()
                else:
                    fft_vals = np.abs(fft(arr)).flatten()
                if len(fft_vals) >= 4:
                    half_len = len(fft_vals) // 2
                    if half_len > 0:
                        dominant = float(np.argmax(fft_vals[:half_len]))
                        freqs.append(dominant)

            if not freqs:
                return 0.0

            mean_freq = float(np.mean(freqs))
            std_freq = float(np.std(freqs))
            denom = abs(mean_freq) + 1e-8
            score = 1.0 - (std_freq / denom)
            return float(np.clip(score, 0.0, 1.0))
        except Exception as e:
            raise RuntimeError(f"Frequency coherence failed. Details: {e}") from e

    @staticmethod
    def statistical_coherence(parts):
        if parts is None or len(parts) < 2:
            raise ValueError("Not enough parts for statistical coherence.")
        try:
            means = np.array([float(np.mean(p)) for p in parts], dtype=float)
            stds = np.array([float(np.std(p)) for p in parts], dtype=float)

            mean_denom = abs(float(np.mean(means))) + 1e-8
            std_denom = abs(float(np.mean(stds))) + 1e-8

            mean_sim = 1.0 - (float(np.std(means)) / mean_denom)
            std_sim = 1.0 - (float(np.std(stds)) / std_denom)

            mean_sim = float(np.clip(mean_sim, 0.0, 1.0))
            std_sim = float(np.clip(std_sim, 0.0, 1.0))
            return float(np.clip(0.5 * mean_sim + 0.5 * std_sim, 0.0, 1.0))
        except Exception as e:
            raise RuntimeError(f"Statistical coherence failed. Details: {e}") from e

    @staticmethod
    def semantic_coherence(texts):
        if texts is None or len(texts) < 2:
            raise ValueError("At least two texts are required for semantic coherence.")
        try:
            t1, t2 = str(texts[0]).strip(), str(texts[1]).strip()
            if not t1 or not t2:
                return 0.0
            vectorizer = TfidfVectorizer()
            tfidf_matrix = vectorizer.fit_transform([t1, t2])
            sim = float(cosine_similarity(tfidf_matrix[0:1], tfidf_matrix[1:2])[0, 0])
            if not np.isfinite(sim):
                return 0.0
            return float(np.clip(sim, 0.0, 1.0))
        except Exception as e:
            raise RuntimeError(f"Semantic coherence failed. Details: {e}") from e

    @staticmethod
    def temporal_coherence(parts):
        if parts is None or len(parts) < 2:
            raise ValueError("Not enough parts for temporal coherence.")
        try:
            if isinstance(parts[0], np.ndarray):
                series = np.concatenate([np.asarray(p, dtype=float).flatten() for p in parts])
            else:
                series = np.asarray(parts, dtype=float).flatten()

            if len(series) < 10:
                raise ValueError("Time series too short for temporal coherence.")

            lags = [1, 2, 3, 5, 10]
            correlations = []
            for lag in lags:
                if len(series) > lag * 2:
                    s1 = series[:-lag]
                    s2 = series[lag:]
                    if np.std(s1) < 1e-12 or np.std(s2) < 1e-12:
                        correlations.append(0.0)
                        continue
                    corr, _ = pearsonr(s1, s2)
                    if np.isfinite(corr):
                        correlations.append(abs(float(corr)))

            if not correlations:
                raise ValueError("No valid correlations.")

            weights = np.exp(-np.arange(len(correlations)) * 0.5)
            weighted_mean = float(np.average(correlations, weights=weights[:len(correlations)]))
            return float(np.clip(weighted_mean, 0.0, 1.0))
        except Exception as e:
            raise RuntimeError(f"Temporal coherence failed. Details: {e}") from e

    @staticmethod
    def overall_coherence(parts, domain='image', texts=None, weights=None):
        if weights is None:
            weights = config.DOMAIN_WEIGHTS.get(domain, [0.25, 0.25, 0.25, 0.25, 0.00])

        try:
            scores = {
                'spatial': CoherenceMetrics.spatial_coherence(parts),
                'frequency': CoherenceMetrics.frequency_coherence(parts),
                'statistical': CoherenceMetrics.statistical_coherence(parts),
                'semantic': (
                    CoherenceMetrics.semantic_coherence(texts)
                    if domain == 'text' else 0.0
                ),
                'temporal': (
                    CoherenceMetrics.temporal_coherence(parts)
                    if domain == 'time_series' else 0.0
                ),
            }

            ordered_keys = ['spatial', 'frequency', 'statistical', 'semantic', 'temporal']
            overall = sum(float(weights[i]) * float(scores[ordered_keys[i]]) for i in range(5))
            if not np.isfinite(overall):
                return 0.0
            return float(np.clip(overall, 0.0, 1.0))
        except Exception as e:
            raise RuntimeError(f"Overall coherence failed. Details: {e}") from e