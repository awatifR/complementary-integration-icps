import numpy as np
from scipy.spatial.distance import cosine


class Synthesizer:
    def __init__(self, algorithm_library, coherence_metrics, domain='image'):
        self.alg_lib = algorithm_library
        self.coherence = coherence_metrics
        self.domain = domain

    def _part_feature_vector(self, part):
        """Build a 5D descriptor matching algorithm signature dimensions."""
        if isinstance(part, str):
            words = part.split()
            unique_ratio = len(set(words)) / max(1, len(words))
            return np.array([0.0, 0.0, 0.0, unique_ratio, min(1.0, len(words) / 50.0)], dtype=float)

        arr = np.asarray(part, dtype=float)
        if arr.size == 0:
            return np.zeros(5, dtype=float)

        # Spatial contrast / edge activity
        if arr.ndim >= 2:
            gx = np.diff(arr, axis=-1)
            gy = np.diff(arr, axis=-2)
            spatial_act = float(np.mean(np.abs(gx))) + float(np.mean(np.abs(gy)))
        else:
            spatial_act = float(np.mean(np.abs(np.diff(arr)))) if arr.size > 1 else 0.0

        # Frequency energy concentration
        spec = np.abs(np.fft.fft(arr.flatten()))
        freq_energy = float(np.max(spec) / (np.sum(spec) + 1e-8)) if spec.size > 0 else 0.0

        # Statistical spread
        stat_spread = float(np.std(arr) / (abs(float(np.mean(arr))) + float(np.std(arr)) + 1e-8))

        temporal_hint = 1.0 if self.domain == 'time_series' else 0.0
        semantic_hint = 1.0 if self.domain == 'text' else 0.0

        vec = np.array([
            np.clip(spatial_act / (abs(float(np.mean(arr))) + 1e-8), 0.0, 1.0),
            np.clip(freq_energy, 0.0, 1.0),
            np.clip(stat_spread, 0.0, 1.0),
            semantic_hint,
            temporal_hint,
        ], dtype=float)
        return vec

    def _signature_init_pipeline(self, parts, algo_names):
        """Initialize pipeline using cosine similarity between part features and algorithm signatures."""
        pipeline = []
        for part in parts:
            feat = self._part_feature_vector(part)
            best_algo = algo_names[0]
            best_sim = -1.0
            for algo in algo_names:
                sig = np.asarray(self.alg_lib.get_signature(algo), dtype=float)
                if np.allclose(feat, 0.0) or np.allclose(sig, 0.0):
                    sim = 0.0
                else:
                    sim = float(1.0 - cosine(feat, sig))
                    if not np.isfinite(sim):
                        sim = 0.0
                if sim > best_sim:
                    best_sim = sim
                    best_algo = algo
            pipeline.append(best_algo)
        return np.array(pipeline, dtype=object)

    def auto_synthesize(self, parts, num_restarts=5, texts=None):
        """
        Optimize pipeline using signature-guided initialization + Random Restart Hill Climbing.
        """
        if not parts:
            raise ValueError("No parts provided for synthesis.")

        num_parts = len(parts)
        algo_names = self.alg_lib.get_algorithms()
        if not algo_names:
            raise ValueError("Algorithm library has no algorithms configured.")

        best_overall_pipeline = None
        best_overall_score = -1.0

        for restart in range(num_restarts):
            if restart == 0:
                current_pipeline = self._signature_init_pipeline(parts, algo_names)
            else:
                current_pipeline = np.random.choice(algo_names, num_parts)

            current_score = self._evaluate_pipeline(parts, current_pipeline, texts=texts)
            if current_score < 0:
                raise ValueError(f"Invalid pipeline score at restart {restart}.")

            improved = True
            while improved:
                improved = False
                for i in range(num_parts):
                    original_algo = current_pipeline[i]
                    for algo in algo_names:
                        if algo == original_algo:
                            continue
                        new_pipeline = current_pipeline.copy()
                        new_pipeline[i] = algo
                        new_score = self._evaluate_pipeline(parts, new_pipeline, texts=texts)

                        if new_score > current_score:
                            current_pipeline = new_pipeline
                            current_score = new_score
                            improved = True
                            break

            if current_score > best_overall_score:
                best_overall_score = current_score
                best_overall_pipeline = current_pipeline.copy()

        if best_overall_pipeline is None:
            raise RuntimeError("No pipeline found.")

        processed_parts = []
        for i, part in enumerate(parts):
            if i < len(best_overall_pipeline):
                processed_parts.append(self.alg_lib.apply(best_overall_pipeline[i], part))
            else:
                raise IndexError(f"Pipeline length mismatch at index {i}.")

        final_score = self.coherence.overall_coherence(processed_parts, self.domain, texts=texts)
        if final_score < 0 or final_score > 1:
            raise ValueError(f"Invalid final coherence score: {final_score}")

        return best_overall_pipeline, final_score, processed_parts

    def _evaluate_pipeline(self, parts, pipeline, texts=None):
        try:
            processed = []
            for i, part in enumerate(parts):
                if i < len(pipeline):
                    processed.append(self.alg_lib.apply(pipeline[i], part))
                else:
                    raise IndexError(f"Pipeline length mismatch at index {i}.")
            return self.coherence.overall_coherence(processed, self.domain, texts=texts)
        except Exception as e:
            raise RuntimeError(f"Pipeline evaluation failed. Details: {e}") from e