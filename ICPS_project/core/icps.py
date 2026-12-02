import time
import numpy as np
from scipy.spatial.distance import cosine
from core.algorithm_library import AlgorithmLibrary
from core.coherence_metrics import CoherenceMetrics
from core.rule_extractor import RuleExtractor
from core.synthesizer import Synthesizer
from core.hierarchical_builder import HierarchicalBuilder
from data.splitter import DataSplitter
import config


class ICPS:
    def __init__(self, domain='image'):
        self.domain = domain
        self.alg_lib = AlgorithmLibrary(domain)
        self.coherence = CoherenceMetrics()
        self.synthesizer = Synthesizer(self.alg_lib, self.coherence, domain)
        self.builder = HierarchicalBuilder(self.coherence)
        self.rule_extractor = RuleExtractor(self.alg_lib, self.coherence, domain)
        self.rules = {}
        self.splitter = DataSplitter()
        self.max_retries = 5
        self.last_selected_pipeline = None

    def train(self, samples, labels):
        print(f" training ICPS on {len(samples)} samples...")
        self.rules = self.rule_extractor.extract_rules(samples, labels)
        print(f"  extracted rules for {len(self.rules)} classes.")
        return self

    def _extract_texts_for_domain(self, sample, parts):
        if isinstance(parts, dict):
            if 'sentences' in parts and len(parts['sentences']) >= 2:
                return parts['sentences'][:2]
            if 'words' in parts and len(parts['words']) >= 2:
                words = parts['words']
                mid = len(words) // 2
                if mid > 0:
                    return [' '.join(words[:mid]), ' '.join(words[mid:])]
        elif isinstance(parts, list):
            text_parts = [str(p) for p in parts if p]
            if len(text_parts) >= 2:
                return text_parts[:2]
        return [str(sample), str(sample)]

    def predict(self, sample, retries=0):
        start_time = time.time()
        print(f" DEBUG - predict started at: {start_time}")
        print(f" DEBUG - domain in predict: {self.domain}")
        print(f" DEBUG - sample type in predict: {type(sample)}")

        parts = self.splitter.split_generic(sample, self.domain)
        print(f" DEBUG - parts: {len(parts) if parts else 'None'}")

        if not parts:
            print(" DEBUG - returning None because parts is empty")
            return None

        texts = self._extract_texts_for_domain(sample, parts) if self.domain == 'text' else None
        best_pipeline, best_score, processed_parts = self.synthesizer.auto_synthesize(parts, texts=texts)
        self.last_selected_pipeline = best_pipeline

        print(f" DEBUG - best_pipeline: {best_pipeline is not None}, best_score: {best_score}")
        if best_pipeline is None:
            print(" DEBUG - returning None because best_pipeline is None")
            return None

        try:
            hierarchical_features = self.builder.build(processed_parts, domain=self.domain)
            print(f" DEBUG - hierarchical_features built successfully: {len(hierarchical_features)}")
        except Exception as e:
            raise RuntimeError(f"Failed to build hierarchical features. Details: {e}") from e

        final_coherence = self.coherence.overall_coherence(processed_parts, self.domain, texts=texts)
        print(f" DEBUG - final_coherence: {final_coherence}")
        print(f" DEBUG - predict finished at: {time.time() - start_time} seconds")

        if final_coherence < config.COHERENCE_THRESHOLD:
            if retries < self.max_retries:
                print(
                    f" DEBUG - final_coherence below threshold, retrying... "
                    f"(Attempt {retries + 1}/{self.max_retries})"
                )
                return self.predict(sample, retries=retries + 1)
            print(f" DEBUG - Max retries ({self.max_retries}) reached. Using current prediction.")

        return self._classify(hierarchical_features, pipeline=best_pipeline)

    def _build_aligned_rule_vector(self, rule, pipeline):
        """Build a rule vector aligned with the selected pipeline algorithms per part."""
        rule_vector = []
        for part_idx, algo_name in enumerate(pipeline):
            if part_idx < len(rule) and algo_name in rule[part_idx]:
                rule_vector.extend(np.asarray(rule[part_idx][algo_name], dtype=float).flatten())
        return np.asarray(rule_vector, dtype=float)

    def _classify(self, features, pipeline=None):
        best_label = None
        best_score = -1.0

        feature_vector = []
        for f in features:
            feature_vector.extend(np.asarray(f, dtype=float).flatten())
        feature_vector = np.asarray(feature_vector, dtype=float)

        if feature_vector.size == 0 or np.allclose(feature_vector, 0.0):
            return None

        active_pipeline = pipeline if pipeline is not None else self.last_selected_pipeline

        for label, rule in self.rules.items():
            if active_pipeline is not None:
                rule_vector = self._build_aligned_rule_vector(rule, active_pipeline)
            else:
                flat_rule = []
                for part_rule in rule:
                    for _, vals in part_rule.items():
                        flat_rule.extend(np.asarray(vals, dtype=float).flatten())
                rule_vector = np.asarray(flat_rule, dtype=float)

            min_len = min(len(feature_vector), len(rule_vector))
            if min_len == 0:
                continue

            fv = feature_vector[:min_len]
            rv = rule_vector[:min_len]
            if np.allclose(fv, 0.0) or np.allclose(rv, 0.0):
                sim = 0.0
            else:
                sim = float(1.0 - cosine(fv, rv))
                if not np.isfinite(sim):
                    sim = 0.0

            if sim > best_score:
                best_score = sim
                best_label = label

        return best_label