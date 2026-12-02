from collections import defaultdict
import numpy as np
from data.splitter import DataSplitter


class RuleExtractor:

    def __init__(self, algorithm_library, coherence_metrics, domain='image'):
        self.alg_lib = algorithm_library
        self.coherence = coherence_metrics
        self.domain = domain
        self.splitter = DataSplitter()
        self.rules = {}

    def extract_rules(self, samples, labels):
        print(f" Extracting rules from {len(samples)} samples...")

        class_features = defaultdict(list)

        for sample, label in zip(samples, labels):
            parts = self.splitter.split_generic(sample, self.domain)

            part_features_list = []
            for part in parts:
                part_features = {}
                for algo_name in self.alg_lib.get_algorithms():
                    result = self.alg_lib.apply(algo_name, part)
                    part_features[algo_name] = np.asarray(result, dtype=float).flatten()
                part_features_list.append(part_features)

            class_features[label].append(part_features_list)

        for label, samples_features in class_features.items():
            if not samples_features:
                continue

            num_parts = len(samples_features[0])
            avg_features = []

            for part_idx in range(num_parts):
                avg_part = {}
                for algo_name in self.alg_lib.get_algorithms():
                    values = []
                    for sf in samples_features:
                        if part_idx < len(sf) and algo_name in sf[part_idx]:
                            values.append(sf[part_idx][algo_name])

                    if values:
                        min_len = min(len(v) for v in values)
                        aligned = [v[:min_len] for v in values]
                        avg_part[algo_name] = np.mean(aligned, axis=0)
                    else:
                        raise ValueError(
                            f"No values found for algorithm {algo_name} at part {part_idx}."
                        )

                avg_features.append(avg_part)

            self.rules[label] = avg_features

        print(f" Extracted rules for {len(self.rules)} classes.")
        return self.rules

    def get_rule(self, label):
        return self.rules.get(label, None)

    def get_all_rules(self):
        return self.rules