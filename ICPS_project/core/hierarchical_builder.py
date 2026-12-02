import numpy as np

class HierarchicalBuilder:

    def __init__(self, coherence_metrics):
        self.coherence = coherence_metrics

    def build(self, parts, domain='image'):
        if not parts:
            raise ValueError("No parts provided for hierarchical building.")

        current_level = [np.asarray(p, dtype=float) for p in parts]

        while len(current_level) > 1:
            next_level = []
            for i in range(0, len(current_level), 2):
                if i + 1 < len(current_level):
                    merged = self._merge_parts(current_level[i], current_level[i + 1])

                    merge_score = self.coherence.spatial_coherence([current_level[i], current_level[i + 1]])
                    if merge_score < 0.5:
                        merged_alt = self._merge_parts(current_level[i + 1], current_level[i])
                        alt_score = self.coherence.spatial_coherence([current_level[i + 1], current_level[i]])
                        if alt_score > merge_score:
                            merged = merged_alt

                    next_level.append(merged)
                else:
                    next_level.append(current_level[i])

            current_level = next_level

        return current_level

    def _merge_parts(self, part1, part2):
        try:
            p1 = np.asarray(part1, dtype=float).flatten()
            p2 = np.asarray(part2, dtype=float).flatten()
            return np.concatenate([p1, p2])
        except Exception as e:
            raise RuntimeError(f"Merge failed. Details: {e}") from e