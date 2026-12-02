import json
from datetime import datetime
import numpy as np


def _to_json_safe(obj):
    if isinstance(obj, dict):
        return {str(k): _to_json_safe(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_to_json_safe(v) for v in obj]
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.floating,)):
        val = float(obj)
        return None if not np.isfinite(val) else val
    if isinstance(obj, float) and not np.isfinite(obj):
        return None
    return obj


class Reporter:

    def __init__(self):
        self.report = {}

    def generate_report(self, results, model_names=None):
        self.report = {
            'timestamp': datetime.now().isoformat(),
            'results': _to_json_safe(results),
            'summary': _to_json_safe(self._generate_summary(results))
        }
        return self.report

    def _generate_summary(self, results):
        """Generate summary statistics."""
        summary = {}

        for task, data in results.items():
            model_entries = {k: v for k, v in data.items() if isinstance(v, dict)}
            task_summary = dict(model_entries)

            acc_models = {m: d['accuracy'] for m, d in model_entries.items() if 'accuracy' in d}
            mae_models = {m: d['mae'] for m, d in model_entries.items() if 'mae' in d}

            if acc_models:
                task_summary['best'] = max(acc_models, key=lambda m: float(acc_models[m]))
            elif mae_models:
                task_summary['best'] = min(mae_models, key=lambda m: float(mae_models[m]))

            summary[task] = task_summary

        return summary

    def print_report(self):
        if not self.report:
            print("No report available. Run generate_report() first.")
            return

        print("\n" + "=" * 70)
        print(" EVALUATION REPORT")
        print(f"Timestamp: {self.report['timestamp']}")
        print("=" * 70)

        for task, data in self.report['results'].items():
            print(f"\n Task: {str(task).upper()}")
            print("-" * 50)

            for model, metrics in data.items():
                if not isinstance(metrics, dict):
                    continue
                print(f"  {model}:")
                for metric, value in metrics.items():
                    if metric != 'predictions':
                        if isinstance(value, float):
                            print(f"    {metric}: {value:.4f}")
                        else:
                            print(f"    {metric}: {value}")

            best = self.report.get('summary', {}).get(task, {}).get('best')
            if best is not None:
                print(f"\n   Best model: {best}")

    def save_report(self, filepath='report.json'):
        """Save report to a JSON file."""
        safe_report = _to_json_safe(self.report)
        with open(filepath, 'w', encoding='utf-8') as f:
            json.dump(safe_report, f, indent=2, ensure_ascii=False)
        print(f" Report saved to {filepath}")