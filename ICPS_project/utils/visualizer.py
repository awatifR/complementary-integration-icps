import matplotlib.pyplot as plt
import numpy as np


class Visualizer:

    def __init__(self):
        try:
            plt.style.use('seaborn-v0_8-darkgrid')
        except Exception:
            pass

    def plot_comparison_bar(self, results, task_name='Image Classification', save_path=None, show=True):
        if not results:
            print("No results to visualize.")
            return

        fig, ax = plt.subplots(figsize=(10, 6))

        models = list(results.keys())
        first_metrics = results[models[0]]
        if 'accuracy' in first_metrics:
            values = [float(results[model]['accuracy']) for model in models]
            metric_name = 'Accuracy'
        elif 'mae' in first_metrics:
            values = [float(results[model]['mae']) for model in models]
            metric_name = 'MAE (lower is better)'
        else:
            plt.close(fig)
            return

        colors = ['#1f77b4', '#ff7f0e', '#2ca02c']
        bars = ax.bar(models, values, color=colors[:len(models)])
        ax.set_ylabel(metric_name)
        ax.set_title(f'{task_name} - Model Comparison')

        max_val = max(values) if values else 0.0
        upper_ylim = (max_val * 1.2) if max_val > 0 else 1.0
        ax.set_ylim(0, upper_ylim)

        for bar, value in zip(bars, values):
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                bar.get_height() + (upper_ylim * 0.015),
                f'{value:.3f}',
                ha='center',
                va='bottom',
                fontsize=10
            )

        plt.tight_layout()
        if save_path:
            plt.savefig(save_path, dpi=150)
        if show:
            plt.show()
        plt.close(fig)

    def plot_time_comparison(self, results, task_name='Image Classification', save_path=None, show=True):
        if not results:
            return

        fig, ax = plt.subplots(figsize=(10, 6))

        models = list(results.keys())
        times = [float(results[model]['time']) for model in models]

        colors = ['#1f77b4', '#ff7f0e', '#2ca02c']
        bars = ax.bar(models, times, color=colors[:len(models)])
        ax.set_ylabel('Time (seconds)')
        ax.set_title(f'{task_name} - Time Comparison')

        max_time = max(times) if times else 0.0
        upper_ylim = (max_time * 1.2) if max_time > 0 else 1.0
        ax.set_ylim(0, upper_ylim)

        for bar, value in zip(bars, times):
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                bar.get_height() + (upper_ylim * 0.015),
                f'{value:.3f}s',
                ha='center',
                va='bottom',
                fontsize=10
            )

        plt.tight_layout()
        if save_path:
            plt.savefig(save_path, dpi=150)
        if show:
            plt.show()
        plt.close(fig)