import os
import sys
import numpy as np

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from data.loader import DataLoader
from data.preprocessor import DataPreprocessor
from core.icps import ICPS
from models.vit_wrapper import ViTWrapper
from models.roberta_wrapper import RoBERTaWrapper
from models.sonnet_wrapper import SonnetWrapper
from evaluation.comparator import Comparator
from evaluation.reporter import Reporter
from utils.visualizer import Visualizer


def run_experiment():
    """Run the complete experiment."""
    print("=" * 70)
    print(" ICPS Experiment - ICPS vs Neural Models")
    print("=" * 70)

    loader = DataLoader()
    preprocessor = DataPreprocessor()
    comparator = Comparator()
    reporter = Reporter()
    visualizer = Visualizer()

    results = {}

    # 1. Image Classification (CIFAR-10)
    print("\n" + "=" * 60)
    print("1. Image Classification (CIFAR-10)")
    print("=" * 60)

    X_train, y_train, X_test, y_test = loader.load_cifar10()
    X_train = preprocessor.preprocess_images(X_train)
    X_test = preprocessor.preprocess_images(X_test)

    print(" Training ICPS on 100 images...")
    icps_image = ICPS(domain='image')
    icps_image.train(X_train[:100], y_train[:100])

    print(" Loading ViT...")
    vit = ViTWrapper()
    if vit.model is None:
        raise RuntimeError("ViT model failed to load.")

    print(" Running comparison...")
    image_results = comparator.compare_image_classification(icps_image, vit, X_test, y_test)
    results['image'] = image_results

    # 2. Text Classification (IMDb)
    print("\n" + "=" * 60)
    print(" 2. Text Classification (IMDb)")
    print("=" * 60)

    X_train, y_train, X_test, y_test = loader.load_imdb_texts()
    X_train = preprocessor.preprocess_text(X_train)
    X_test = preprocessor.preprocess_text(X_test)

    print(" Training ICPS on 20 texts...")
    icps_text = ICPS(domain='text')
    icps_text.train(X_train[:20], y_train[:20])

    print(" Loading RoBERTa...")
    roberta = RoBERTaWrapper()
    if roberta.classifier is None:
        raise RuntimeError("RoBERTa model failed to load.")

    print(" Running comparison...")
    text_results = comparator.compare_text_classification(icps_text, roberta, X_test, y_test)
    results['text'] = text_results

    # 3. Time Series Forecasting (Weather)
    print("\n" + "=" * 60)
    print(" 3. Time Series Forecasting (Weather)")
    print("=" * 60)

    data, _ = loader.load_weather()
    data = preprocessor.preprocess_time_series(data)

    window_size = 10
    X_windows = []
    y_windows = []
    for i in range(0, len(data) - window_size - 1, 5):
        X_windows.append(data[i:i + window_size])
        y_windows.append(data[i + window_size][0])

    X_windows = np.array(X_windows)
    y_windows = np.array(y_windows)

    split = int(0.8 * len(X_windows))
    X_train, X_test = X_windows[:split], X_windows[split:]
    y_train, y_test = y_windows[:split], y_windows[split:]

    print(" Training ICPS on time series...")
    icps_ts = ICPS(domain='time_series')
    icps_ts.train(X_train[:40], y_train[:40])

    print(" Loading Sonnet...")
    sonnet = SonnetWrapper(input_length=window_size, n_epochs=5)
    sonnet.fit(X_train[:40], y_train[:40])

    if not sonnet.fitted:
        raise RuntimeError("Sonnet model failed to train.")

    print(" Running comparison...")
    ts_results = comparator.compare_time_series(icps_ts, sonnet, X_test, y_test)
    results['time_series'] = ts_results

    # 4. Generate Report
    print("\n" + "=" * 60)
    print(" Generating Report")
    print("=" * 60)

    reporter.generate_report(results)
    reporter.print_report()
    reporter.save_report()

    # 5. Visualize Results
    print("\n Visualizing Results...")

    for task, task_results in results.items():
        first_val = list(task_results.values())[0]
        if 'accuracy' in first_val:
            visualizer.plot_comparison_bar(task_results, task_name=f'{task} - Accuracy')
        if 'mae' in first_val:
            visualizer.plot_comparison_bar(task_results, task_name=f'{task} - MAE')
        visualizer.plot_time_comparison(task_results, task_name=f'{task} - Time')

    print("\n" + "=" * 70)
    print(" Experiment completed successfully!")
    print(" Results saved to report.json")
    print("=" * 70)

    return results


if __name__ == "__main__":
    run_experiment()