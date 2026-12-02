import numpy as np
import pandas as pd


class DataLoader:
    def __init__(self, seed=42):
        self.seed = seed

    def load_cifar10(self, num_samples=1000):
        print(" Loading CIFAR-10...")
        try:
            from tensorflow.keras.datasets import cifar10
            (X_train, y_train), (X_test, y_test) = cifar10.load_data()
            X_train = np.mean(X_train, axis=3).astype(np.float32) / 255.0
            X_test = np.mean(X_test, axis=3).astype(np.float32) / 255.0
            y_train = y_train.flatten()
            y_test = y_test.flatten()
            X_train = X_train[:num_samples]
            y_train = y_train[:num_samples]
            X_test = X_test[:200]
            y_test = y_test[:200]
            print(f" CIFAR-10 loaded: {len(X_train)} train, {len(X_test)} test.")
            return X_train, y_train, X_test, y_test
        except Exception as e:
            raise RuntimeError(f"Failed to load CIFAR-10. Details: {e}") from e

    def load_imdb_texts(self, num_samples=500):
        """
        Load IMDB reviews as text strings.
        """
        print(" Loading IMDB reviews as text...")
        try:
            from tensorflow.keras.datasets import imdb
            word_index = imdb.get_word_index()
            reverse_word_index = {value: key for key, value in word_index.items()}

            (X_train, y_train), (X_test, y_test) = imdb.load_data(num_words=10000)

            def decode_review(tokens):
                return ' '.join([reverse_word_index.get(i, '?') for i in tokens])

            X_train_text = [decode_review(tokens) for tokens in X_train[:num_samples]]
            X_test_text = [decode_review(tokens) for tokens in X_test[:200]]
            print(f" DEBUG - loader: type of X_test[0] = {type(X_test[0])}")
            print(f" IMDB texts loaded: {len(X_train_text)} train, {len(X_test_text)} test.")
            return X_train_text, y_train[:num_samples], X_test_text, y_test[:200]
        except Exception as e:
            raise RuntimeError(f"Failed to load IMDB texts. Details: {e}") from e

    def load_weather(self, num_points=500):
        print(" Loading weather data (Meteostat)...")
        try:
            from meteostat import Daily, Point
            start = pd.to_datetime('2023-01-01')
            end = pd.to_datetime('2023-12-31')
            location = Point(40.7128, -74.0060)
            data = Daily(location, start, end).fetch()
            if data is None or len(data) < 100:
                raise ValueError("Insufficient weather data retrieved.")
            temp = data['tavg'].dropna().values[:num_points]
            humidity = data['prcp'].dropna().values[:num_points]
            min_len = min(len(temp), len(humidity))
            if min_len < 10:
                raise ValueError("Not enough temperature/humidity data points.")
            temp = temp[:min_len]
            humidity = humidity[:min_len]
            print(f" Weather data loaded: {min_len} points.")
            return np.column_stack([temp, humidity]), np.arange(min_len)
        except Exception as e:
            raise RuntimeError(f"Failed to load weather data. Details: {e}") from e