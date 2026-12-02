import numpy as np
import nltk
from nltk.tokenize import word_tokenize, sent_tokenize

try:
    nltk.data.find('tokenizers/punkt')
except LookupError:
    print(" Downloading NLTK punkt data...")
    nltk.download('punkt', quiet=True)


class DataSplitter:

    @staticmethod
    def split_image(sample, grid_size=4):
        if not isinstance(sample, np.ndarray):
            raise TypeError("Image must be a numpy array.")

        if sample.ndim < 2:
            raise ValueError("Image must have at least 2 dimensions.")

        h, w = sample.shape[:2]
        if h < grid_size or w < grid_size:
            raise ValueError(f"Image too small for grid size {grid_size}x{grid_size}.")

        parts = []
        for i in range(grid_size):
            for j in range(grid_size):
                part = sample[
                    i * h // grid_size:(i + 1) * h // grid_size,
                    j * w // grid_size:(j + 1) * w // grid_size
                ]
                if part.size == 0:
                    raise ValueError(f"Empty image part at ({i}, {j}).")
                parts.append(part)
        return parts

    @staticmethod
    def split_text(sample):
        if isinstance(sample, np.ndarray) and sample.dtype in [np.int32, np.int64]:
            print(" Received numerical tokens instead of text. Converting to string...")
            return {
                'sentences': [str(sample)],
                'words': [str(x) for x in sample],
                'combined': [str(sample)] + [str(x) for x in sample]
            }

        if not isinstance(sample, str):
            raise TypeError("Text must be a string.")

        if len(sample.strip()) == 0:
            raise ValueError("Empty text provided.")

        try:
            sentences = sent_tokenize(sample)
            words = word_tokenize(sample)
            if not sentences:
                sentences = [sample.strip()]
            if not words:
                words = sample.strip().split()
            return {
                'sentences': sentences,
                'words': words,
                'combined': sentences + words
            }
        except Exception as e:
            raise RuntimeError(f"Text splitting failed. Details: {e}") from e

    @staticmethod
    def split_time_series(sample, window_size=10):
        arr = np.asarray(sample)
        if len(arr) < window_size:
            raise ValueError(f"Time series too short for window size {window_size}.")

        step = max(1, window_size // 2)
        windows = []
        for i in range(0, len(arr) - window_size + 1, step):
            window = arr[i:i + window_size]
            if len(window) != window_size:
                raise ValueError(f"Invalid window at index {i}.")
            windows.append(window)

        if not windows:
            raise ValueError("No windows generated.")

        return windows

    @staticmethod
    def split_generic(sample, domain='image', **kwargs):
        if domain == 'image':
            return DataSplitter.split_image(sample, kwargs.get('grid_size', 4))
        if domain == 'text':
            return DataSplitter.split_text(sample)
        if domain == 'time_series':
            return DataSplitter.split_time_series(sample, kwargs.get('window_size', 10))
        raise ValueError(f"Unknown domain '{domain}'.")