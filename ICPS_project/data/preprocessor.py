import re
import numpy as np


class DataPreprocessor:
    """
    Preprocesses data for different domains.
    """

    def __init__(self):
        pass

    def preprocess_images(self, images):
        """Normalize image data."""
        if images is None:
            return None

        arr = np.asarray(images)
        if arr.dtype != np.float32:
            arr = arr.astype(np.float32)

        if arr.size > 0 and float(arr.max()) > 1.0:
            arr = arr / 255.0

        return arr

    def preprocess_text(self, texts):
        """
        Clean and tokenize text.
        Handles both string lists and numerical token arrays.
        """
        if texts is None:
            return None

        if isinstance(texts, np.ndarray) and texts.dtype in [np.int32, np.int64]:
            print(" Detected numerical text data. Skipping text preprocessing.")
            return texts

        cleaned = []
        for text in texts:
            if not isinstance(text, str):
                text = str(text)
            text = text.lower()
            text = re.sub(r'[^a-zA-Z0-9\s]', '', text)
            text = re.sub(r'\s+', ' ', text).strip()
            cleaned.append(text)

        return cleaned

    def preprocess_time_series(self, data):
        """Normalize time series data."""
        if data is None:
            return None

        arr = np.asarray(data, dtype=float)
        if arr.size == 0:
            return arr

        mean = np.mean(arr, axis=0)
        std = np.std(arr, axis=0)
        if np.ndim(std) == 0:
            denom = 1.0 if float(std) == 0.0 else float(std)
        else:
            denom = np.where(std == 0.0, 1.0, std)
        return (arr - mean) / denom