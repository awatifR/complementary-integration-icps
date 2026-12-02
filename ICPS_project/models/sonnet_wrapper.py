import warnings
import numpy as np
import torch
from transformers import AutoModel

warnings.filterwarnings('ignore')


class SonnetWrapper:
    def __init__(self, model_name="ClaudiaShu/sonnet-wea", input_length=None, n_epochs=None):
        self.model_name = model_name
        self.input_length = input_length
        self.n_epochs = n_epochs
        self.fitted = False
        print(f" Loading Sonnet model from Hugging Face: {self.model_name}...")
        self.model = None

        try:
            self.model = AutoModel.from_pretrained(self.model_name)
            self.model.eval()
            self.fitted = True
            print(" Loaded Sonnet model successfully.")

        except ImportError as e:
            raise ImportError(
                "transformers library not installed. Install: pip install transformers"
            ) from e
        except Exception as e:
            raise RuntimeError(f"Failed to load Sonnet model. Details: {e}") from e

    def predict(self, X):
        if self.model is None:
            raise RuntimeError("Model not loaded.")
        if X is None or len(X) == 0:
            raise ValueError("Input 'X' is empty or None.")

        try:
            x_tensor = (
                torch.from_numpy(np.asarray(X)).float()
                if isinstance(X, np.ndarray)
                else torch.tensor(X, dtype=torch.float32)
            )

            with torch.no_grad():
                predictions = self.model(x_tensor)

            if isinstance(predictions, (tuple, list)):
                predictions = predictions[0]
            if hasattr(predictions, 'last_hidden_state'):
                predictions = predictions.last_hidden_state

            return np.asarray(predictions.detach().cpu().numpy()).flatten()

        except Exception as e:
            raise RuntimeError(f"Prediction failed. Details: {e}") from e

    def fit(self, X_train, y_train):
        print(" Sonnet model is already pre-trained. Fine-tuning not implemented.")
        self.fitted = True
        return self