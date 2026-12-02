import warnings
import numpy as np

warnings.filterwarnings('ignore')


class ViTWrapper:

    def __init__(self, model_name="google/vit-base-patch16-224"):
        self.model_name = model_name
        print(f" Loading ViT model: {self.model_name}...")
        self.model = None
        self.feature_extractor = None
        self.device = None
        self.load_model()

    def load_model(self):
        try:
            from transformers import ViTForImageClassification, ViTImageProcessor
            import torch

            self.model = ViTForImageClassification.from_pretrained(self.model_name)
            self.feature_extractor = ViTImageProcessor.from_pretrained(self.model_name)
            self.model.eval()

            self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
            self.model.to(self.device)

            print(f" Loaded ViT model: {self.model_name}")
            print(f"   Using device: {self.device}")
            return True

        except ImportError as e:
            raise ImportError(
                f"Missing required libraries. Install: pip install transformers torch pillow. Details: {e}"
            ) from e
        except Exception as e:
            raise RuntimeError(f"Failed to load ViT model. Details: {e}") from e

    def predict(self, images):
        if self.model is None or self.feature_extractor is None:
            raise RuntimeError("Model not loaded.")

        if images is None or len(images) == 0:
            raise ValueError("No images provided.")

        try:
            import torch
            from PIL import Image

            predictions = []
            for i, image in enumerate(images):
                if isinstance(image, np.ndarray):
                    arr = image.astype(np.float32) if image.dtype != np.float32 else image.copy()
                    if arr.size > 0 and float(arr.max()) > 1.0:
                        arr = arr / 255.0

                    if arr.ndim == 2:
                        arr = np.stack([arr] * 3, axis=2)
                    elif arr.ndim == 3 and arr.shape[2] != 3:
                        raise ValueError(f"Unexpected number of channels at index {i}: {arr.shape[2]}")

                    image_uint8 = np.clip(arr * 255.0, 0, 255).astype(np.uint8)
                    pil_image = Image.fromarray(image_uint8, 'RGB')
                else:
                    pil_image = image

                inputs = self.feature_extractor(
                    images=[pil_image],
                    return_tensors="pt",
                    size=224
                )
                inputs = {k: v.to(self.device) for k, v in inputs.items()}

                if inputs['pixel_values'].shape == (1, 3, 1, 1):
                    raise RuntimeError(
                        f"feature_extractor produced (1, 3, 1, 1). Shape: {inputs['pixel_values'].shape}"
                    )

                with torch.no_grad():
                    outputs = self.model(**inputs)
                    logits = outputs.logits
                    predicted_class = int(torch.argmax(logits, dim=-1).item())

                predictions.append(predicted_class % 10)

            return predictions

        except Exception as e:
            raise RuntimeError(f"Prediction failed. Details: {e}") from e

    def predict_single(self, image):
        return self.predict([image])[0]