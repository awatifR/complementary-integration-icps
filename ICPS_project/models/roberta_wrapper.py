from transformers import pipeline


class RoBERTaWrapper:

    def __init__(self, model_name="cardiffnlp/twitter-roberta-base-sentiment-latest"):
        print(f" Loading RoBERTa: {model_name}...")
        try:
            self.classifier = pipeline(
                "sentiment-analysis",
                model=model_name,
                tokenizer=model_name,
                device=-1
            )
            print(f" Loaded RoBERTa: {model_name}")
        except Exception as e:
            raise RuntimeError(f"Failed to load RoBERTa. Details: {e}") from e

    def predict(self, texts):
        if texts is None:
            raise ValueError("Input 'texts' is None.")

        if not isinstance(texts, (list, tuple)):
            raise TypeError(f"Input must be a list or tuple, got {type(texts)}.")

        if len(texts) == 0:
            raise ValueError("Input list is empty.")

        for i, text in enumerate(texts):
            if not isinstance(text, str):
                raise TypeError(f"Element at index {i} is not a string (got {type(text)}).")
            if len(text.strip()) == 0:
                raise ValueError(f"Element at index {i} is empty or whitespace.")

        results = []
        for text in texts:
            truncated = text[:1000]
            res = self.classifier(truncated)[0]
            label = 1 if 'positive' in str(res['label']).lower() else 0
            results.append(label)

        return results