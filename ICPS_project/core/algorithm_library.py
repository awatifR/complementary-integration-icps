import warnings
import numpy as np
from scipy.fft import fft, fft2, fftshift
from scipy.integrate import odeint
from scipy.ndimage import sobel
from sklearn.decomposition import PCA
from sklearn.feature_extraction.text import TfidfVectorizer

warnings.filterwarnings('ignore')


def _lorenz_predict(series):
    series = np.asarray(series, dtype=float).flatten()
    if len(series) < 3:
        raise ValueError("Series too short for Lorenz prediction.")

    sigma = 10.0
    rho = 28.0
    beta = 8.0 / 3.0

    def lorenz(state, t):
        x, y, z = state
        dx = sigma * (y - x)
        dy = x * (rho - z) - y
        dz = x * y - beta * z
        return [dx, dy, dz]

    try:
        initial_state = series[:3]
        t = np.linspace(0, 1, len(series))
        solution = odeint(lorenz, initial_state, t)
        return solution[:, 0].flatten()
    except Exception as e:
        raise RuntimeError(f"Lorenz prediction failed. Details: {e}") from e


def _safe_pca(x):
    arr = np.asarray(x, dtype=float)
    mat = arr.reshape(1, -1) if arr.ndim <= 2 else arr.reshape(arr.shape[0], -1)
    n_samples, n_features = mat.shape
    if n_samples < 2 or n_features == 0:
        return mat.flatten()
    n_comp = min(10, n_samples, n_features)
    return PCA(n_components=n_comp).fit_transform(mat).flatten()


def _split_stats(x):
    flat = np.asarray(x, dtype=float).flatten()
    if flat.size == 0:
        return np.zeros(6, dtype=float)
    mid = max(1, len(flat) // 2)
    first = flat[:mid]
    second = flat[mid:] if len(flat[mid:]) > 0 else flat
    return np.array([
        float(np.mean(first)),
        float(np.std(first)),
        float(np.mean(second)),
        float(np.std(second)),
        float(np.max(first)),
        float(np.max(second)),
    ], dtype=float)


class AlgorithmLibrary:
    def __init__(self, domain='image'):
        self.domain = domain
        self.algorithms = {}

        if domain == 'image':
            self.algorithms = {
                'FFT': {
                    'func': lambda x: np.abs(fftshift(fft2(np.asarray(x, dtype=float)))).flatten(),
                    'signature': [1.0, 0.0, 0.0, 0.0, 0.0]
                },
                'PCA': {
                    'func': _safe_pca,
                    'signature': [0.0, 1.0, 0.0, 0.0, 0.0]
                },
                'Sobel': {
                    'func': lambda x: sobel(np.asarray(x, dtype=float)).flatten(),
                    'signature': [0.7, 0.0, 0.3, 0.0, 0.0]
                },
                'SplitStats': {
                    'func': _split_stats,
                    'signature': [0.6, 0.2, 0.2, 0.0, 0.0]
                },
                'Stats': {
                    'func': lambda x: np.array([
                        float(np.mean(x)),
                        float(np.std(x)),
                        float(np.var(x)),
                        float(np.median(x)),
                        float(np.max(x)),
                        float(np.min(x)),
                        float(np.mean(np.abs(np.asarray(x, dtype=float) - float(np.mean(x))))),
                        float(np.mean((np.asarray(x, dtype=float) - float(np.mean(x))) ** 3)) /
                        (float(np.std(x)) ** 3 + 1e-8)
                    ], dtype=float),
                    'signature': [0.0, 0.4, 0.6, 0.0, 0.0]
                }
            }
        elif domain == 'text':
            self.algorithms = {
                'TF-IDF': {
                    'func': lambda x: TfidfVectorizer(max_features=20).fit_transform([str(x)]).toarray().flatten(),
                    'signature': [0.0, 0.0, 0.0, 0.9, 0.1]
                },
                'WordCount': {
                    'func': lambda x: np.array([len(str(x).split()), len(set(str(x).split()))], dtype=float),
                    'signature': [0.0, 0.0, 0.0, 0.3, 0.7]
                },
                'CharCount': {
                    'func': lambda x: np.array([len(str(x)), len([c for c in str(x) if c.isalnum()])], dtype=float),
                    'signature': [0.0, 0.0, 0.0, 0.4, 0.6]
                },
                'SentenceStats': {
                    'func': lambda x: np.array([
                        len(str(x).split('.')),
                        float(np.mean([len(s.split()) for s in str(x).split('.') if s.strip()] or [0.0]))
                    ], dtype=float),
                    'signature': [0.0, 0.0, 0.0, 0.5, 0.5]
                }
            }
        elif domain == 'time_series':
            self.algorithms = {
                'FFT_Time': {
                    'func': lambda x: np.abs(fft(np.asarray(x, dtype=float))).flatten(),
                    'signature': [0.0, 0.0, 0.0, 0.0, 1.0]
                },
                'AR': {
                    'func': lambda x: np.array([
                        float(np.mean(np.asarray(x, dtype=float)[:-1])),
                        float(np.std(np.asarray(x, dtype=float)[1:]))
                    ], dtype=float),
                    'signature': [0.0, 0.0, 0.0, 0.0, 0.8]
                },
                'Diff': {
                    'func': lambda x: np.diff(np.asarray(x, dtype=float)).flatten(),
                    'signature': [0.0, 0.0, 0.0, 0.0, 0.6]
                },
                'Stats_Time': {
                    'func': lambda x: np.array([
                        float(np.mean(x)),
                        float(np.std(x)),
                        float(np.var(x))
                    ], dtype=float),
                    'signature': [0.0, 0.0, 0.0, 0.0, 0.5]
                },
                'Lorenz': {
                    'func': _lorenz_predict,
                    'signature': [0.0, 0.0, 0.0, 0.0, 0.9]
                }
            }
        else:
            raise ValueError(f"Unsupported domain: {domain}")

    def get_algorithms(self):
        return list(self.algorithms.keys())

    def apply(self, algo_name, data):
        if algo_name not in self.algorithms:
            raise KeyError(f"Unknown algorithm: {algo_name}")
        if hasattr(data, 'shape'):
            print(f" Applying {algo_name} on data with shape {data.shape}")
        else:
            print(f" Applying {algo_name} on data (type: {type(data).__name__})")

        try:
            return self.algorithms[algo_name]['func'](data)
        except Exception as e:
            raise RuntimeError(f"Failed to apply algorithm {algo_name}. Details: {e}") from e

    def get_signature(self, algo_name):
        if algo_name not in self.algorithms:
            raise KeyError(f"Unknown algorithm: {algo_name}")
        return list(self.algorithms[algo_name]['signature'])