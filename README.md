# complementary-integration-icps
Experimental training-free mathematical framework for signature-guided, coherence-driven pipeline synthesis and hierarchical representation.
# Complementary Integration Pipeline Synthesis (ICPS)

An experimental, training-free mathematical framework exploring **complementary integration**, **signature-guided pipeline initialization**, **coherence-driven synthesis**, and **hierarchical representation** across image, text, and time-series domains.

> **Status: Conceptual & Architectural Prototype (Untested / Pre-Benchmark)**  
> This repository translates the core mathematical hypothesis of ICPS into an initial modular codebase. It has **not** yet been empirically validated or benchmarked. Contributions, bug reports, theoretical critiques, and experimental runs are warmly welcomed.

## Key Concepts
- **Algorithm Signatures & Dynamic Pairing:** Operators (e.g., FFT, Sobel, PCA, statistical/frequency/time-series transforms) carry mathematical signatures matched against local part descriptors.
- **Coherence-Guided Synthesis:** Pipeline exploration evaluates structural, statistical, spectral, temporal, or lexical coherence rather than relying on gradient descent.
- **Hierarchical Composition:** Merges processed components across levels while tracking coherence.

## Repository Structure
- `config.py`: Core configuration parameters, thresholds, and domain weights.
- `core/`: Main ICPS pipeline (`icps.py`), algorithm library (`algorithm_library.py`), coherence metrics (`coherence_metrics.py`), synthesizer (`synthesizer.py`), hierarchical builder (`hierarchical_builder.py`), and rule extractor (`rule_extractor.py`).
- `data/`: Data loaders, preprocessors, and splitters.
- `models/`: Comparison wrappers (`ViTWrapper`, `RoBERTaWrapper`, `SonnetWrapper`).
- `evaluation/`: Metrics, comparator, and JSON/console report generator.
- `utils/`: Visualization utilities.
- `scripts/run_experiment.py`: End-to-end experiment script.

## Installation
```bash
pip install -r requirements1.txt
```
## Optional neural baseline dependencies (only if running comparison wrappers against ViT, RoBERTa, or Sonnet):
```bash
pip install torch torchvision transformers tensorflow
```
## Running the Experiment
```bash
python scripts/run_experiment.py
```

## How to Contribute & Give Feedback

Test the pipeline on a domain or dataset and open an Issue with what worked, what broke, or unexpected behavior.

Suggest improvements to coherence definitions, signature matching, or hierarchical merging via Issues or Pull Requests.

If you reference or build upon this prototype, please link to this repository.
