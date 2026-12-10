# Variational Inference for Bayesian Neural Networks

[![Python](https://img.shields.io/badge/python-3.12.11-blue.svg)](https://docs.python.org/3.12/)
[![JAX](https://img.shields.io/badge/JAX-CUDA12%20%7C%20TPU-orange.svg)](https://jax.readthedocs.io/)
[![Flax](https://img.shields.io/badge/Flax-Neural%20Networks-green.svg)](https://flax-linen.readthedocs.io/en/latest/)
[![Optax](https://img.shields.io/badge/Optax-Optimization-red.svg)](https://optax.readthedocs.io/)
[![PyYAML](https://img.shields.io/badge/PyYAML-Config-yellow.svg)](https://pyyaml.org/wiki/PyYAMLDocumentation)
[![NumPy](https://img.shields.io/badge/NumPy-Arrays-013243.svg)](https://numpy.org/doc/)
[![Datasets](https://img.shields.io/badge/Datasets-Data%20Loading-lightblue.svg)](https://huggingface.co/docs/datasets/)
[![Grain](https://img.shields.io/badge/Grain-Data%20Pipelines-brown.svg)](https://google-grain.readthedocs.io/en/latest/)

This repository contains the JAX/Flax implementation and experimental results for the MSc Thesis **"Variational Inference for Bayesian Neural Networks"** (DTU Compute, January 2026).

The project investigates the **IVON** (Improved Variational Online Newton) optimizer for Bayesian deep learning
## Table of Contents

- [Key Results](#key-results)
  - [1. Generative Uncertainty in Diffusion Models (MNIST)](#1-generative-uncertainty-in-diffusion-models-mnist)
  - [2. CIFAR-10 Classification Across Architectures](#2-cifar-10-classification-across-architectures)
  - [3. Ensemble Methods on CIFAR-10](#3-ensemble-methods-on-cifar-10)
  - [4. Ablation Study: Hessian Initialization](#4-ablation-study-hessian-initialization)
- [Project Structure](#project-structure)
- [Implemented Models](#implemented-models)
- [Running Experiments](#running-experiments)
  - [Installation](#installation)
  - [CIFAR-10 Classification Benchmarks](#cifar-10-classification-benchmarks)
  - [Diffusion Model Training & Uncertainty Estimation](#diffusion-model-training--uncertainty-estimation)
- [References](#references)

---

## Key Results

### 1. Generative Uncertainty in Diffusion Models (MNIST)

A Denoising Diffusion Probabilistic Model (DDPM) was trained from scratch on MNIST for 400 epochs with **IVON** (12 Monte Carlo samples per step, $h_0 = 0.5$). Using the learned variational posterior $q(\mathbf{w} \mid \mathcal{D})$ together with a pretrained CNN semantic feature extractor (99.17% MNIST accuracy), we estimate the **generative uncertainty** of 2,000 generated samples as the entropy of the semantic posterior predictive distribution (see the original paper for more details).

#### Filtering Low-Quality vs. High-Quality Generations

Comparing the 30 samples with the lowest and highest generative uncertainty shows that uncertainty effectively separates clean, recognizable digits from ambiguous samples with artifacts:

| Low Uncertainty Samples | High Uncertainty Samples |
| :---: | :---: |
| ![Low Uncertainty Samples](pics/Low_Uncertainty_Samples.png) | ![High Uncertainty Samples](pics/High_Uncertainty_Samples.png) |

#### Epistemic Uncertainty via Posterior Predictive Sampling

For a fixed initial noise vector $\mathbf{z}$, drawing 16 weight samples $\mathbf{w}_m \sim q(\mathbf{w} \mid \mathcal{D})$ reveals how sensitive a generation is to model uncertainty. Both top images below look like a clear `3` when generated with the posterior mean, but under posterior sampling the low-uncertainty sample consistently stays a `3`, whereas the high-uncertainty samples are similar to `2`, `8`, some samples have unrecognizable shapes:

| Low Uncertainty Sample of `3` (16 MC Samples) | High Uncertainty Sample of `3` (16 MC Samples) |
| :---: | :---: |
| ![Low Uncertainty MC Samples](pics/low-mc-samples.png) | ![High Uncertainty MC Samples](pics/high-mc-samples.png) |

#### Uncertainty Distribution & Training Dynamics

Across all generated samples, generative uncertainty follows an approximately normal distribution centered around `-450` to `-500` which means that most generations have moderate uncertainty. Training with IVON remained smooth and numerically stable throughout all 400 epochs, with the Hessian mean and minimum gradually decreasing from $h_0 = 0.5$:

<p align="center">
  <img src="pics/gen-uncertainty-class-dist.png" alt="Distribution of Generative Uncertainty" width="55%" />
</p>

<p align="center">
  <img src="pics/ddpm-training-stats.png" alt="DDPM Training Loss and Hessian Statistics" width="90%" />
</p>

---

### 2. CIFAR-10 Classification Across Architectures

IVON was benchmarked against **AdamW** and **SGD** across four different architectures. Each configuration was trained for 200 epochs across **5 independent random seeds**. **IVON@mean** evaluates using only the posterior mean weights, while **IVON** averages predictions over **64 MC posterior samples**. Expected Calibration Error (ECE) is computed with 15 bins.

| Architecture | Optimizer | Acc. (%) ↑ | NLL ↓ | ECE ↓ | Brier ↓ |
| :--- | :--- | :---: | :---: | :---: | :---: |
| **ResNet-20**<br>*(272k params)* | AdamW | 90.58 ± 0.28 | 0.546 ± 0.022 | 0.081 ± 0.003 | 0.161 ± 0.005 |
| | SGD | 92.10 ± 0.20 | 0.303 ± 0.007 | 0.063 ± 0.001 | 0.126 ± 0.003 |
| | IVON@mean | 92.77 ± 0.19 | 0.243 ± 0.007 | 0.056 ± 0.001 | 0.111 ± 0.002 |
| | **IVON** | **92.95 ± 0.20** | **0.209 ± 0.005** | **0.008 ± 0.002** | **0.103 ± 0.002** |
| **DenseNet-121**<br>*(1M params)* | AdamW | 93.17 ± 0.21 | 0.516 ± 0.012 | 0.062 ± 0.001 | 0.121 ± 0.003 |
| | SGD | 93.56 ± 0.23 | 0.314 ± 0.012 | 0.056 ± 0.003 | 0.107 ± 0.005 |
| | IVON@mean | 94.01 ± 0.16 | 0.249 ± 0.006 | 0.052 ± 0.001 | 0.098 ± 0.002 |
| | **IVON** | **94.11 ± 0.16** | **0.180 ± 0.004** | **0.009 ± 0.001** | **0.087 ± 0.002** |
| **PreResNet-110**<br>*(deep, 4M params)* | AdamW | 93.60 ± 0.17 | 0.540 ± 0.015 | 0.060 ± 0.001 | 0.116 ± 0.003 |
| | SGD | 93.98 ± 0.21 | 0.298 ± 0.012 | 0.054 ± 0.002 | 0.102 ± 0.003 |
| | IVON@mean | 94.21 ± 0.14 | 0.246 ± 0.008 | 0.052 ± 0.001 | 0.097 ± 0.002 |
| | **IVON** | **94.41 ± 0.14** | **0.169 ± 0.004** | **0.009 ± 0.002** | **0.083 ± 0.002** |
| **ResNet-18**<br>*(wide, 11M params)* | AdamW | 93.55 ± 0.16 | 0.514 ± 0.018 | 0.060 ± 0.001 | 0.115 ± 0.003 |
| | SGD | 94.21 ± 0.20 | 0.284 ± 0.008 | 0.052 ± 0.002 | 0.098 ± 0.003 |
| | IVON@mean | 94.62 ± 0.10 | 0.286 ± 0.005 | 0.050 ± 0.001 | 0.094 ± 0.002 |
| | **IVON** | **94.67 ± 0.07** | **0.160 ± 0.001** | **0.009 ± 0.001** | **0.078 ± 0.001** |

**Takeaway:** For every architecture **IVON** achieves the highest accuracy + better uncertainty calibration: the ECE is reduced by roughly **6×–10×** compared to SGD and AdamW. The training time is similar for each optimizer (~49.5 min vs. ~43.5 min for ResNet-20 on a single V100 GPU).

---

### 3. Ensemble Methods on CIFAR-10

Comparing 5-model **Deep Ensembles** (SGD) against **Multi-IVON** (a mixture-of-Gaussians ensemble of 5 IVON models) on ResNet-20, averaged across 5 independent runs:

| Method | Acc. (%) ↑ | NLL ↓ | ECE ↓ | Brier ↓ |
| :--- | :---: | :---: | :---: | :---: |
| Deep Ensembles (SGD) | 94.03 ± 0.07 | 0.188 ± 0.003 | 0.045 ± 0.002 | 0.089 ± 0.001 |
| **Multi-IVON** | **94.41 ± 0.11** | **0.169 ± 0.002** | **0.044 ± 0.001** | **0.083 ± 0.001** |

**Takeaway:** Combining multiple IVON models shows improvements over traditional Deep Ensembles across accuracy, NLL, and Brier score.

---

### 4. Ablation Study: Hessian Initialization

<p align="center">
  <img src="pics/hess-smooth.png" alt="Hessian Initialization Ablation on CIFAR-10 ResNet-20" width="90%" />
</p>

**Takeaway:** Values in the range $h_0 \in [0.01, 1.0]$ perform reliably well, with $h_0 \approx 0.5$ achieving the best balance of accuracy and calibration. Very small $h_0$ leads to training instability, on the other hand overly large $h_0$ degrades calibration (higher ECE)

---

## Project Structure

```
├── baseline/              # CIFAR-10 classification experiments (SGD, AdamW, IVON, ensembles)
├── core/                  # Core utilities and IVON optimizer integration
├── data_loaders/          # Data loading pipelines (CIFAR-10, MNIST)
├── diffusion/             # DDPM training, posterior sampling, and generative uncertainty
├── logger/                # Logging utilities
├── models/                # Flax model definitions (ResNet, PreResNet, DenseNet, UNet, FRN)
├── pics/                  # Result plots and generated sample visualizations
├── trainer/               # Training loops, evaluation routines, and calibration metrics
├── trained/               # Pre-trained weights (including MNIST CNN feature extractor) & logs
└── requirements-*.txt     # Environment dependencies (CUDA and TPU variants)
```

*Note: `checkpoints/`, `data/`, and `out/` are created at runtime and excluded via `.gitignore`.*

## Implemented Models

All baseline vision architectures are implemented in Flax with **Filter Response Normalization (FRN)** and **Thresholded Linear Units (TLU)** by default:

- **[ResNet](models/resnet.py)** — ResNet-20 and ResNet-18 ([He et al., 2015](https://arxiv.org/abs/1512.03385))
- **[PreResNet](models/pre_resnet.py)** — PreResNet-110 ([He et al., 2016](https://arxiv.org/abs/1603.05027))
- **[DenseNet](models/densenet.py)** — DenseNet-121 ([Huang et al., 2017](https://arxiv.org/abs/1608.06993))
- **[Filter Response Normalization](models/filter_response_norm.py)** — FRN + TLU ([Singh & Krishnan, 2020](https://arxiv.org/abs/1911.09737))
- **U-Net DDPM** — Denoising Diffusion Probabilistic Model for MNIST ([Ho et al., 2020](https://arxiv.org/abs/2006.11239))

## Running Experiments

### Installation

Python `3.12.11` is recommended. Install dependencies for your accelerator:

```bash
# For NVIDIA GPUs (CUDA 12)
pip install -r requirements-cuda.txt

# For Google Cloud TPUs
pip install -r requirements-tpu.txt
```

### CIFAR-10 Classification Benchmarks

Hyperparameters are configured in [baseline/train_cifar10_config.yaml](baseline/train_cifar10_config.yaml).

**Training:**

```bash
# SGD
python -m baseline.train_sgd --seed 0 --model-name resnet18

# AdamW
python -m baseline.train_adamw --seed 0 --model-name resnet18

# IVON
python -m baseline.train_ivon \
  --seed 0 \
  --model-name resnet18 \
  --hessian 0.5 \
  --logdir out/ivon \
  --checkpoints-dir checkpoints/ivon/resnet18
```

**Evaluation (averaged over 5 seeds):**

```bash
# Evaluate SGD, AdamW, or IVON@mean
python -m baseline.test \
  --model-name resnet18 \
  --optimizer sgd \
  --checkpoints-dir checkpoints/sgd/resnet18

# Evaluate IVON with 64 Monte Carlo posterior samples
python -m baseline.test_ivon \
  --model-name resnet18 \
  --checkpoints-dir checkpoints/ivon/resnet18 \
  --n-samples 64 \
  --hessian 0.5 \
  --logdir out/ivon
```

### Diffusion Model Training & Uncertainty Estimation

Training hyperparameters are configured in [diffusion/diffusion_train_config.yaml](diffusion/diffusion_train_config.yaml).

```bash
# Train DDPM on MNIST with IVON
python -m diffusion.train_diffusion \
  --init-seed 0 \
  --train-mc-samples-seed 1 \
  --samples-seed 42 \
  --diffusion-step-seed 68 \
  --num-samples 16 \
  --logs logs-ddpm.csv \
  --checkpoint-dir checkpoints/ddpm
```

- Generate samples and estimate generative uncertainty: [diffusion/sample_with_uncertainty.py](diffusion/sample_with_uncertainty.py)
- Compute semantic likelihood using the pretrained MNIST CNN: [diffusion/semantic_likelihood.py](diffusion/semantic_likelihood.py)
- Visualize samples and uncertainty distributions: [diffusion/visuals.ipynb](diffusion/visuals.ipynb)

## References

- Shen et al. (2024). *Variational Learning is Effective for Large Deep Networks*. [arXiv:2402.17641](https://arxiv.org/abs/2402.17641)
- Jazbec et al. (2025). *Generative Uncertainty in Diffusion Models*. [arXiv:2502.20946](https://arxiv.org/abs/2502.20946)
- Ho, Jain, & Abbeel (2020). *Denoising Diffusion Probabilistic Models*. [arXiv:2006.11239](https://arxiv.org/abs/2006.11239)
- Yun Sang Hoon (2024). *IVON-Optax: Improved Variational Online Newton for Optax*. [github.com/ysngshn/ivon-optax](https://github.com/ysngshn/ivon-optax)
