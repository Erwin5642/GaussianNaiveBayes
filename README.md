# GaussianNaiveBayes

![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)
![NumPy](https://img.shields.io/badge/NumPy-013243?logo=numpy&logoColor=white)
![Matplotlib](https://img.shields.io/badge/Matplotlib-11557C)
![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)

## Description

A Gaussian Naive Bayes classifier written from scratch with NumPy (no scikit-learn), used to tell apart three varieties of wheat (Kama, Rosa and Canadian) from seven geometric measurements of their kernels. On a stratified 25% hold-out set of the [UCI Seeds dataset](https://archive.ics.uci.edu/dataset/236/seeds), it reaches **96.08% accuracy**.

---

## Preview

<p align="center">
  <img src="./docs/images/gaussians.png" alt="Grid of seven plots with the fitted Gaussian curve of each class for every feature" width="100%">
</p>
<p align="center"><sub>Fitted Gaussian per class and feature. Area, perimeter and kernel size separate the classes best; compactness and asymmetry overlap the most.</sub></p>

<table>
  <tr>
    <td width="50%"><img src="./docs/images/terminal-output.png" alt="Terminal output with the confusion matrix, hits per class and 96.08% accuracy" width="100%"></td>
    <td width="50%"><img src="./docs/images/confusion-matrix.png" alt="Heatmap of the confusion matrix for the Kama, Rosa and Canadian classes" width="100%"></td>
  </tr>
  <tr>
    <td align="center"><sub>Terminal output: confusion matrix, hits per class and accuracy.</sub></td>
    <td align="center"><sub>Confusion-matrix heatmap: 2 of 51 test samples misclassified.</sub></td>
  </tr>
</table>

---

## Features

- **Classifier from scratch:** the `GaussianNaiveBayes` class has `fit`/`predict` methods and computes class priors and per-class means and variances with NumPy only.
- **Numerically stable prediction:** log-posteriors avoid underflow, and variance smoothing (`var_smoothing`, as in scikit-learn) avoids division by zero.
- **Stratified train/test split:** each class is shuffled separately with a fixed seed, so results are reproducible and class proportions are kept.
- **Evaluation:** a confusion matrix printed in the terminal, per-class hit rate and overall accuracy.
- **Visualization:** a confusion-matrix heatmap and the fitted Gaussian curves per attribute, shown on screen or saved as PNG.

---

## Technologies

| Area | Tools |
|---|---|
| Language | Python 3.10+ |
| Numerical computing | NumPy |
| Plotting | Matplotlib |
| Dataset | UCI Seeds (210 samples, 7 continuous features, 3 classes) |

---

## Project Structure

```
.
├── src/
│   └── main.py              # Classifier, data split, evaluation and plots
├── data/
│   └── seeds_dataset.txt    # UCI Seeds dataset
├── docs/
│   └── images/              # Screenshots used in this README
├── requirements.txt
├── LICENSE
└── README.md
```

---

## Getting Started

### Prerequisites

- Python 3.10 or newer
- `pip`

### Installation

```bash
git clone https://github.com/Erwin5642/GaussianNaiveBayes.git
cd GaussianNaiveBayes
python3 -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

### Usage

```bash
# Train, evaluate and open the plots in windows
python src/main.py

# Save the plots as PNG instead (no GUI needed)
python src/main.py --save docs/images
```

The script finds the dataset relative to its own location, so it can be run from any directory. No environment variables are needed.

---

## Technical Details

**Pipeline** (`src/main.py`):

1. Load `data/seeds_dataset.txt` into `X` (7 features) and `y` (class).
2. Split it 75/25 into train and test sets, stratified by class, with seed `6`.
3. Center both sets with the **training** mean (`x − μ`).
4. `fit`: for each class *c*, estimate the prior *P(c)* and the mean *μ<sub>cj</sub>* and variance *σ²<sub>cj</sub>* of each feature *j*.
5. `predict`: pick the class with the highest log-posterior:

   $$\hat{y} = \arg\max_c \left[ \log P(c) + \sum_{j} \log \mathcal{N}(x_j \mid \mu_{cj}, \sigma^2_{cj}) \right]$$

6. `validate`: print the confusion matrix (rows: predicted, columns: expected), the hit rate per class and the overall accuracy.

**Dataset columns:**

| Column | Feature |
|---|---|
| 1 | Area (A) |
| 2 | Perimeter (P) |
| 3 | Compactness (C = 4πA/P²) |
| 4 | Kernel length |
| 5 | Kernel width |
| 6 | Asymmetry coefficient |
| 7 | Kernel groove length |
| 8 | Class: 1 = Kama, 2 = Rosa, 3 = Canadian |

---

## Context

A finished academic project for the Artificial Intelligence course, built in several stages.

**Authors:** João Vitor Antunes da Silva and Arthur Kenji Murakami

## License

Distributed under the [MIT License](./LICENSE).
