"""Gaussian Naive Bayes classifier for the UCI Seeds dataset."""
import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from numpy.typing import NDArray

DATASET_PATH: Path = Path(__file__).resolve().parent.parent / 'data' / 'seeds_dataset.txt'
SEED: int = 6
TEST_SIZE: float = 0.25
CLASS_NAMES: dict[int, str] = {1: 'Kama', 2: 'Rosa', 3: 'Canadian'}
FEATURE_NAMES: list[str] = [
    'Area (A)', 'Perimeter (P)', 'Compactness (C = 4πA/P²)', 'Kernel length',
    'Kernel width', 'Asymmetry coefficient', 'Kernel groove length',
]


class GaussianNaiveBayes:
    def __init__(self, var_smoothing: float = 1e-9) -> None:
        self.var_smoothing: float = var_smoothing
        self._classes: NDArray[np.int_] | None = None
        self._priors: NDArray[np.float64] | None = None
        self._means: NDArray[np.float64] | None = None
        self._vars: NDArray[np.float64] | None = None

    def fit(self, X: NDArray[np.float64], y: NDArray[np.int_]) -> 'GaussianNaiveBayes':
        """Estimate class priors and the per-class mean and variance of each feature."""
        X = np.asarray(X, dtype=np.float64)
        y = np.asarray(y)

        n_samples: int
        n_features: int
        n_samples, n_features = X.shape

        # Smoothing as in scikit-learn: a fraction of the largest feature variance
        epsilon: float = self.var_smoothing * np.var(X, axis=0).max()
        classes: NDArray[np.int_]
        counts: NDArray[np.int_]
        classes, counts = np.unique(y, return_counts=True)
        n_classes: int = len(classes)

        means: NDArray[np.float64] = np.zeros((n_classes, n_features))
        variances: NDArray[np.float64] = np.zeros((n_classes, n_features))

        for idx, _class in enumerate(classes):
            X_c: NDArray[np.float64] = X[y == _class]
            means[idx] = np.mean(X_c, axis=0)
            variances[idx] = np.var(X_c, axis=0)

        self._classes = classes
        self._means = means
        self._vars = variances + epsilon
        self._priors = np.asarray(counts / len(y), dtype=np.float64)
        return self

    def predict(self, X: NDArray[np.float64]) -> NDArray[np.int_]:
        """Return the class with the highest log-posterior for each sample."""
        if self._classes is None or self._priors is None or self._means is None or self._vars is None:
            raise RuntimeError("The model must be trained with fit() first.")

        X = np.asarray(X, dtype=np.float64)

        posteriors: list[NDArray[np.float64]] = []

        for idx, _ in enumerate(self._classes):
            log_likelihood: NDArray[np.float64] = -0.5 * np.sum(
                np.log(2.0 * np.pi * self._vars[idx]) + ((X - self._means[idx]) ** 2) / self._vars[idx], axis=1)
            posteriors.append(np.log(self._priors[idx]) + log_likelihood)

        posteriors: NDArray[np.float64] = np.array(posteriors).T
        return self._classes[np.argmax(posteriors, axis=1)]

    def validate(self, y_predicted: NDArray[np.int_], y_expected: NDArray[np.int_]) -> NDArray[np.int_]:
        """Print the confusion matrix and hit rates; return the matrix."""
        if self._classes is None or self._priors is None or self._means is None or self._vars is None:
            raise RuntimeError("The model must be trained with fit() first.")

        n_classes: int = len(self._classes)
        confusion_matrix: NDArray[np.int_] = np.zeros((n_classes, n_classes), dtype=int)

        # Rows: predicted class; columns: expected class
        for y_p, y_e in zip(y_predicted, y_expected):
            confusion_matrix[y_p - 1][y_e - 1] += 1

        print('Confusion matrix (rows: predicted, columns: expected)')
        print(' ' * 12 + f'{"Expected":^{7 * n_classes - 1}}')
        print('┌───────────┬' + '──────┬' * (n_classes - 1) + '──────┐')
        print(f'│{"Predicted":^11}│' + '│'.join(f'{c:^6}' for c in self._classes) + '│')
        print('├───────────┼' + '──────┼' * (n_classes - 1) + '──────┤')
        for i in range(n_classes):
            print(f'│{self._classes[i]:^11}│' + '│'.join(f'{v:^6}' for v in confusion_matrix[i]) + '│')
        print('└───────────┴' + '──────┴' * (n_classes - 1) + '──────┘')

        print('Hits per class')
        for i in range(n_classes):
            hit = confusion_matrix[i][i]
            total = confusion_matrix[:, i].sum()
            print(f'Class {self._classes[i]}: {hit} of {total} ({hit / total * 100:.2f} %)')

        print(f'Accuracy: {np.trace(confusion_matrix) / confusion_matrix.sum() * 100:.2f} %')
        return confusion_matrix


def load_dataset(path: str | Path) -> tuple[NDArray[np.float64], NDArray[np.int_]]:
    """Read the dataset and return (X, y) as numpy arrays."""
    data: NDArray[np.float64] = np.loadtxt(path, dtype=float)
    X: NDArray[np.float64] = data[:, :7]
    y: NDArray[np.int_] = data[:, 7].astype(int)
    return X, y


def split_dataset(
        X: NDArray[np.float64], y: NDArray[np.int_], test_size: float, seed: int
) -> tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.int_], NDArray[np.int_]]:
    """Split the dataset into train and test sets, stratified by class."""
    rng: np.random.Generator = np.random.default_rng(seed)

    train_indices: list[int] = []
    test_indices: list[int] = []

    for label in np.unique(y):
        class_indices: NDArray[np.int_] = np.where(y == label)[0]
        rng.shuffle(class_indices)

        n_test: int = int(len(class_indices) * test_size)

        test_indices.extend(class_indices[:n_test])
        train_indices.extend(class_indices[n_test:])

    train_arr: NDArray[np.int_] = np.array(train_indices)
    test_arr: NDArray[np.int_] = np.array(test_indices)
    rng.shuffle(train_arr)
    rng.shuffle(test_arr)

    return X[train_arr], X[test_arr], y[train_arr], y[test_arr]


def center_sets(
        X_train: NDArray[np.float64], X_test: NDArray[np.float64]
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Center both sets as x - u, where u is the training mean."""
    u: NDArray[np.float64] = np.mean(X_train, axis=0)

    X_train_c: NDArray[np.float64] = X_train - u
    X_test_c: NDArray[np.float64] = X_test - u

    return X_train_c, X_test_c


def show_or_save(fig: plt.Figure, dest: Path | None) -> None:
    """Save the figure to dest if given; otherwise show it on screen."""
    if dest is None:
        plt.show()
        return
    dest.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(dest, dpi=150, bbox_inches='tight')
    plt.close(fig)
    print(f'Figure saved to {dest}')


def plot_gaussians(model: GaussianNaiveBayes, dest: Path | None = None) -> None:
    """Plot the Gaussian curve of each class for every feature."""
    fig, axes = plt.subplots(2, 4, figsize=(16, 8))
    for j, ax in enumerate(axes.ravel()[:7]):
        sd = np.sqrt(model._vars[:, j])
        x = np.linspace((model._means[:, j] - 4 * sd).min(), (model._means[:, j] + 4 * sd).max(), 400)
        for i, label in enumerate(model._classes):
            y = np.exp(-(x - model._means[i, j]) ** 2 / (2 * sd[i] ** 2)) / (sd[i] * np.sqrt(2 * np.pi))
            ax.plot(x, y, label=CLASS_NAMES[label])
        ax.set_title(FEATURE_NAMES[j], fontsize=10)
        ax.set_xlabel('Centered value (x − μ)')
        ax.set_ylabel('Density')
    # The empty eighth panel holds the legend
    axes.ravel()[7].axis('off')
    axes.ravel()[7].legend(*axes.ravel()[0].get_legend_handles_labels(), loc='center', fontsize=12)
    fig.tight_layout()
    show_or_save(fig, dest)


def plot_confusion_matrix(
        confusion_matrix: NDArray[np.int_], classes: NDArray[np.int_], dest: Path | None = None
) -> None:
    """Plot the confusion matrix as a heatmap (rows: predicted, columns: expected)."""
    names = [CLASS_NAMES[c] for c in classes]
    fig, ax = plt.subplots(figsize=(6, 5))
    im = ax.imshow(confusion_matrix, cmap='Blues')
    fig.colorbar(im, ax=ax, label='Samples')

    ax.set_xticks(range(len(names)), names)
    ax.set_yticks(range(len(names)), names)
    ax.set_xlabel('Expected class')
    ax.set_ylabel('Predicted class')
    accuracy = np.trace(confusion_matrix) / confusion_matrix.sum() * 100
    ax.set_title(f'Confusion matrix — accuracy {accuracy:.2f} %')

    threshold = confusion_matrix.max() / 2
    for i in range(confusion_matrix.shape[0]):
        for j in range(confusion_matrix.shape[1]):
            value = confusion_matrix[i, j]
            ax.text(j, i, str(value), ha='center', va='center', fontsize=14,
                    color='white' if value > threshold else 'black')
    fig.tight_layout()
    show_or_save(fig, dest)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description='Gaussian Naive Bayes classifier on the UCI Seeds dataset.')
    parser.add_argument(
        '--save', metavar='DIR', type=Path,
        help='save the plots as PNG files in DIR instead of opening windows',
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    X, y = load_dataset(DATASET_PATH)
    print('Data loaded')

    X_train, X_test, y_train, y_test = split_dataset(X, y, TEST_SIZE, SEED)
    X_train_c, X_test_c = center_sets(X_train, X_test)

    gaussian_nb: GaussianNaiveBayes = GaussianNaiveBayes()
    gaussian_nb.fit(X_train_c, y_train)
    print('Training complete')

    result: NDArray[np.int_] = gaussian_nb.predict(X_test_c)
    print('Prediction complete')

    confusion_matrix = gaussian_nb.validate(result, y_test)
    print('Test set evaluated')

    dest: Path | None = args.save
    plot_gaussians(gaussian_nb, dest / 'gaussians.png' if dest else None)
    plot_confusion_matrix(
        confusion_matrix, gaussian_nb._classes, dest / 'confusion-matrix.png' if dest else None
    )


if __name__ == '__main__':
    main()
