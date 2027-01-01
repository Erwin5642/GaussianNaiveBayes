"""Naive Bayes Gaussiano."""
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from numpy.typing import NDArray

CAMINHO_DATASET: Path = Path(__file__).resolve().parent.parent / 'data' / 'seeds_dataset.txt'
SEED: int = 6
TAM_TESTE: float = 0.25
NOMES_CLASSES: dict[int, str] = {1: 'Kama', 2: 'Rosa', 3: 'Canadian'}
NOMES_ATRIBUTOS: list[str] = [
    'Área (A)', 'Perímetro (P)', 'Compacidade (C = 4πA/P²)', 'Comprimento do grão',
    'Largura do grão', 'Coeficiente de assimetria', 'Comprimento do sulco do grão',
]


class GaussianNaiveBayes:
    def __init__(self, var_smoothing: float = 1e-9) -> None:
        self.var_smoothing: float = var_smoothing
        self._classes: NDArray[np.int_] | None = None
        self._priors: NDArray[np.float64] | None = None
        self._means: NDArray[np.float64] | None = None
        self._vars: NDArray[np.float64] | None = None

    def fit(self, X: NDArray[np.float64], y: NDArray[np.int_]) -> 'GaussianNaiveBayes':
        """Estima priors, médias e variâncias de cada atributo por classe."""
        X = np.asarray(X, dtype=np.float64)
        y = np.asarray(y)

        n_samples: int
        n_features: int
        n_samples, n_features = X.shape

        # Suavizacao como no scikit-learn: fracao da maior variancia entre os atributos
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
        """Retorna a classe de maior log-posteriori para cada amostra."""
        if self._classes is None or self._priors is None or self._means is None or self._vars is None:
            raise RuntimeError("O modelo precisa ser treinado com fit antes de predict.")

        X = np.asarray(X, dtype=np.float64)

        posteriors: list[NDArray[np.float64]] = []

        for idx, _ in enumerate(self._classes):
            log_likelihood: NDArray[np.float64] = -0.5 * np.sum(
                np.log(2.0 * np.pi * self._vars[idx]) + ((X - self._means[idx]) ** 2) / self._vars[idx], axis=1)
            posteriors.append(np.log(self._priors[idx]) + log_likelihood)

        posteriors: NDArray[np.float64] = np.array(posteriors).T
        return self._classes[np.argmax(posteriors, axis=1)]

    def validate(self, y_predicted: NDArray[np.int_], y_expected: NDArray[np.int_]):
        """ Retorna a taxa de acerto para cada classe """
        if self._classes is None or self._priors is None or self._means is None or self._vars is None:
            raise RuntimeError("O modelo precisa ser treinado com fit antes de predict.")

        n_classes: int = len(self._classes)
        confusion_matrix: NDArray[np.int_] = np.zeros((n_classes, n_classes), dtype=int)

        # Linhas: classe predita; colunas: classe esperada
        for y_p, y_e in zip(y_predicted, y_expected):
            confusion_matrix[y_p - 1][y_e - 1] += 1

        print('Matriz de confusao (linhas: predito, colunas: esperado)')
        print(' ' * 9 + f'{"Esperado":^{7 * n_classes - 1}}')
        print('┌────────┬' + '──────┬' * (n_classes - 1) + '──────┐')
        print(f'│{"Predito":^8}│' + '│'.join(f'{c:^6}' for c in self._classes) + '│')
        print('├────────┼' + '──────┼' * (n_classes - 1) + '──────┤')
        for i in range(n_classes):
            print(f'│{self._classes[i]:^8}│' + '│'.join(f'{v:^6}' for v in confusion_matrix[i]) + '│')
        print('└────────┴' + '──────┴' * (n_classes - 1) + '──────┘')

        print('Acertos por classe')
        for i in range(n_classes):
            hit = confusion_matrix[i][i]
            total = confusion_matrix[:, i].sum()
            print(f'Classe {self._classes[i]}: {hit} de {total}, ou seja, {hit / total * 100:.2f} %')

        print(f'Acuracia: {np.trace(confusion_matrix) / confusion_matrix.sum() * 100:.2f} %')


def load_dataset(path: str | Path) -> tuple[NDArray[np.float64], NDArray[np.int_]]:
    """Le o dataset e retorna (X, y) como numpy.ndarray."""
    dados: NDArray[np.float64] = np.loadtxt(path, dtype=float)
    X: NDArray[np.float64] = dados[:, :7]
    y: NDArray[np.int_] = dados[:, 7].astype(int)
    return X, y


def divide_conjunto(
        X: NDArray[np.float64], y: NDArray[np.int_], tam_teste: float, seed: int
) -> tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.int_], NDArray[np.int_]]:
    """Divide o dataset em um conjunto de treinamento e teste."""
    rng: np.random.Generator = np.random.default_rng(seed)

    indices_treino: list[int] = []
    indices_teste: list[int] = []

    for classe in np.unique(y):
        indices_classe: NDArray[np.int_] = np.where(y == classe)[0]
        rng.shuffle(indices_classe)

        qtd_teste: int = int(len(indices_classe) * tam_teste)

        indices_teste.extend(indices_classe[:qtd_teste])
        indices_treino.extend(indices_classe[qtd_teste:])

    arr_treino: NDArray[np.int_] = np.array(indices_treino)
    arr_teste: NDArray[np.int_] = np.array(indices_teste)
    rng.shuffle(arr_treino)
    rng.shuffle(arr_teste)

    return X[arr_treino], X[arr_teste], y[arr_treino], y[arr_teste]


def converte_conjuntos(
        X_treino: NDArray[np.float64], X_teste: NDArray[np.float64]
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Faz o calculo de conversao x-u, com u a media do treino."""
    u: NDArray[np.float64] = np.mean(X_treino, axis=0)

    X_treino_conv: NDArray[np.float64] = X_treino - u
    X_teste_conv: NDArray[np.float64] = X_teste - u

    return X_treino_conv, X_teste_conv


def plota_gaussianas(modelo: GaussianNaiveBayes) -> None:
    """Plota a curva gaussiana de cada classe para cada atributo."""
    fig, eixos = plt.subplots(2, 4, figsize=(16, 8))
    for j, ax in enumerate(eixos.ravel()[:7]):
        dp = np.sqrt(modelo._vars[:, j])
        x = np.linspace((modelo._means[:, j] - 4 * dp).min(), (modelo._means[:, j] + 4 * dp).max(), 400)
        for i, classe in enumerate(modelo._classes):
            y = np.exp(-(x - modelo._means[i, j]) ** 2 / (2 * dp[i] ** 2)) / (dp[i] * np.sqrt(2 * np.pi))
            ax.plot(x, y, label=NOMES_CLASSES[classe])
        ax.set_title(NOMES_ATRIBUTOS[j], fontsize=10)
        ax.set_xlabel('Valor padronizado')
        ax.set_ylabel('Densidade')
    # Oitavo quadro vazio guarda a legenda
    eixos.ravel()[7].axis('off')
    eixos.ravel()[7].legend(*eixos.ravel()[0].get_legend_handles_labels(), loc='center', fontsize=12)
    fig.tight_layout()
    plt.show()


def main() -> None:
    # Configura a impressao sem limite do numpy
    np.set_printoptions(threshold=np.inf)

    # Faz a leitura do dataset e grava em X e y
    X, y = load_dataset(CAMINHO_DATASET)

    print('Dados carregados')
    """
    print(X)
    print(y)
    """

    X_treino, X_teste, y_treino, y_teste = divide_conjunto(X, y, TAM_TESTE, SEED)

    """
    print('Dados separados')
    print('X_treino')
    print(X_treino)
    print('y_treino')
    print(y_treino)
    print('X_teste')
    print(X_teste)
    print('y_teste')
    print(y_teste)
    """

    X_treino_conv, X_teste_conv = converte_conjuntos(X_treino, X_teste)

    """
    print('Dados convertidos')
    print('X_treino_conv')
    print(X_treino_conv)
    print('X_teste_conv')
    print(X_teste_conv)
    """

    gaussian_nb: GaussianNaiveBayes = GaussianNaiveBayes()

    gaussian_nb.fit(X_treino_conv, y_treino)
    print("Treinamento completo")

    result: NDArray[np.int_] = gaussian_nb.predict(X_teste_conv)
    print("Teste realizado")

    gaussian_nb.validate(result, y_teste)
    print("Conjunto de testes validado")

    plota_gaussianas(gaussian_nb)

if __name__ == "__main__":
    main()
