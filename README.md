# GaussianNaiveBayes

Implementação do algoritmo **Naive Bayes Gaussiano** em Python, desenvolvida para a disciplina de Inteligência Artificial.

## Ideia

O **Naive Bayes Gaussiano** é um classificador probabilístico baseado no Teorema de Bayes, projetado para dados contínuos. O algoritmo opera sob a premissa de que todas as variáveis são independentes entre si e assume que a distribuição dos valores de cada variável segue uma curva gaussiana. Durante o treinamento, o modelo calcula a média e a variância de cada atributo por classe e, posteriormente, utiliza esses valores para estimar a probabilidade de novas amostras pertencerem a cada categoria e classificá-las pela maior probabilidade.

## Dataset

Utiliza o [Seeds Dataset](https://archive.ics.uci.edu/dataset/236/seeds) (`seeds_dataset.txt`), com 210 amostras de grãos de trigo de três variedades. Cada linha possui 7 atributos contínuos e a classe:

| Coluna | Atributo                                 |
|--------|------------------------------------------|
| 1      | Área (A)                                 |
| 2      | Perímetro (P)                            |
| 3      | Compacidade (C = 4πA/P²)                 |
| 4      | Comprimento do grão                      |
| 5      | Largura do grão                          |
| 6      | Coeficiente de assimetria                |
| 7      | Comprimento do sulco do grão             |
| 8      | Classe: 1 = Kama, 2 = Rosa, 3 = Canadian |

## O que foi implementado

### Classe `GaussianNaiveBayes`

- **`fit(X, y)`**: para cada classe, estima os *priors* (frequência da classe no treino) e a média e a variância de cada atributo. É somada às variâncias uma pequena suavização (`var_smoothing`, por padrão `1e-9` vezes a maior variância entre os atributos, como no scikit-learn) para evitar divisões por zero.
- **`predict(X)`**: calcula, para cada amostra e cada classe, o log-posteriori

  `log P(c) + Σ_j log N(x_j | μ_cj, σ²_cj)`

  e retorna a classe de maior valor. O uso de logaritmos evita *underflow* numérico ao multiplicar muitas probabilidades pequenas.
- **`validate(y_predicted, y_expected)`**: monta e imprime a **matriz de confusão** (linhas: classe predita; colunas: classe esperada), a taxa de acerto por classe e a acurácia geral.

### Funções auxiliares

- **`load_dataset(path)`**: lê o arquivo de texto e separa os atributos (`X`) das classes (`y`).
- **`divide_conjunto(X, y, tam_teste, seed)`**: divisão em treino e teste. Cada classe é embaralhada separadamente (com uma seed fixa, para reprodutibilidade) e a fração `tam_teste` (25% por padrão) de cada uma vai para o teste, mantendo a proporção entre as classes nos dois conjuntos.
- **`converte_conjuntos(X_treino, X_teste)`**: centraliza os dados subtraindo a média do **treino** (`x - μ`) tanto do treino quanto do teste.
- **`plota_gaussianas(modelo)`**: gera um gráfico com a curva gaussiana de cada classe para cada um dos 7 atributos, permitindo visualizar quais atributos separam melhor as classes (o gráfico gerado está em `gaussianas.png`).

### Fluxo do `main.py`

1. Carrega o dataset.
2. Divide o conjunto em treino e teste.
3. Aplica uma normalização com os dados a partir da média do conjunto de treino.
4. Treina o modelo (`fit`).
5. Classifica o conjunto de teste (`predict`).
6. Exibe a matriz de confusão, os acertos por classe e a acurácia (`validate`).
7. Plota as gaussianas de cada classe por atributo.

## Estrutura

```
.
├── main.py             # Implementação do classificador, divisão dos dados e gráficos
├── seeds_dataset.txt   # Dataset utilizado
├── README.md
└── .gitignore
```

## Configuração

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install numpy matplotlib
```

## Execução

```bash
python main.py        # treina, valida e plota as gaussianas
```
