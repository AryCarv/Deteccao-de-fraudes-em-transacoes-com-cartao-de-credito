# Detecção de Fraudes em Transações com Cartão de Crédito

<p align="center">
  <strong>Projeto de Machine Learning | Python | Classificação desbalanceada | Explainable AI</strong>
</p>

<p align="center">
  <img src="https://img.shields.io/badge/Python-3.x-blue?logo=python&logoColor=white" alt="Python">
  <img src="https://img.shields.io/badge/Jupyter-Notebook-orange?logo=jupyter&logoColor=white" alt="Jupyter Notebook">
  <img src="https://img.shields.io/badge/scikit--learn-Machine%20Learning-F7931E?logo=scikitlearn&logoColor=white" alt="scikit-learn">
  <img src="https://img.shields.io/badge/SHAP-Explainability-7A3E9D" alt="SHAP">
</p>

## Visão geral

Este projeto explora o uso de **Machine Learning para identificar transações potencialmente fraudulentas com cartão de crédito**. O trabalho percorre as principais etapas de um fluxo de Ciência de Dados: carregamento e exploração dos dados, preparação das variáveis, treinamento de classificadores, avaliação de desempenho, ajuste do limiar de decisão e interpretação das previsões.

O principal desafio é o forte desbalanceamento da base: aproximadamente **99,83% das transações são legítimas e apenas 0,17% são fraudulentas**. Nesse cenário, a acurácia isolada pode transmitir uma impressão equivocada de desempenho. Por isso, a análise dá atenção especial ao *recall*, à precisão e ao F1-score da classe fraudulenta.

O projeto foi desenvolvido como desafio de projeto **DIO / Santander** e está organizado em um notebook Python.

## Objetivos

- Explorar uma base pública de transações com cartão de crédito.
- Investigar o desbalanceamento entre transações legítimas e fraudulentas.
- Preparar e transformar variáveis para os experimentos de classificação.
- Treinar e comparar Regressão Logística, Random Forest e XGBoost.
- Avaliar os modelos com métricas adequadas a um problema de classes raras.
- Analisar o efeito da alteração do limiar de decisão.
- Explorar técnicas de undersampling e oversampling.
- Examinar a importância das variáveis e interpretar o modelo com SHAP.
- Realizar uma busca inicial de hiperparâmetros com GridSearchCV.

## Notebook

O desenvolvimento, os códigos, as explicações e as saídas dos experimentos estão no notebook:

📓 **[Detecção de fraudes em transações de cartão de crédito](./Detecção_de_fraudes_em_transações_de_cartão_de_crédito.ipynb)**

O notebook contém resultados e visualizações salvos, permitindo acompanhar as etapas e entender as decisões tomadas durante a análise.

## Base de dados

O projeto utiliza a base pública **Credit Card Fraud Detection**, carregada diretamente de seu endereço na nuvem pelo `pandas`, sem a necessidade de manter o arquivo CSV no repositório.

- **Fonte:** [Dataset Credit Card Fraud Detection](https://storage.googleapis.com/download.tensorflow.org/data/creditcard.csv)
- **Formato:** arquivo CSV
- **Variável-alvo:** `Class`
- **Classe 0:** transação legítima
- **Classe 1:** transação fraudulenta

### Principais variáveis

| Variável | Descrição |
|---|---|
| `Time` | Variável temporal que registra o momento da transação na base. |
| `V1` a `V28` | Variáveis numéricas transformadas por PCA para proteção de informações sensíveis. |
| `Amount` | Valor da transação. |
| `Class` | Variável-alvo: `0` para transação legítima e `1` para fraude. |
| `Amount_log` | Variável derivada de `Amount` por meio da transformação `numpy.log1p`. |
| `Amount_scaled` | Variável derivada de `Amount` após padronização com `StandardScaler`. |

### Desafio do desbalanceamento

A distribuição observada no notebook é:

| Classe | Significado | Proporção |
|---|---|---:|
| `0` | Transações legítimas | 99,8273% |
| `1` | Transações fraudulentas | 0,1727% |

Um classificador que previsse todas as transações como legítimas poderia apresentar uma acurácia elevada e, ainda assim, não identificar nenhuma fraude. Por esse motivo, o desempenho precisa ser analisado considerando especificamente a classe `1`.

## Tecnologias e bibliotecas

| Tecnologia | Aplicação no projeto |
|---|---|
| **Python** | Linguagem utilizada no desenvolvimento. |
| **Pandas** | Carregamento e manipulação dos dados. |
| **NumPy** | Transformação de variáveis numéricas. |
| **Matplotlib** | Construção dos gráficos de avaliação e importância. |
| **scikit-learn** | Pré-processamento, divisão dos dados, modelos, métricas, Pipeline e GridSearchCV. |
| **imbalanced-learn** | Experimento com oversampling por meio do SMOTE. |
| **XGBoost** | Treinamento de um modelo de classificação baseado em boosting. |
| **SHAP** | Interpretação da contribuição das variáveis nas previsões do modelo. |
| **Jupyter Notebook / Google Colab** | Ambiente de desenvolvimento e execução. |

## Metodologia e fluxo de trabalho

O notebook está organizado nas seguintes etapas:

### 1. Carregamento e exploração dos dados

A base é carregada diretamente pela URL usando `pandas.read_csv()`. Em seguida, são observadas as primeiras linhas e calculada a proporção das classes com `value_counts(normalize=True)`.

### 2. Engenharia e preparação das variáveis

São criadas duas variáveis derivadas de `Amount`:

- `Amount_log`: utiliza `numpy.log1p()` para reduzir a amplitude dos valores monetários.
- `Amount_scaled`: utiliza `StandardScaler()` para padronizar os valores.

Na sequência, os dados são separados entre variáveis preditoras (`X`) e variável-alvo (`y`). A divisão entre treino e teste utiliza `train_test_split`, com `test_size=0.3`, `stratify=y` e `random_state=42`, preservando a proporção das classes nos dois conjuntos.

### 3. Treinamento e comparação de modelos

Foram experimentados três algoritmos principais:

- **Regressão Logística:** modelo inicial (*baseline*) para estabelecer uma referência de desempenho.
- **Random Forest:** modelo baseado em árvores de decisão, configurado com `class_weight="balanced"` para considerar o desbalanceamento.
- **XGBoost:** modelo baseado em boosting, treinado com `scale_pos_weight=10` e `eval_metric="logloss"`.

Também foi construído um `Pipeline` com `StandardScaler` e `LogisticRegression`, reunindo a padronização e o treinamento em um único fluxo.

### 4. Avaliação dos modelos

A avaliação considera o relatório de classificação (`classification_report`), a curva ROC, a área sob a curva ROC (ROC-AUC) e a curva Precision-Recall.

As métricas de maior interesse são:

- **Recall:** proporção das fraudes reais que o modelo conseguiu identificar. Um recall maior significa menos fraudes não detectadas.
- **Precisão (*Precision*):** proporção das transações sinalizadas como fraude que realmente são fraudulentas.
- **F1-score:** média harmônica entre precisão e recall, útil para observar o equilíbrio entre as duas métricas.
- **ROC-AUC:** mede a capacidade de discriminação do modelo em diferentes limiares de decisão. No notebook, esse indicador foi calculado para a Regressão Logística inicial.

### 5. Ajuste do limiar de decisão (*threshold*)

Além do limiar padrão de `0.5`, foi testado o valor `0.3` com as probabilidades produzidas pela Regressão Logística inicial. A alteração aumentou o recall da classe fraudulenta, ao custo de uma pequena redução na precisão.

### 6. Técnicas de balanceamento

O notebook apresenta experimentos de:

- **Undersampling:** redução da quantidade de registros da classe majoritária.
- **Oversampling com SMOTE:** geração de amostras sintéticas para aumentar a representação da classe minoritária.

Esses procedimentos são demonstrados no código, mas seus conjuntos resultantes não são utilizados nos treinamentos comparativos apresentados nos relatórios de classificação.

### 7. Importância das variáveis e explicabilidade

O notebook apresenta o gráfico de importância das variáveis do XGBoost e utiliza **SHAP** para interpretar o modelo. No gráfico SHAP de barras, calculado sobre as primeiras 100 amostras do conjunto de teste, `V4` e `V14` aparecem como as variáveis com maior contribuição média absoluta, seguidas por `V12`, `V10` e `V3`.

### 8. Ajuste de hiperparâmetros

Foi realizada uma busca inicial com `GridSearchCV`, utilizando `recall` como critério de seleção, validação cruzada com `cv=3` e as combinações:

- `max_depth`: 3 e 5;
- `n_estimators`: 50 e 100.

A melhor combinação registrada foi `max_depth=5` e `n_estimators=100`.

## Resultados obtidos

Os valores abaixo foram extraídos dos relatórios de classificação já registrados no notebook. As métricas são referentes à **classe 1 (fraude)**, avaliada no conjunto de teste, que contém 148 transações fraudulentas.

| Experimento | Precisão | Recall | F1-score |
|---|---:|---:|---:|
| Regressão Logística inicial | 0,87 | 0,66 | 0,75 |
| Regressão Logística com threshold 0,3 | 0,85 | 0,71 | 0,77 |
| Random Forest (`class_weight="balanced"`) | 0,84 | 0,76 | 0,79 |
| Regressão Logística em Pipeline | 0,86 | 0,61 | 0,72 |
| XGBoost (`scale_pos_weight=10`) | **0,94** | **0,78** | **0,85** |

**ROC-AUC da Regressão Logística inicial:** `0.9297`.

### Leitura dos resultados

- O **XGBoost** apresentou o maior F1-score (`0,85`), a maior precisão (`0,94`) e o maior recall (`0,78`) entre os experimentos reportados.
- O **Random Forest** obteve recall de `0,76` e F1-score de `0,79`, apresentando desempenho competitivo na identificação da classe minoritária.
- Ao reduzir o threshold da Regressão Logística de `0,5` para `0,3`, o recall aumentou de `0,66` para `0,71`, enquanto a precisão passou de `0,87` para `0,85`. Esse resultado ilustra a relação de compromisso entre detectar mais fraudes e gerar mais alertas incorretos.
- A acurácia aparece arredondada para `1,00` nos relatórios, mas não deve ser interpretada isoladamente como evidência de um detector de fraudes eficaz, devido ao forte desbalanceamento da base.

Os resultados representam os experimentos executados neste notebook e não devem ser interpretados como uma validação de uso em ambiente financeiro real.

## Como executar

### Opção 1 — Google Colab

1. Faça o download do arquivo `.ipynb` deste repositório.
2. Acesse o [Google Colab](https://colab.research.google.com/).
3. Selecione **Arquivo → Fazer upload de notebook** e escolha o arquivo.
4. Execute as células em ordem, de cima para baixo.
5. Caso alguma biblioteca não esteja disponível no ambiente, instale-a conforme as instruções abaixo.

### Opção 2 — Ambiente local com Jupyter

Clone o repositório:

```bash
git clone https://github.com/SEU-USUARIO/SEU-REPOSITORIO.git
cd SEU-REPOSITORIO
```

Instale as bibliotecas utilizadas:

```bash
pip install pandas numpy matplotlib scikit-learn imbalanced-learn xgboost shap jupyter
```

Inicie o Jupyter Notebook:

```bash
jupyter notebook
```

Abra o arquivo `.ipynb` e execute as células em sequência. É necessária uma conexão com a internet para carregar o dataset diretamente da URL.

> **Observação:** o endereço `SEU-USUARIO/SEU-REPOSITORIO` deve ser substituído pelo endereço real do repositório após sua publicação no GitHub.

## Estrutura do repositório

```text
.
├── README.md
└── Detecção_de_fraudes_em_transações_de_cartão_de_crédito.ipynb
```

O dataset CSV não é armazenado neste repositório: o notebook realiza a leitura diretamente da fonte pública. Essa escolha evita adicionar ao GitHub um arquivo de dados desnecessário para a execução do projeto.

## Pontos de atenção e oportunidades de evolução

O notebook registra experimentos importantes, mas também deixa oportunidades para fortalecer a confiabilidade metodológica e ampliar a análise:

1. **Evitar vazamento de dados no pré-processamento:** o `StandardScaler` usado para criar `Amount_scaled` é ajustado antes da divisão entre treino e teste. O ideal é ajustar transformações somente com os dados de treino, por meio de um Pipeline.
2. **Aplicar balanceamento somente no treino:** o SMOTE é aplicado ao conjunto completo (`X`, `y`) antes da divisão, e os dados reamostrados não são usados nos modelos apresentados. Em uma próxima versão, a reamostragem deve ocorrer apenas dentro do conjunto de treino, preferencialmente em um Pipeline do imbalanced-learn.
3. **Completar a avaliação após o GridSearchCV:** o notebook identifica os melhores hiperparâmetros, mas ainda não treina e avalia um modelo final com essa combinação.
4. **Aprimorar o ajuste do threshold:** selecionar o limiar com dados de validação e reservar o conjunto de teste para a avaliação final.
5. **Tratar os avisos registrados:** a Regressão Logística inicial apresenta um aviso de convergência, e a execução do XGBoost informa que o parâmetro `use_label_encoder` não é utilizado na versão instalada. Esses pontos podem ser revisados em uma próxima execução.
6. **Ampliar os experimentos:** comparar sistematicamente os resultados com e sem undersampling e SMOTE, testar outras combinações de hiperparâmetros e explorar atributos comportamentais relacionados à sequência temporal das transações.
7. **Aprimorar a reprodutibilidade:** definir sementes aleatórias também nos experimentos que ainda não as especificam, como o SMOTE e o XGBoost.

Esses pontos são apresentados como melhorias futuras; não são resultados já demonstrados pelo notebook.

## Considerações finais

Este projeto demonstra um fluxo aplicado de classificação para detecção de fraudes em transações com cartão de crédito, com atenção especial aos desafios de bases altamente desbalanceadas. Além de treinar diferentes algoritmos, o trabalho explora métricas mais adequadas à classe minoritária, ajuste do limiar de decisão, técnicas de balanceamento, otimização de hiperparâmetros e explicabilidade com SHAP.

O principal aprendizado é que **um modelo de detecção de fraudes não deve ser avaliado apenas pela acurácia**. É necessário compreender quantas fraudes são identificadas, quantos alertas são realmente relevantes e quais variáveis influenciam as previsões.

---

<p align="center">
  Projeto desenvolvido para fins de estudo e portfólio em Ciência de Dados e Machine Learning.
</p>
