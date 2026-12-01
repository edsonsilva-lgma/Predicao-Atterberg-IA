# Predição de Limites de Atterberg e Granulometria com Machine Learning

Este repositório contém o código e os dados do trabalho desenvolvido para a disciplina EQM2118 – Modelagem Matemática com Aplicação de Inteligência Artificial, da PUC-Rio.

## Objetivo

O projeto utiliza modelos de Machine Learning para:
1. Classificar solos como plásticos ou não plásticos a partir da granulometria.
2. Prever os Limites de Atterberg (wL e wP) a partir da granulometria (modelo direto).
3. Prever as frações de areia e argila a partir dos limites de consistência (modelo inverso).
4. Analisar criticamente as limitações da granulometria em capturar a mineralogia dos solos.

## Base de Dados

- 232 amostras de solos brasileiros, coletadas de diferentes regiões e laboratórios.
- Variáveis: granulometria, Limites de Atterberg (wL, wP, IP) e massa específica dos grãos (Gs).
- Tratamento de dados: valores ausentes em frações granulométricas foram preenchidos com zero; solos sem limites foram classificados como não plásticos.

## Modelos Utilizados

- Random Forest (Regressão e Classificação)
- Regressão Logística
- Support Vector Regression (SVR)
- Gradient Boosting
- Regressão Linear (baseline)

## Resultados Principais

### Classificação (Plástico vs Não Plástico)
- Melhor modelo: Regressão Logística
- Acurácia: 90.5%
- F1-Score (Plástico): 0.94

### Modelo Direto (Granulometria → Limites)
- Melhor modelo: Random Forest
- wL: R² = 0.337 | MAE = 10.74%
- wP: R² = 0.299 | MAE = 6.97%
- Teste Cego 70/30 (wL): R² = 0.64

### Modelo Inverso (Limites → Areia e Argila)
- Melhor modelo: Random Forest
- Areia: R² = 0.370 | MAE = 10.53%
- Argila: R² = 0.274 | MAE = 11.98%
- Teste Cego 70/30 (Areia): R² = 0.55

## Análise Crítica

A análise de erros revelou que os maiores desvios ocorrem em solos com mineralogia atípica (argilas orgânicas e expansivas de regiões de mangue, como Guaratiba e Santa Cruz). Isso indica que a granulometria, sozinha, não consegue capturar a mineralogia, e que a IA é uma ferramenta de triagem preliminar, não um substituto dos ensaios de caracterização mineralógica.

## Como Executar

1. Clone o repositório:
   git clone https://github.com/[seu-usuario]/Predicao-Atterberg-IA.git

2. Instale as dependências:
   pip install -r requirements.txt

3. Execute o script principal:
   python main.py

## Estrutura do Repositório

Predicao-Atterberg-IA/
├── README.md
├── requirements.txt
├── main.py
├── data/
│   └── LL_LP_Caracteriz_dados_2026_2_rev2A.xlsx
└── results/
    ├── feature_importance.png
    └── outlier_analysis.png

## Autores

- Edson de Oliveira Silva
- Lucas Daltro Miguez

## Referências

- ASTM D4318 – Standard Test Methods for Liquid Limit, Plastic Limit, and Plasticity Index of Soils.
- Breiman, L. (2001). Random Forests. Machine Learning, 45(1), 5-32.
- Literatura sobre aplicações de Machine Learning em Geotecnia.