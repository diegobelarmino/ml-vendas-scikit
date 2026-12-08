# Previsão de vendas com Scikit-Learn

Do desafio de 12 pontos à validação temporal honesta: o que a referência faz, onde ela erra e qual é a leitura correta dos números.

## Resumo

| Pergunta | Resultado |
| --- | --- |
| Previsão de dezembro (treino jan–nov) | R$ 3.356,36 contra R$ 3.300,00 → erro de R$ 56,36 (1,71%) |
| R² e MSE do split aleatório (como na referência) | R² 0.9805 e MSE 5.765,31 — altos porque o modelo viu dezembro no treino |
| Previsão in-sample de dezembro | R$ 3.339,74 — não é previsão, é ajuste |
| Melhor modelo na série de 48 meses | Regressão linear (MAE R$ 81,91) |
| Melhor baseline | Ingênuo (último valor) (MAE R$ 325,43) |

## 1. O que o desafio pede

Criar um modelo com Scikit-Learn que prevê vendas mensais a partir de 12 pontos (janeiro a dezembro, de 2.000 a 3.300), avaliar com MSE e R² e prever dezembro.

## 2. O que a referência faz — e os três problemas

| Prática da referência | Problema |
| --- | --- |
| `train_test_split(test_size=0.2)` sem `shuffle=False` | Em série temporal o teste tem que ser o futuro. Com split aleatório, dezembro cai no treino e o modelo prevê o que já viu. |
| Prever dezembro com modelo treinado nos 12 meses | É previsão **in-sample**: o ponto previsto estava no treino. O valor sai quase perfeito e não mede capacidade de prever. |
| R² sobre 3 pontos de teste | R² com 3 observações é instável e otimista. Serve para comparar modelos no mesmo conjunto, não como nota de qualidade. |

Além disso, `previsao_dezembro` é usada no notebook antes de ser definida — a célula de impressão referencia uma variável que só existe no `script.py`.

## 3. Os 12 meses, do jeito certo

Treinando em janeiro–novembro e prevendo dezembro como holdout real:

| Métrica | Valor |
| --- | --- |
| Coeficiente (R$ por mês) | 115,45 |
| Intercepto | 1.970,91 |
| Previsão de dezembro | R$ 3.356,36 |
| Valor real | R$ 3.300,00 |
| Erro absoluto | R$ 56,36 |
| Erro percentual | 1,71% |
| MSE (1 ponto de teste) | 3.176,86 |
| MSE do split aleatório | 5.765,31 |
| R² do split aleatório | 0.9805 |

Com 12 pontos quase perfeitamente lineares, uma reta já resolve: o coeficiente de 115,45 por mês descreve a série inteira. O desafio é de ajuste, não de previsão — e é importante dizer isso.

## 4. Série de 48 meses: comparando modelos de verdade

Os 12 pontos não permitem comparar modelos. Por isso o projeto gera uma série sintética de 48 meses com tendência, sazonalidade e ruído conhecidos (gerador documentado em `dados.py`), e valida com `TimeSeriesSplit` — quatro janelas crescentes, treino sempre no passado, teste sempre no futuro.

| Modelo | Tipo | MAE | MSE | RMSE | MAPE | R² |
| --- | --- | --- | --- | --- | --- | --- |
| Regressão linear | Modelo | R$ 81,91 | 10.647,62 | R$ 99,34 | 2,56% | 0.7818 |
| Ingênuo (último valor) | Baseline | R$ 325,43 | 175.831,46 | R$ 365,96 | 9,66% | -1.6728 |
| Random forest | Modelo | R$ 372,16 | 180.296,97 | R$ 403,60 | 11,57% | -3.7034 |
| Sazonal (ano anterior) | Baseline | R$ 549,51 | 317.074,57 | R$ 562,61 | 16,80% | -7.0940 |
| Média histórica | Baseline | R$ 780,14 | 695.561,64 | R$ 817,12 | 22,63% | -14.9505 |
| Gradient boosting | Modelo | R$ 780,14 | 695.561,64 | R$ 817,12 | 22,63% | -14.9505 |

O melhor modelo é **Regressão linear**, com MAE de R$ 81,91. O melhor baseline é **Ingênuo (último valor)**, com R$ 325,43. A diferença entre eles é o que o machine learning realmente agrega — e é isso que precisa ser reportado, não o R².

Baselines não têm features: eles repetem o último valor, o mesmo mês do ano anterior ou a média. São o piso que qualquer modelo precisa superar.

### Por que as árvores perdem aqui

Random forest erra R$ 372,16 e gradient boosting R$ 780,14, contra R$ 81,91 da regressão linear. Não é falta de ajuste: é **extrapolação**. Árvore devolve a média da folha e nunca prevê valor fora do intervalo de `tendencia` visto no treino. Como o teste está sempre no futuro, `tendencia` cai fora do intervalo — e o modelo achata. No último fold, o gradient boosting prevê o mesmo valor para os 9 meses de teste (desvio padrão zero), o que explica o MAE idêntico ao da média histórica.

O R² negativo na tabela confirma: o modelo ficou pior que prever a média. Isso não quer dizer que árvore seja ruim: com defasagens (`lag_1`, `lag_12`) em vez de índice de tempo, ela costuma competir de igual para igual. O erro está em usar uma feature que só faz sentido extrapolada.

## 5. Projeção dos próximos 6 meses

Com **Regressão linear** treinado em toda a série, a projeção é:

| Mês | Previsão |
| --- | --- |
| 01/2025 | R$ 4.360,01 |
| 02/2025 | R$ 4.514,08 |
| 03/2025 | R$ 4.595,45 |
| 04/2025 | R$ 4.594,66 |
| 05/2025 | R$ 4.524,29 |
| 06/2025 | R$ 4.415,54 |

A projeção usa apenas tendência e sazonalidade — não lags. Modelo com lag é melhor para prever um passo à frente, mas para 6 meses exigiria previsão recursiva (alimentar a saída como entrada), onde o erro se acumula. A escolha está explícita em vez de escondida.

## 6. Limitações

- A série sintética tem estrutura **conhecida**: tendência linear e sazonalidade senoidal. Modelos lineares vão bem nela por construção — não é prova de que funcionariam em venda real.
- Com dados reais, o próximo passo seria incluir preço, promoção, feriado e regressores externos, e testar validação com mais folds.
- MAE e RMSE estão em reais e são comparáveis entre modelos; MAPE ajuda a comunicar, mas distorce quando a venda é pequena.
- Nenhum modelo aqui captura choque (pandemia, ruptura de estoque). Previsão de série temporal assume continuidade do processo.

## 7. Figuras

### Holdout real: treino até novembro, previsão de dezembro

![Holdout real: treino até novembro, previsão de dezembro](desafio.png)

### Distribuição das vendas nos 12 meses

![Distribuição das vendas nos 12 meses](distribuicao_vendas.png)

### Série sintética de 48 meses

![Série sintética de 48 meses](serie_sintetica.png)

### MAE por modelo, incluindo baselines

![MAE por modelo, incluindo baselines](comparacao_modelos.png)

### Projeção dos próximos 6 meses

![Projeção dos próximos 6 meses](previsao_futura.png)

### Resíduos do melhor modelo no último fold

![Resíduos do melhor modelo no último fold](residuos.png)

## 8. Como reproduzir

```bash
pip install -e ".[dev]"
vendas resumo        # números principais
vendas relatorio     # reports/relatorio.md + figuras
pytest
```

