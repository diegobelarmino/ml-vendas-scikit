# Previsão de vendas com Scikit-Learn

[![CI](https://github.com/diegobelarmino/ml-vendas-scikit/actions/workflows/ci.yml/badge.svg)](https://github.com/diegobelarmino/ml-vendas-scikit/actions/workflows/ci.yml)
[![Python](https://img.shields.io/badge/python-3.10%20%7C%203.11%20%7C%203.12%20%7C%203.13-blue.svg)](https://www.python.org/downloads/)
[![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE)

Do desafio de 12 pontos à validação temporal honesta: prever vendas mensais sem
enganar a si mesmo com métrica inflada.

Desafio da jornada de IA da [Rocketseat](https://app.rocketseat.com.br/projects/desenvolvimento-de-ia-meu-primeiro-modelo-com-scikit-learn).

## O desafio

Doze meses de vendas (janeiro a dezembro, de R$ 2.000 a R$ 3.300). Treinar um
modelo com Scikit-Learn, avaliar com MSE e R² e prever dezembro.

## Resultado

| O que | Valor |
| --- | --- |
| Previsão de dezembro (treino jan–nov) | **R$ 3.356,36** |
| Dezembro real | R$ 3.300,00 |
| Erro absoluto | R$ 56,36 (**1,71%**) |
| MSE do holdout (1 ponto) | 3.176,86 |
| R² e MSE do split aleatório (como a referência) | 0,9805 e 5.765,31 — **inflados** |
| Previsão in-sample de dezembro | R$ 3.339,74 — ajuste, não previsão |

## Os três problemas da resolução de referência

| Prática | Problema |
| --- | --- |
| `train_test_split` com shuffle (padrão) | Em série temporal o teste tem que ser o futuro. Com split aleatório, dezembro cai no treino e o modelo "prevê" o que já viu. |
| Prever dezembro com o modelo treinado nos 12 meses | É previsão **in-sample**. O valor sai quase perfeito porque o ponto estava no treino. |
| R² sobre 3 pontos de teste | R² com 3 observações é instável e otimista. Compara modelos no mesmo conjunto, não serve como nota. |

O notebook também usa `previsao_dezembro` antes de defini-la — a célula de
impressão referencia uma variável que só existe no `script.py`, e a execução
sequencial quebra ali.

## Série de 48 meses: comparando modelos de verdade

Doze pontos não permitem comparar modelos. O projeto gera uma série sintética de
48 meses com tendência, sazonalidade e ruído conhecidos (gerador documentado em
`src/vendas/dados.py`) e valida com `TimeSeriesSplit` — quatro janelas crescentes,
treino sempre no passado, teste sempre no futuro.

| Modelo | MAE | MAPE |
| --- | --- | --- |
| **Regressão linear** | **R$ 81,91** | **2,56%** |
| Ingênuo (último valor) | R$ 325,43 | 9,66% |
| Random forest | R$ 372,16 | 11,57% |
| Sazonal (ano anterior) | R$ 549,51 | 16,80% |
| Média histórica | R$ 780,14 | 22,63% |
| Gradient boosting | R$ 780,14 | 22,63% |

### Por que as árvores perdem

Não é ajuste, é **extrapolação**. Árvore devolve a média da folha e nunca prevê
valor fora do intervalo de `tendencia` visto no treino. Como o teste está sempre
no futuro, a tendência cai fora do intervalo e o modelo achata: no último fold o
gradient boosting prevê o mesmo valor para os 9 meses de teste (desvio padrão
zero), o que explica o MAE idêntico ao da média histórica.

Com defasagens (`lag_1`, `lag_12`) em vez do índice de tempo, árvore costuma
competir de igual para igual. O erro está em usar uma feature que só faz sentido
extrapolada.

## Projeção

Com a regressão linear treinada em toda a série:

| Mês | Previsão |
| --- | --- |
| 01/2025 | R$ 4.360,01 |
| 02/2025 | R$ 4.514,08 |
| 03/2025 | R$ 4.595,45 |
| 04/2025 | R$ 4.594,66 |
| 05/2025 | R$ 4.524,29 |
| 06/2025 | R$ 4.415,54 |

## Como rodar

```bash
python -m venv .venv
# Windows
.venv\Scripts\activate
# Linux/macOS
source .venv/bin/activate

pip install -e ".[dev]"
vendas resumo        # números principais
vendas relatorio     # reports/relatorio.md + 6 figuras
```

Sem o console script: `python -m vendas relatorio`.

## Notebook

`notebooks/desafio.ipynb` — execução passo a passo do enunciado, com as saídas salvas.

Diferente do notebook de referência, este roda de ponta a ponta: cada célula depende
apenas das anteriores, e a CI executa o arquivo inteiro a cada push. Se uma célula
quebrar, o build fica vermelho.

## Estrutura

```text
src/vendas/
  dados.py      12 meses do desafio + gerador sintético documentado
  features.py   tendência, seno/cosseno do mês, lags
  modelos.py    baselines e os três modelos candidatos
  avaliacao.py  MAE, RMSE, MAPE, R² e TimeSeriesSplit
  graficos.py   cinco figuras
  relatorio.py  monta reports/relatorio.md
  cli.py        vendas resumo | relatorio
tests/          49 testes
reports/        relatorio.md + 6 figuras
```

## Decisões de método

- **Split cronológico, nunca aleatório.** O teste é o futuro; o resto é vazamento.
- **Baselines obrigatórios.** Se o modelo não vence "repetir o último valor", ele
  não resolve o problema.
- **Mês em seno/cosseno.** `mes_numero` como número puro coloca dezembro longe de
  janeiro, embora sejam vizinhos no calendário.
- **Métricas em reais.** MAE e RMSE são interpretáveis pelo negócio; MAPE comunica
  bem, mas distorce com venda pequena.
- **Série sintética declarada.** Estrutura conhecida é limitação, não fraude —
  está escrita no relatório e no README.

## Limitações

- A série sintética tem tendência linear e sazonalidade senoidal: modelos lineares
  vão bem nela **por construção**. Não é prova de que funcionariam em venda real.
- Com dados reais, o próximo passo é incluir preço, promoção, feriado e
  regressores externos.
- Nenhum modelo aqui captura choque (pandemia, ruptura de estoque).

## Licença

MIT
