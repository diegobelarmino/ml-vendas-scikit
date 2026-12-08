# Changelog

Todas as mudanças relevantes deste projeto são registradas aqui.
O formato segue [Keep a Changelog](https://keepachangelog.com/pt-BR/1.1.0/) e o
projeto adere ao [Versionamento Semântico](https://semver.org/lang/pt-BR/).

## [Não lançado]

## [0.1.0] - 2026-12-08

### Adicionado

- Dados do desafio (12 meses) e gerador sintético de 48 meses com tendência,
  sazonalidade e ruído documentados.
- Engenharia de atributos: índice de tendência, seno/cosseno do mês e defasagens.
- Baselines obrigatórios (ingênuo, sazonal e média) e três modelos
  (regressão linear, random forest e gradient boosting).
- Avaliação com MAE, MSE, RMSE, MAPE e R², com validação `TimeSeriesSplit`.
- Relatório em Markdown (`reports/relatorio.md`) e seis figuras geradas por código.
- CLI `vendas resumo` e `vendas relatorio`.
- Notebook executável (`notebooks/desafio.ipynb`), validado pela CI a cada push.
- 49 testes e CI em Python 3.10–3.13.

[Não lançado]: https://github.com/diegobelarmino/ml-vendas-scikit/compare/v0.1.0...HEAD
[0.1.0]: https://github.com/diegobelarmino/ml-vendas-scikit/releases/tag/v0.1.0
