# AGENTS.md

Instruções para agentes que trabalharem neste repositório.

## Comandos

```bash
pip install -e ".[dev]"
vendas resumo        # números principais
vendas relatorio     # reports/relatorio.md + figuras
pytest
ruff check .
ruff format .
```

## Regras

- **Split temporal sempre cronológico.** Nunca `train_test_split` com shuffle em série.
- **Todo modelo entra com baseline ao lado.** MAE sem régua não diz nada.
- **Nenhum número à mão** no relatório: tudo vem de `src/vendas/`.
- Métricas em reais (MAE/RMSE) e percentual (MAPE); R² só para comparação interna.
- A série sintética é gerada, não versionada: a fonte é `gerar_serie()`.
- O notebook em `notebooks/` é executado pela CI; mantenha-o executável e com as
  saídas atualizadas (`jupyter nbconvert --execute --inplace`).
- Mudança de comportamento exige teste.

## Estrutura

```text
src/vendas/dados.py      dados do desafio + DGP sintético
src/vendas/features.py   tendência, ciclo do mês, lags
src/vendas/modelos.py    baselines + 3 modelos
src/vendas/avaliacao.py  métricas + TimeSeriesSplit
src/vendas/graficos.py   figuras (Agg)
src/vendas/relatorio.py  Markdown
src/vendas/cli.py        argparse
```

## Armadilhas conhecidas- Árvore não extrapola `tendencia`: no teste futuro ela achata. Use lags ou modelo linear.
- MAPE estoura com venda zero; o código ignora esses pontos.
- `r2_score` com um ponto de teste retorna NaN (tratado).
- `TimeSeriesSplit` não embaralha — é o ponto, não um bug.
