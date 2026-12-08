"""Métricas e validação temporal.

A regra que muda tudo: em série temporal, o teste é sempre o **futuro**. Split
aleatório coloca dezembro no treino e novembro no teste, o modelo "aprende" o
pico que deveria prever e a métrica vira ficção.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence

import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import TimeSeriesSplit


def metricas(y_real: Sequence[float], y_previsto: Sequence[float]) -> dict[str, float]:
    """MAE, RMSE, MAPE e R².

    MAPE é calculado só sobre valores não nulos — com venda zero ele estoura.
    R² é incluído por familiaridade, mas em teste pequeno ele é instável: serve
    para comparar modelos no mesmo conjunto, não como nota absoluta.
    """
    real = np.asarray(y_real, dtype=float)
    previsto = np.asarray(y_previsto, dtype=float)
    if real.shape != previsto.shape:
        raise ValueError("y_real e y_previsto precisam ter o mesmo tamanho.")
    if real.size == 0:
        raise ValueError("Séries vazias.")

    com_valor = real != 0
    mape = (
        float(np.mean(np.abs((real[com_valor] - previsto[com_valor]) / real[com_valor])) * 100)
        if com_valor.any()
        else float("nan")
    )

    return {
        "mae": float(mean_absolute_error(real, previsto)),
        "mse": float(mean_squared_error(real, previsto)),
        "rmse": float(np.sqrt(mean_squared_error(real, previsto))),
        "mape": mape,
        "r2": float(r2_score(real, previsto)) if real.size > 1 else float("nan"),
    }


def dividir_cronologico(
    base: pd.DataFrame, fracao_teste: float = 0.25
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Treino no começo, teste no fim. Nunca mistura passado e futuro."""
    if not 0 < fracao_teste < 1:
        raise ValueError("A fração de teste precisa estar entre 0 e 1.")
    corte = int(round(len(base) * (1 - fracao_teste)))
    corte = max(1, min(corte, len(base) - 1))
    return base.iloc[:corte].copy(), base.iloc[corte:].copy()


def dividir_aleatorio(
    base: pd.DataFrame, fracao_teste: float = 0.2, semente: int = 42
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Split aleatório — existe **só** para reproduzir o erro da referência."""
    teste = base.sample(frac=fracao_teste, random_state=semente)
    treino = base.drop(teste.index)
    return treino.sort_values("data"), teste.sort_values("data")


def validar_temporal(
    modelo_fabrica: Callable[[], object],
    X: pd.DataFrame,
    y: pd.Series,
    n_splits: int = 4,
) -> pd.DataFrame:
    """Validação cruzada com janelas crescentes (TimeSeriesSplit).

    Cada fold treina no passado e testa no bloco seguinte, respeitando a ordem.
    """
    if len(X) < n_splits + 2:
        raise ValueError("Pontos insuficientes para a quantidade de folds.")

    particoes = TimeSeriesSplit(n_splits=n_splits)
    linhas = []
    for fold, (treino_idx, teste_idx) in enumerate(particoes.split(X), start=1):
        modelo = modelo_fabrica()
        modelo.fit(X.iloc[treino_idx], y.iloc[treino_idx])
        previsao = modelo.predict(X.iloc[teste_idx])
        resultado = metricas(y.iloc[teste_idx].to_numpy(), previsao)
        linhas.append({"fold": fold, **resultado})

    return pd.DataFrame(linhas)


def resumo_validacao(por_fold: pd.DataFrame) -> pd.Series:
    """Média das métricas entre folds — o número que vai para a tabela final."""
    return por_fold[["mae", "rmse", "mape", "r2"]].mean()
