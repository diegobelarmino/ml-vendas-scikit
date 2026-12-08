"""Modelos e baselines.

Baseline existe para dar régua: se o modelo de machine learning não vence
"repetir o último valor" ou "repetir o mesmo mês do ano passado", ele não
resolve o problema — só parece sofisticado.
"""

from __future__ import annotations

import numpy as np
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import LinearRegression


def criar_modelos(semente: int = 42) -> dict[str, object]:
    """Modelos candidatos. Todos recebem X numérico e devolvem y numérico."""
    return {
        "Regressão linear": LinearRegression(),
        "Random forest": RandomForestRegressor(
            n_estimators=300,
            min_samples_leaf=2,
            random_state=semente,
            n_jobs=-1,
        ),
        "Gradient boosting": HistGradientBoostingRegressor(
            max_iter=300,
            learning_rate=0.05,
            random_state=semente,
        ),
    }


def baseline_ingenuo(treino: np.ndarray, passos: int) -> np.ndarray:
    """Repete o último valor observado."""
    if len(treino) == 0:
        raise ValueError("Série de treino vazia.")
    return np.repeat(float(treino[-1]), passos)


def baseline_sazonal(treino: np.ndarray, passos: int, periodo: int = 12) -> np.ndarray:
    """Repete o padrão do último ciclo (mesmo mês do ano anterior)."""
    if len(treino) < periodo:
        raise ValueError(f"Série de treino precisa de pelo menos {periodo} pontos.")
    ciclo = np.asarray(treino[-periodo:], dtype=float)
    return np.resize(ciclo, periodo + passos)[-passos:]


def baseline_media(treino: np.ndarray, passos: int) -> np.ndarray:
    """Repete a média histórica — o modelo mais burro possível."""
    if len(treino) == 0:
        raise ValueError("Série de treino vazia.")
    return np.repeat(float(np.mean(treino)), passos)


BASELINES = {
    "Ingênuo (último valor)": baseline_ingenuo,
    "Sazonal (ano anterior)": baseline_sazonal,
    "Média histórica": baseline_media,
}
