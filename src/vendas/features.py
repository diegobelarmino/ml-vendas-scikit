"""Engenharia de atributos para séries mensais."""

from __future__ import annotations

import numpy as np
import pandas as pd

FEATURES_TENDENCIA = ["tendencia", "seno", "cosseno"]
FEATURES_COM_LAG = ["tendencia", "seno", "cosseno", "lag_1", "lag_12"]


def adicionar_tempo(base: pd.DataFrame) -> pd.DataFrame:
    """Acrescenta índice de tendência e codificação cíclica do mês.

    `mes_numero` como número puro é enganoso: dezembro (12) fica longe de
    janeiro (1), embora sejam vizinhos no calendário. Seno e cosseno colocam o
    mês num círculo e preservam essa vizinhança.
    """
    saida = base.copy().sort_values("data").reset_index(drop=True)
    saida["tendencia"] = np.arange(len(saida))
    angulo = 2 * np.pi * (saida["mes_numero"] - 1) / 12
    saida["seno"] = np.sin(angulo)
    saida["cosseno"] = np.cos(angulo)
    return saida


def adicionar_lags(base: pd.DataFrame, coluna: str = "vendas") -> pd.DataFrame:
    """Cria `lag_1` (mês anterior) e `lag_12` (mesmo mês do ano anterior)."""
    saida = base.copy()
    saida["lag_1"] = saida[coluna].shift(1)
    saida["lag_12"] = saida[coluna].shift(12)
    return saida


def montar_matriz(
    base: pd.DataFrame,
    features: list[str],
    alvo: str = "vendas",
) -> tuple[pd.DataFrame, pd.Series]:
    """Devolve X e y sem as linhas em que faltam lag (início da série)."""
    completo = adicionar_lags(adicionar_tempo(base))
    recorte = completo.dropna(subset=[*features, alvo])
    return recorte[features], recorte[alvo]


def proximos_meses(base: pd.DataFrame, quantidade: int) -> pd.DataFrame:
    """Gera as linhas futuras (sem vendas) para alimentar o modelo."""
    if quantidade < 1:
        raise ValueError("A quantidade de meses futuros precisa ser pelo menos 1.")
    ultima = base["data"].max()
    datas = pd.date_range(ultima + pd.offsets.MonthBegin(1), periods=quantidade, freq="MS")
    return pd.DataFrame(
        {
            "data": datas,
            "mes_numero": datas.month,
            "vendas": np.nan,
        }
    )
