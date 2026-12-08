"""Dados do desafio e uma série sintética maior.

O desafio original traz 12 pontos (um por mês). Isso é suficiente para uma reta,
mas não para avaliar modelo: qualquer divisão treino/teste em 12 pontos deixa
3 observações no teste, e R² sobre 3 pontos não significa nada.

Por isso o projeto usa duas bases:

1. `dados_do_desafio()` — exatamente os 12 meses do enunciado, para responder o
   que foi pedido e comparar com a referência.
2. `gerar_serie()` — 48 meses sintéticos com tendência, sazonalidade e ruído
   conhecidos, para comparar modelos de verdade com validação temporal.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

MESES = [
    "Janeiro",
    "Fevereiro",
    "Março",
    "Abril",
    "Maio",
    "Junho",
    "Julho",
    "Agosto",
    "Setembro",
    "Outubro",
    "Novembro",
    "Dezembro",
]

VENDAS_DESAFIO = [2000, 2200, 2300, 2500, 2600, 2700, 2800, 2900, 3000, 3100, 3200, 3300]

# Parâmetros do gerador sintético (documentados para dar para reproduzir).
TENDENCIA_MENSAL = 45.0
AMPLITUDE_SAZONAL = 300.0
DEFASAGEM_SAZONAL = np.pi / 6
RUIDO_PADRAO = 120.0
BASE = 2000.0


def dados_do_desafio() -> pd.DataFrame:
    """Os 12 meses do enunciado, com o índice numérico do mês."""
    base = pd.DataFrame(
        {
            "mes": MESES,
            "mes_numero": range(1, 13),
            "vendas": VENDAS_DESAFIO,
        }
    )
    base["data"] = pd.date_range("2024-01-01", periods=12, freq="MS")
    return base


def gerar_serie(meses: int = 48, semente: int = 42, inicio: str = "2021-01-01") -> pd.DataFrame:
    """Série mensal sintética com tendência linear, sazonalidade anual e ruído.

    Modelo gerador:

        vendas(t) = BASE + TENDENCIA_MENSAL * t
                    + AMPLITUDE_SAZONAL * sin(2π * (t mod 12) / 12 + DEFASAGEM)
                    + ruído ~ Normal(0, RUIDO_PADRAO)

    O ruído é o que impede um ajuste perfeito: sem ele, qualquer modelo linear
    acertaria e a comparação não diria nada.
    """
    if meses < 24:
        raise ValueError("São necessários pelo menos 24 meses para validar com sazonalidade.")

    gerador = np.random.default_rng(semente)
    indice = np.arange(meses)
    sazonalidade = AMPLITUDE_SAZONAL * np.sin(2 * np.pi * (indice % 12) / 12 + DEFASAGEM_SAZONAL)
    tendencia = BASE + TENDENCIA_MENSAL * indice
    ruido = gerador.normal(0, RUIDO_PADRAO, size=meses)

    return pd.DataFrame(
        {
            "data": pd.date_range(inicio, periods=meses, freq="MS"),
            "mes_numero": (indice % 12) + 1,
            "vendas": np.round(tendencia + sazonalidade + ruido, 2),
        }
    )


def salvar(base: pd.DataFrame, caminho: str | Path) -> Path:
    destino = Path(caminho)
    destino.parent.mkdir(parents=True, exist_ok=True)
    base.to_csv(destino, index=False)
    return destino


def carregar(caminho: str | Path) -> pd.DataFrame:
    origem = Path(caminho)
    if not origem.exists():
        raise FileNotFoundError(f"Arquivo não encontrado: {origem}")
    base = pd.read_csv(origem, parse_dates=["data"])
    faltando = {"data", "vendas", "mes_numero"} - set(base.columns)
    if faltando:
        raise ValueError(f"Colunas ausentes: {', '.join(sorted(faltando))}")
    return base.sort_values("data").reset_index(drop=True)
