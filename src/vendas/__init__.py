"""Previsão de vendas com Scikit-Learn."""

from .avaliacao import (
    dividir_aleatorio,
    dividir_cronologico,
    metricas,
    validar_temporal,
)
from .dados import carregar, dados_do_desafio, gerar_serie, salvar
from .features import adicionar_lags, adicionar_tempo, montar_matriz, proximos_meses
from .modelos import BASELINES, criar_modelos
from .relatorio import gerar_relatorio

__version__ = "0.1.0"

__all__ = [
    "BASELINES",
    "adicionar_lags",
    "adicionar_tempo",
    "carregar",
    "criar_modelos",
    "dados_do_desafio",
    "dividir_aleatorio",
    "dividir_cronologico",
    "gerar_relatorio",
    "gerar_serie",
    "metricas",
    "montar_matriz",
    "proximos_meses",
    "salvar",
    "validar_temporal",
]
