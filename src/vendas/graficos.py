"""Figuras do relatório (backend Agg, sem janela)."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

AZUL = "#1f4e79"
LARANJA = "#e4572e"
CINZA = "#4d4d4d"
FUNDO = "#fbfbfb"


def _estilo() -> None:
    plt.rcParams.update(
        {
            "figure.facecolor": FUNDO,
            "axes.facecolor": FUNDO,
            "axes.edgecolor": "#cccccc",
            "axes.labelcolor": CINZA,
            "axes.titlesize": 13,
            "axes.titleweight": "bold",
            "xtick.color": CINZA,
            "ytick.color": CINZA,
            "text.color": CINZA,
            "grid.color": "#e6e6e6",
            "font.family": "DejaVu Sans",
            "figure.autolayout": True,
        }
    )


def _salvar(fig: plt.Figure, destino: Path) -> Path:
    destino.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(destino, dpi=150)
    plt.close(fig)
    return destino


def serie_do_desafio(
    base: pd.DataFrame,
    indice_treino: int,
    previsao_dezembro: float,
    destino: Path,
) -> Path:
    _estilo()
    fig, eixo = plt.subplots(figsize=(9, 5))
    treino = base.iloc[:indice_treino]
    teste = base.iloc[indice_treino:]

    eixo.plot(treino["mes_numero"], treino["vendas"], "o-", color=AZUL, label="Treino (jan–nov)")
    eixo.plot(
        teste["mes_numero"], teste["vendas"], "o", color=CINZA, markersize=9, label="Dezembro real"
    )
    eixo.plot(
        [12],
        [previsao_dezembro],
        "X",
        color=LARANJA,
        markersize=13,
        label=f"Previsão: {previsao_dezembro:,.0f}".replace(",", "."),
    )
    eixo.set_xticks(range(1, 13))
    eixo.set_xticklabels(
        ["jan", "fev", "mar", "abr", "mai", "jun", "jul", "ago", "set", "out", "nov", "dez"]
    )
    eixo.set_title("Desafio: treinar até novembro e prever dezembro")
    eixo.set_ylabel("Vendas (R$)")
    eixo.grid(axis="y", linestyle=":", alpha=0.6)
    eixo.set_axisbelow(True)
    eixo.legend(frameon=False)
    return _salvar(fig, destino)


def serie_sintetica(base: pd.DataFrame, destino: Path) -> Path:
    _estilo()
    fig, eixo = plt.subplots(figsize=(10, 4.5))
    eixo.plot(base["data"], base["vendas"], color=AZUL, linewidth=1.6)
    eixo.set_title("Série sintética: 48 meses com tendência, sazonalidade e ruído")
    eixo.set_ylabel("Vendas (R$)")
    eixo.grid(linestyle=":", alpha=0.6)
    return _salvar(fig, destino)


def distribuicao_vendas(base: pd.DataFrame, destino: Path) -> Path:
    _estilo()
    fig, eixo = plt.subplots(figsize=(9, 4.5))
    eixo.hist(base["vendas"], bins=6, color=AZUL, edgecolor="white")
    eixo.axvline(
        float(base["vendas"].mean()),
        color=LARANJA,
        linestyle="--",
        label=f"média: {base['vendas'].mean():,.0f}".replace(",", "."),
    )
    eixo.set_title("Distribuição das vendas mensais (12 meses do desafio)")
    eixo.set_xlabel("Vendas (R$)")
    eixo.set_ylabel("Meses")
    eixo.grid(axis="y", linestyle=":", alpha=0.6)
    eixo.legend(frameon=False)
    return _salvar(fig, destino)


def comparacao_modelos(tabela: pd.DataFrame, destino: Path) -> Path:
    _estilo()
    ordenado = tabela.sort_values("mae", ascending=True)
    cores = [LARANJA if "Baseline" in nome or "(" in nome else AZUL for nome in ordenado["modelo"]]

    fig, eixo = plt.subplots(figsize=(9, 4.8))
    barras = eixo.barh(ordenado["modelo"], ordenado["mae"], color=cores)
    eixo.bar_label(barras, fmt="%.0f", padding=4, fontsize=9)
    eixo.set_title("Erro absoluto médio por modelo (menor é melhor)")
    eixo.set_xlabel("MAE (R$)")
    eixo.invert_yaxis()
    eixo.grid(axis="x", linestyle=":", alpha=0.6)
    eixo.set_axisbelow(True)
    return _salvar(fig, destino)


def previsao_futura(
    historico: pd.DataFrame,
    datas_futuras: pd.DatetimeIndex,
    previsoes: np.ndarray,
    destino: Path,
) -> Path:
    _estilo()
    fig, eixo = plt.subplots(figsize=(10, 4.8))
    eixo.plot(historico["data"], historico["vendas"], color=AZUL, label="Histórico")
    eixo.plot(datas_futuras, previsoes, "o--", color=LARANJA, label="Previsão (6 meses)")
    eixo.axvline(historico["data"].max(), color=CINZA, linestyle=":", linewidth=1)
    eixo.set_title("Projeção dos próximos 6 meses")
    eixo.set_ylabel("Vendas (R$)")
    eixo.grid(linestyle=":", alpha=0.6)
    eixo.legend(frameon=False)
    return _salvar(fig, destino)


def residuos(real: np.ndarray, previsto: np.ndarray, destino: Path) -> Path:
    _estilo()
    erros = np.asarray(real, dtype=float) - np.asarray(previsto, dtype=float)
    fig, eixo = plt.subplots(figsize=(9, 4.5))
    eixo.axhline(0, color=CINZA, linewidth=1)
    eixo.plot(range(1, len(erros) + 1), erros, "o-", color=AZUL)
    eixo.set_title("Resíduos do melhor modelo (real − previsto)")
    eixo.set_xlabel("Observação no conjunto de teste")
    eixo.set_ylabel("Erro (R$)")
    eixo.grid(linestyle=":", alpha=0.6)
    return _salvar(fig, destino)


def gerar_figuras(
    base_desafio: pd.DataFrame,
    indice_treino: int,
    previsao_dezembro: float,
    serie: pd.DataFrame,
    tabela: pd.DataFrame,
    datas_futuras: pd.DatetimeIndex,
    previsoes: np.ndarray,
    real: np.ndarray,
    previsto: np.ndarray,
    pasta: Path,
) -> dict[str, Path]:
    pasta = Path(pasta)
    return {
        "desafio": serie_do_desafio(
            base_desafio, indice_treino, previsao_dezembro, pasta / "desafio.png"
        ),
        "distribuicao": distribuicao_vendas(base_desafio, pasta / "distribuicao_vendas.png"),
        "serie": serie_sintetica(serie, pasta / "serie_sintetica.png"),
        "modelos": comparacao_modelos(tabela, pasta / "comparacao_modelos.png"),
        "futuro": previsao_futura(serie, datas_futuras, previsoes, pasta / "previsao_futura.png"),
        "residuos": residuos(real, previsto, pasta / "residuos.png"),
    }
