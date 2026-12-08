"""Linha de comando do projeto de previsão de vendas."""

from __future__ import annotations

import argparse
import sys
from collections.abc import Sequence

from .relatorio import _parte_desafio, _parte_serie, gerar_relatorio


def _comando_resumo(args: argparse.Namespace) -> int:
    desafio = _parte_desafio()
    serie = _parte_serie()
    tabela = serie["tabela"]
    melhor = tabela.iloc[0]
    baseline = tabela[tabela["tipo"] == "Baseline"].iloc[0]

    print("== Desafio (12 meses) ==")
    print(f"previsão de dezembro: R$ {desafio['previsao']:,.2f}")
    print(f"valor real:           R$ {desafio['real']:,.2f}")
    print(f"erro absoluto:        R$ {desafio['erro_holdout']:,.2f}")
    print(f"erro percentual:      {desafio['erro_percentual']:.2f}%")
    print(f"R² do split aleatório: {desafio['r2_aleatorio']:.4f} (inflado)")
    print()
    print("== Série sintética (48 meses) ==")
    for _, linha in tabela.iterrows():
        print(
            f"{linha['modelo']:<28} MAE R$ {float(linha['mae']):>10,.2f}  "
            f"MAPE {float(linha['mape']):>6.2f}%"
        )
    print()
    print(f"melhor modelo:  {melhor['modelo']}")
    print(f"melhor baseline: {baseline['modelo']}")
    return 0


def _comando_relatorio(args: argparse.Namespace) -> int:
    destino = gerar_relatorio(args.saida, None if args.sem_figuras else args.figuras)
    print(f"relatório: {destino}")
    if not args.sem_figuras:
        print(f"figuras:   {args.figuras}")
    return 0


def _construir_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="vendas",
        description="Previsão de vendas mensais com Scikit-Learn.",
    )
    sub = parser.add_subparsers(dest="comando", required=True)

    resumo = sub.add_parser("resumo", help="Imprime os números principais no terminal.")
    resumo.set_defaults(func=_comando_resumo)

    relatorio = sub.add_parser("relatorio", help="Gera reports/relatorio.md e as figuras.")
    relatorio.add_argument("--saida", default="reports/relatorio.md")
    relatorio.add_argument("--figuras", default="reports/figuras")
    relatorio.add_argument("--sem-figuras", action="store_true")
    relatorio.set_defaults(func=_comando_relatorio)

    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = _construir_parser()
    try:
        args = parser.parse_args(argv)
    except SystemExit as saida:
        return int(saida.code or 0)

    try:
        return int(args.func(args))
    except (ValueError, OSError) as erro:
        print(f"erro: {erro}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
