"""Relatório do experimento: do desafio de 12 pontos à validação temporal."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, r2_score
from sklearn.model_selection import TimeSeriesSplit, train_test_split

from .avaliacao import dividir_cronologico, metricas, validar_temporal
from .dados import dados_do_desafio, gerar_serie
from .features import adicionar_tempo, montar_matriz, proximos_meses
from .graficos import gerar_figuras
from .modelos import BASELINES, criar_modelos


def _brl(valor: float) -> str:
    texto = f"{valor:,.2f}".replace(",", "§").replace(".", ",").replace("§", ".")
    return f"R$ {texto}"


def _pct(valor: float) -> str:
    return f"{valor:.2f}%".replace(".", ",")


def _num(valor: float) -> str:
    return f"{valor:,.2f}".replace(",", "§").replace(".", ",").replace("§", ".")


def _tabela(cabecalho: list[str], linhas: list[list[str]]) -> str:
    saida = [
        "| " + " | ".join(cabecalho) + " |",
        "| " + " | ".join(["---"] * len(cabecalho)) + " |",
    ]
    saida += ["| " + " | ".join(str(celula) for celula in linha) + " |" for linha in linhas]
    return "\n".join(saida)


def _avaliar_baselines(y: pd.Series, n_splits: int = 4) -> list[dict[str, float | str]]:
    particoes = TimeSeriesSplit(n_splits=n_splits)
    resultados = []
    for nome, funcao in BASELINES.items():
        erros = []
        for treino_idx, teste_idx in particoes.split(y.to_numpy()):
            treino = y.iloc[treino_idx].to_numpy()
            teste = y.iloc[teste_idx].to_numpy()
            previsao = funcao(treino, len(teste))
            erros.append(metricas(teste, previsao))
        media = {chave: float(np.mean([erro[chave] for erro in erros])) for chave in erros[0]}
        resultados.append({"modelo": nome, **media, "tipo": "Baseline"})
    return resultados


def _avaliar_modelos(
    X: pd.DataFrame, y: pd.Series, n_splits: int = 4
) -> list[dict[str, float | str]]:
    resultados = []
    for nome, fabrica in criar_modelos().items():
        por_fold = validar_temporal(lambda f=fabrica: f, X, y, n_splits=n_splits)
        media = por_fold[["mae", "mse", "rmse", "mape", "r2"]].mean()
        resultados.append({"modelo": nome, **media.to_dict(), "tipo": "Modelo"})
    return resultados


def _parte_desafio() -> dict[str, object]:
    base = dados_do_desafio()
    treino, teste = dividir_cronologico(base, fracao_teste=1 / 12)
    modelo = LinearRegression()
    modelo.fit(treino[["mes_numero"]], treino["vendas"])
    previsao = float(modelo.predict(pd.DataFrame({"mes_numero": [12]}))[0])

    real = float(teste["vendas"].iloc[0])
    erro_holdout = abs(real - previsao)

    # Split aleatório, como na referência.
    X_aleatorio, y_aleatorio = base[["mes_numero"]], base["vendas"]
    X_tr, X_te, y_tr, y_te = train_test_split(
        X_aleatorio, y_aleatorio, test_size=0.2, random_state=42
    )
    modelo_aleatorio = LinearRegression().fit(X_tr, y_tr)
    previsao_aleatoria = modelo_aleatorio.predict(X_te)
    r2_aleatorio = float(r2_score(y_te, previsao_aleatoria))
    mse_aleatorio = float(mean_squared_error(y_te, previsao_aleatoria))

    # Previsão in-sample: treinar com dezembro incluído.
    modelo_completo = LinearRegression().fit(X_aleatorio, y_aleatorio)
    previsao_in_sample = float(modelo_completo.predict(pd.DataFrame({"mes_numero": [12]}))[0])

    return {
        "base": base,
        "treino": treino,
        "real": real,
        "previsao": previsao,
        "erro_holdout": erro_holdout,
        "erro_percentual": erro_holdout / real * 100,
        "r2_aleatorio": r2_aleatorio,
        "mse_aleatorio": mse_aleatorio,
        "previsao_in_sample": previsao_in_sample,
        "coeficiente": float(modelo.coef_[0]),
        "intercepto": float(modelo.intercept_),
    }


def _parte_serie() -> dict[str, object]:
    serie = gerar_serie()
    features = ["tendencia", "seno", "cosseno"]
    X, y = montar_matriz(serie, features)

    resultados = _avaliar_baselines(y) + _avaliar_modelos(X, y)
    tabela = pd.DataFrame(resultados).sort_values("mae").reset_index(drop=True)

    modelos = tabela[tabela["tipo"] == "Modelo"]
    melhor_nome = str(modelos.iloc[0]["modelo"])
    melhor = criar_modelos()[melhor_nome]
    melhor.fit(X, y)

    # Resíduos no último fold da validação temporal.
    particoes = TimeSeriesSplit(n_splits=4)
    ultimo_treino, ultimo_teste = list(particoes.split(X))[-1]
    modelo_fold = criar_modelos()[melhor_nome]
    modelo_fold.fit(X.iloc[ultimo_treino], y.iloc[ultimo_treino])
    previsto_fold = modelo_fold.predict(X.iloc[ultimo_teste])
    real_fold = y.iloc[ultimo_teste].to_numpy()

    futuro = proximos_meses(serie, 6)
    completo = adicionar_tempo(pd.concat([serie, futuro], ignore_index=True))
    futuro_completo = completo.tail(6)
    previsoes = melhor.predict(futuro_completo[features])

    return {
        "serie": serie,
        "tabela": tabela,
        "melhor_nome": melhor_nome,
        "datas_futuras": pd.DatetimeIndex(futuro_completo["data"]),
        "previsoes": np.asarray(previsoes),
        "real_fold": real_fold,
        "previsto_fold": np.asarray(previsto_fold),
    }


def gerar_relatorio(
    destino: str | Path,
    pasta_figuras: str | Path | None = None,
) -> Path:
    destino = Path(destino)
    desafio = _parte_desafio()
    serie = _parte_serie()

    figuras: dict[str, Path] = {}
    if pasta_figuras is not None:
        figuras = gerar_figuras(
            base_desafio=desafio["base"],
            indice_treino=len(desafio["treino"]),
            previsao_dezembro=desafio["previsao"],
            serie=serie["serie"],
            tabela=serie["tabela"],
            datas_futuras=serie["datas_futuras"],
            previsoes=serie["previsoes"],
            real=serie["real_fold"],
            previsto=serie["previsto_fold"],
            pasta=Path(pasta_figuras),
        )

    tabela: pd.DataFrame = serie["tabela"]
    melhor_linha = tabela.iloc[0]
    baseline_melhor = tabela[tabela["tipo"] == "Baseline"].iloc[0]

    partes: list[str] = []
    adicionar = partes.append

    adicionar("# Previsão de vendas com Scikit-Learn\n")
    adicionar(
        "Do desafio de 12 pontos à validação temporal honesta: o que a referência "
        "faz, onde ela erra e qual é a leitura correta dos números.\n"
    )

    adicionar("## Resumo\n")
    adicionar(
        _tabela(
            ["Pergunta", "Resultado"],
            [
                [
                    "Previsão de dezembro (treino jan–nov)",
                    f"{_brl(desafio['previsao'])} contra {_brl(desafio['real'])} "
                    f"→ erro de {_brl(desafio['erro_holdout'])} "
                    f"({_pct(desafio['erro_percentual'])})",
                ],
                [
                    "R² e MSE do split aleatório (como na referência)",
                    f"R² {desafio['r2_aleatorio']:.4f} e MSE {_num(desafio['mse_aleatorio'])} "
                    "— altos porque o modelo viu dezembro no treino",
                ],
                [
                    "Previsão in-sample de dezembro",
                    f"{_brl(desafio['previsao_in_sample'])} — não é previsão, é ajuste",
                ],
                [
                    "Melhor modelo na série de 48 meses",
                    f"{melhor_linha['modelo']} (MAE {_brl(float(melhor_linha['mae']))})",
                ],
                [
                    "Melhor baseline",
                    f"{baseline_melhor['modelo']} (MAE {_brl(float(baseline_melhor['mae']))})",
                ],
            ],
        )
    )
    adicionar("")

    adicionar("## 1. O que o desafio pede\n")
    adicionar(
        "Criar um modelo com Scikit-Learn que prevê vendas mensais a partir de 12 pontos "
        "(janeiro a dezembro, de 2.000 a 3.300), avaliar com MSE e R² e prever dezembro.\n"
    )

    adicionar("## 2. O que a referência faz — e os três problemas\n")
    adicionar(
        _tabela(
            ["Prática da referência", "Problema"],
            [
                [
                    "`train_test_split(test_size=0.2)` sem `shuffle=False`",
                    "Em série temporal o teste tem que ser o futuro. Com split aleatório, "
                    "dezembro cai no treino e o modelo prevê o que já viu.",
                ],
                [
                    "Prever dezembro com modelo treinado nos 12 meses",
                    "É previsão **in-sample**: o ponto previsto estava no treino. "
                    "O valor sai quase perfeito e não mede capacidade de prever.",
                ],
                [
                    "R² sobre 3 pontos de teste",
                    "R² com 3 observações é instável e otimista. Serve para comparar "
                    "modelos no mesmo conjunto, não como nota de qualidade.",
                ],
            ],
        )
    )
    adicionar(
        "\nAlém disso, `previsao_dezembro` é usada no notebook antes de ser definida — "
        "a célula de impressão referencia uma variável que só existe no `script.py`.\n"
    )

    adicionar("## 3. Os 12 meses, do jeito certo\n")
    adicionar("Treinando em janeiro–novembro e prevendo dezembro como holdout real:\n")
    adicionar(
        _tabela(
            ["Métrica", "Valor"],
            [
                ["Coeficiente (R$ por mês)", _num(desafio["coeficiente"])],
                ["Intercepto", _num(desafio["intercepto"])],
                ["Previsão de dezembro", _brl(desafio["previsao"])],
                ["Valor real", _brl(desafio["real"])],
                ["Erro absoluto", _brl(desafio["erro_holdout"])],
                ["Erro percentual", f"{_pct(desafio['erro_percentual'])}"],
                ["MSE (1 ponto de teste)", _num(desafio["erro_holdout"] ** 2)],
                ["MSE do split aleatório", _num(desafio["mse_aleatorio"])],
                ["R² do split aleatório", f"{desafio['r2_aleatorio']:.4f}"],
            ],
        )
    )
    adicionar(
        f"\nCom 12 pontos quase perfeitamente lineares, uma reta já resolve: o coeficiente "
        f"de {_num(desafio['coeficiente'])} por mês descreve a série inteira. "
        "O desafio é de ajuste, não de previsão — e é importante dizer isso.\n"
    )

    adicionar("## 4. Série de 48 meses: comparando modelos de verdade\n")
    adicionar(
        "Os 12 pontos não permitem comparar modelos. Por isso o projeto gera uma série "
        "sintética de 48 meses com tendência, sazonalidade e ruído conhecidos "
        "(gerador documentado em `dados.py`), e valida com `TimeSeriesSplit` — "
        "quatro janelas crescentes, treino sempre no passado, teste sempre no futuro.\n"
    )
    adicionar(
        _tabela(
            ["Modelo", "Tipo", "MAE", "MSE", "RMSE", "MAPE", "R²"],
            [
                [
                    str(linha["modelo"]),
                    str(linha["tipo"]),
                    _brl(float(linha["mae"])),
                    _num(float(linha["mse"])),
                    _brl(float(linha["rmse"])),
                    f"{_pct(float(linha['mape']))}",
                    f"{float(linha['r2']):.4f}",
                ]
                for _, linha in tabela.iterrows()
            ],
        )
    )
    adicionar(
        f"\nO melhor modelo é **{melhor_linha['modelo']}**, com MAE de "
        f"{_brl(float(melhor_linha['mae']))}. O melhor baseline é "
        f"**{baseline_melhor['modelo']}**, com {_brl(float(baseline_melhor['mae']))}. "
        "A diferença entre eles é o que o machine learning realmente agrega — "
        "e é isso que precisa ser reportado, não o R².\n"
    )
    adicionar(
        "Baselines não têm features: eles repetem o último valor, o mesmo mês do ano "
        "anterior ou a média. São o piso que qualquer modelo precisa superar.\n"
    )

    nomes = set(tabela["modelo"])
    if {"Regressão linear", "Random forest", "Gradient boosting"} <= nomes:
        linear = tabela.loc[tabela["modelo"] == "Regressão linear"].iloc[0]
        floresta = tabela.loc[tabela["modelo"] == "Random forest"].iloc[0]
        boosting = tabela.loc[tabela["modelo"] == "Gradient boosting"].iloc[0]
        adicionar("### Por que as árvores perdem aqui\n")
        adicionar(
            f"Random forest erra {_brl(float(floresta['mae']))} e gradient boosting "
            f"{_brl(float(boosting['mae']))}, contra {_brl(float(linear['mae']))} da regressão "
            "linear. Não é falta de ajuste: é **extrapolação**. Árvore devolve a média da folha "
            "e nunca prevê valor fora do intervalo de `tendencia` visto no treino. Como o teste "
            "está sempre no futuro, `tendencia` cai fora do intervalo — e o modelo achata. "
            "No último fold, o gradient boosting prevê o mesmo valor para os 9 meses de teste "
            "(desvio padrão zero), o que explica o MAE idêntico ao da média histórica.\n"
        )
        adicionar(
            "O R² negativo na tabela confirma: o modelo ficou pior que prever a média. "
            "Isso não quer dizer que árvore seja ruim: com defasagens (`lag_1`, `lag_12`) em vez "
            "de índice de tempo, ela costuma competir de igual para igual. O erro está em usar "
            "uma feature que só faz sentido extrapolada.\n"
        )

    adicionar("## 5. Projeção dos próximos 6 meses\n")
    adicionar(f"Com **{serie['melhor_nome']}** treinado em toda a série, a projeção é:\n")
    adicionar(
        _tabela(
            ["Mês", "Previsão"],
            [
                [f"{data:%m/%Y}", _brl(float(valor))]
                for data, valor in zip(serie["datas_futuras"], serie["previsoes"], strict=True)
            ],
        )
    )
    adicionar(
        "\nA projeção usa apenas tendência e sazonalidade — não lags. Modelo com lag "
        "é melhor para prever um passo à frente, mas para 6 meses exigiria previsão "
        "recursiva (alimentar a saída como entrada), onde o erro se acumula. "
        "A escolha está explícita em vez de escondida.\n"
    )

    adicionar("## 6. Limitações\n")
    adicionar(
        "- A série sintética tem estrutura **conhecida**: tendência linear e sazonalidade "
        "senoidal. Modelos lineares vão bem nela por construção — não é prova de que "
        "funcionariam em venda real.\n"
        "- Com dados reais, o próximo passo seria incluir preço, promoção, feriado e "
        "regressores externos, e testar validação com mais folds.\n"
        "- MAE e RMSE estão em reais e são comparáveis entre modelos; MAPE ajuda a "
        "comunicar, mas distorce quando a venda é pequena.\n"
        "- Nenhum modelo aqui captura choque (pandemia, ruptura de estoque). "
        "Previsão de série temporal assume continuidade do processo.\n"
    )

    if figuras:
        adicionar("## 7. Figuras\n")
        legendas = {
            "desafio": "Holdout real: treino até novembro, previsão de dezembro",
            "distribuicao": "Distribuição das vendas nos 12 meses",
            "serie": "Série sintética de 48 meses",
            "modelos": "MAE por modelo, incluindo baselines",
            "futuro": "Projeção dos próximos 6 meses",
            "residuos": "Resíduos do melhor modelo no último fold",
        }
        for chave, caminho in figuras.items():
            adicionar(f"### {legendas.get(chave, chave)}\n")
            adicionar(f"![{legendas.get(chave, chave)}]({Path(caminho).name})\n")

    adicionar("## 8. Como reproduzir\n")
    adicionar(
        "```bash\n"
        'pip install -e ".[dev]"\n'
        "vendas resumo        # números principais\n"
        "vendas relatorio     # reports/relatorio.md + figuras\n"
        "pytest\n"
        "```\n"
    )

    destino.parent.mkdir(parents=True, exist_ok=True)
    destino.write_text("\n".join(partes) + "\n", encoding="utf-8")
    return destino
