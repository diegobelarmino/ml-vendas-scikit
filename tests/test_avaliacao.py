import numpy as np
import pandas as pd
import pytest
from sklearn.linear_model import LinearRegression

from vendas.avaliacao import (
    dividir_aleatorio,
    dividir_cronologico,
    metricas,
    validar_temporal,
)
from vendas.dados import gerar_serie


class TestMetricas:
    def test_previsao_perfeita(self):
        resultado = metricas([100, 200, 300], [100, 200, 300])

        assert resultado["mae"] == 0
        assert resultado["mse"] == 0
        assert resultado["rmse"] == 0
        assert resultado["mape"] == 0
        assert resultado["r2"] == 1

    def test_erro_conhecido(self):
        resultado = metricas([100, 200], [110, 190])

        assert resultado["mae"] == pytest.approx(10)
        assert resultado["mse"] == pytest.approx(100)
        assert resultado["rmse"] == pytest.approx(10)
        # MAPE é a média das razões: (10/100 + 10/200) / 2 = 7,5%
        assert resultado["mape"] == pytest.approx(7.5)

    def test_mape_ignora_venda_zero(self):
        resultado = metricas([0, 100], [0, 110])

        assert resultado["mape"] == pytest.approx(10)

    def test_tamanhos_diferentes_falham(self):
        with pytest.raises(ValueError, match="mesmo tamanho"):
            metricas([1, 2], [1])

    def test_serie_vazia_falha(self):
        with pytest.raises(ValueError, match="vazias"):
            metricas([], [])

    def test_r2_nao_explode_com_um_ponto(self):
        resultado = metricas([100], [90])

        assert np.isnan(resultado["r2"])


class TestDivisao:
    def test_cronologica_mantem_ordem(self):
        base = gerar_serie(meses=24)
        treino, teste = dividir_cronologico(base, fracao_teste=0.25)

        assert treino["data"].max() < teste["data"].min()
        assert len(treino) == 18
        assert len(teste) == 6

    def test_fracao_invalida(self):
        base = gerar_serie(meses=24)

        with pytest.raises(ValueError):
            dividir_cronologico(base, fracao_teste=1.5)

    def test_aleatoria_nao_repete_linhas(self):
        base = gerar_serie(meses=24)
        treino, teste = dividir_aleatorio(base, semente=42)

        assert len(treino) + len(teste) == 24
        assert set(treino.index).isdisjoint(set(teste.index))


class TestValidacaoTemporal:
    def test_devolve_uma_linha_por_fold(self):
        base = gerar_serie(meses=48)
        X = pd.DataFrame({"tendencia": np.arange(48)})
        y = base["vendas"]

        resultado = validar_temporal(LinearRegression, X, y, n_splits=4)

        assert len(resultado) == 4
        assert list(resultado.columns) == ["fold", "mae", "mse", "rmse", "mape", "r2"]

    def test_pontos_insuficientes_falham(self):
        X = pd.DataFrame({"tendencia": [0, 1, 2]})
        y = pd.Series([1.0, 2.0, 3.0])

        with pytest.raises(ValueError, match="insuficientes"):
            validar_temporal(LinearRegression, X, y, n_splits=4)
