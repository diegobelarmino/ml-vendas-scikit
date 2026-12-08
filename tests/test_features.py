import pandas as pd
import pytest

from vendas.dados import dados_do_desafio, gerar_serie
from vendas.features import adicionar_lags, adicionar_tempo, montar_matriz, proximos_meses


class TestAdicionarTempo:
    def test_tendencia_e_sequencial(self):
        base = adicionar_tempo(dados_do_desafio())

        assert base["tendencia"].tolist() == list(range(12))

    def test_ciclo_do_mes(self):
        base = adicionar_tempo(dados_do_desafio())

        # Janeiro é o ângulo zero: seno 0 e cosseno 1.
        assert base.loc[0, "seno"] == pytest.approx(0.0, abs=1e-12)
        assert base.loc[0, "cosseno"] == pytest.approx(1.0, abs=1e-12)

    def test_dezembro_fica_no_fim_do_ciclo(self):
        base = adicionar_tempo(dados_do_desafio())

        assert base.loc[11, "seno"] < 0
        assert base.loc[11, "cosseno"] > 0.8
        # Junho é o oposto de dezembro no círculo.
        assert base.loc[5, "cosseno"] == pytest.approx(-base.loc[11, "cosseno"], abs=0.01)

    def test_nao_altera_a_base_original(self):
        original = dados_do_desafio()
        adicionar_tempo(original)

        assert "tendencia" not in original.columns


class TestLags:
    def test_primeira_linha_fica_sem_lag(self):
        base = adicionar_lags(dados_do_desafio())

        assert pd.isna(base.loc[0, "lag_1"])
        assert pd.isna(base.loc[11, "lag_12"])

    def test_lag_um_repete_o_mes_anterior(self):
        base = adicionar_lags(dados_do_desafio())

        assert base.loc[1, "lag_1"] == base.loc[0, "vendas"]
        assert base.loc[11, "lag_1"] == base.loc[10, "vendas"]

    def test_lag_doze_repete_o_ano_anterior(self):
        base = adicionar_lags(gerar_serie(meses=24))

        assert base.loc[12, "lag_12"] == base.loc[0, "vendas"]


class TestMontarMatriz:
    def test_remove_linhas_sem_lag(self):
        X, y = montar_matriz(gerar_serie(), ["tendencia", "seno", "cosseno", "lag_12"])

        assert len(X) == len(y) == 36

    def test_sem_lag_usa_todas_as_linhas(self):
        X, y = montar_matriz(gerar_serie(), ["tendencia", "seno", "cosseno"])

        assert len(X) == len(y) == 48
        assert list(X.columns) == ["tendencia", "seno", "cosseno"]

    def test_sem_valores_nulos(self):
        X, y = montar_matriz(gerar_serie(), ["tendencia", "lag_1"])

        assert not X.isna().any().any()
        assert not y.isna().any()


class TestProximosMeses:
    def test_gera_datas_futuras_na_sequencia(self):
        serie = gerar_serie(meses=24)
        futuro = proximos_meses(serie, 6)

        assert len(futuro) == 6
        assert futuro["data"].min() > serie["data"].max()
        assert futuro["vendas"].isna().all()

    def test_meses_do_calendario(self):
        futuro = proximos_meses(gerar_serie(meses=24, inicio="2021-01-01"), 3)

        assert futuro["mes_numero"].tolist() == [1, 2, 3]

    def test_quantidade_invalida(self):
        with pytest.raises(ValueError):
            proximos_meses(gerar_serie(meses=24), 0)
