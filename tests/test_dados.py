import pandas as pd
import pytest

from vendas.dados import (
    MESES,
    VENDAS_DESAFIO,
    carregar,
    dados_do_desafio,
    gerar_serie,
    salvar,
)


class TestDadosDoDesafio:
    def test_tem_doze_meses(self):
        base = dados_do_desafio()

        assert len(base) == 12
        assert list(base["mes"]) == MESES
        assert list(base["vendas"]) == VENDAS_DESAFIO

    def test_mes_numero_vai_de_um_a_doze(self):
        assert list(dados_do_desafio()["mes_numero"]) == list(range(1, 13))

    def test_datas_mensais(self):
        base = dados_do_desafio()

        assert base["data"].dt.day.nunique() == 1
        assert base["data"].dt.month.tolist() == list(range(1, 13))


class TestSerieSintetica:
    def test_tamanho_padrao(self):
        assert len(gerar_serie()) == 48

    def test_reprodutivel_com_a_mesma_semente(self):
        a = gerar_serie(semente=7)
        b = gerar_serie(semente=7)

        pd.testing.assert_frame_equal(a, b)

    def test_sementes_diferentes_geram_ruidos_diferentes(self):
        a = gerar_serie(semente=1)
        b = gerar_serie(semente=2)

        assert not a["vendas"].equals(b["vendas"])

    def test_serie_curta_e_rejeitada(self):
        with pytest.raises(ValueError, match="pelo menos 24"):
            gerar_serie(meses=12)

    def test_tendencia_de_crescimento(self):
        base = gerar_serie()

        assert base["vendas"].iloc[-1] > base["vendas"].iloc[0]

    def test_datas_terminam_no_ultimo_dia_do_mes(self):
        base = gerar_serie()

        assert (base["data"].dt.is_month_start).all()


class TestPersistencia:
    def test_salvar_e_carregar_mantem_os_dados(self, tmp_path):
        base = gerar_serie(meses=24)
        caminho = salvar(base, tmp_path / "serie.csv")
        recarregada = carregar(caminho)

        assert len(recarregada) == len(base)
        assert recarregada["vendas"].tolist() == base["vendas"].tolist()

    def test_arquivo_inexistente(self, tmp_path):
        with pytest.raises(FileNotFoundError):
            carregar(tmp_path / "nada.csv")

    def test_csv_sem_colunas_obrigatorias(self, tmp_path):
        caminho = tmp_path / "invalido.csv"
        pd.DataFrame({"data": ["2024-01-01"], "vendas": [1]}).to_csv(caminho, index=False)

        with pytest.raises(ValueError, match="mes_numero"):
            carregar(caminho)
