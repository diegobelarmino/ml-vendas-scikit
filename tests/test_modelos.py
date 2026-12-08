import numpy as np
import pytest

from vendas.modelos import (
    BASELINES,
    baseline_ingenuo,
    baseline_media,
    baseline_sazonal,
    criar_modelos,
)


class TestBaselines:
    def test_ingenuo_repete_o_ultimo(self):
        assert list(baseline_ingenuo(np.array([1.0, 2.0, 3.0]), 3)) == [3.0, 3.0, 3.0]

    def test_ingenuo_com_treino_vazio(self):
        with pytest.raises(ValueError):
            baseline_ingenuo(np.array([]), 1)

    def test_sazonal_repete_o_ciclo(self):
        treino = np.arange(1, 13, dtype=float)  # 1..12
        previsao = baseline_sazonal(treino, 12)

        assert list(previsao) == list(treino)

    def test_sazonal_com_menos_de_um_ano(self):
        with pytest.raises(ValueError, match="12 pontos"):
            baseline_sazonal(np.arange(5, dtype=float), 2)

    def test_media_repite_a_media(self):
        assert list(baseline_media(np.array([10.0, 20.0, 30.0]), 2)) == [20.0, 20.0]

    def test_todos_os_baselines_estao_no_registro(self):
        assert set(BASELINES) == {
            "Ingênuo (último valor)",
            "Sazonal (ano anterior)",
            "Média histórica",
        }


class TestModelos:
    def test_cria_tres_modelos(self):
        assert len(criar_modelos()) == 3

    def test_modelos_aprendem_e_prevêm(self):
        X = np.arange(20).reshape(-1, 1)
        y = 2 * X.ravel() + 1

        for modelo in criar_modelos().values():
            modelo.fit(X, y)
            previsao = modelo.predict(np.array([[20], [21]]))
            assert len(previsao) == 2
