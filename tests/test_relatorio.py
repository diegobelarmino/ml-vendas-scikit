from vendas.cli import main
from vendas.relatorio import gerar_relatorio


def test_relatorio_tem_as_secoes_principais(tmp_path):
    destino = gerar_relatorio(tmp_path / "relatorio.md")
    texto = destino.read_text(encoding="utf-8")

    for secao in (
        "Resumo",
        "O que o desafio pede",
        "os três problemas",
        "Os 12 meses, do jeito certo",
        "Série de 48 meses",
        "Projeção dos próximos 6 meses",
        "Limitações",
    ):
        assert secao.lower() in texto.lower()


def test_relatorio_mostra_erro_do_holdout(tmp_path):
    texto = gerar_relatorio(tmp_path / "relatorio.md").read_text(encoding="utf-8")

    assert "Erro absoluto" in texto
    assert "Erro percentual" in texto
    assert "R² do split aleatório" in texto


def test_relatorio_gera_seis_figuras(tmp_path):
    gerar_relatorio(tmp_path / "relatorio.md", tmp_path / "figuras")

    pngs = sorted(p.name for p in (tmp_path / "figuras").glob("*.png"))
    assert pngs == [
        "comparacao_modelos.png",
        "desafio.png",
        "distribuicao_vendas.png",
        "previsao_futura.png",
        "residuos.png",
        "serie_sintetica.png",
    ]


def test_sem_figuras_nao_cria_pasta(tmp_path):
    gerar_relatorio(tmp_path / "relatorio.md")

    assert not (tmp_path / "figuras").exists()


def test_cli_resumo(capsys):
    codigo = main(["resumo"])
    saida = capsys.readouterr().out

    assert codigo == 0
    assert "Desafio (12 meses)" in saida
    assert "Série sintética (48 meses)" in saida
    assert "melhor baseline" in saida
