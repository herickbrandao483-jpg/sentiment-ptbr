"""Testes das duas abordagens, com foco nas regras de negacao e intensidade.

A maior parte dos testes cobre o motor lexical, porque e nele que estao as
decisoes escritas a mao e, portanto, e ele que pode regredir sem aviso. Os
testes de ML verificam contrato (treina, preve, salva, carrega) e nao
acuracia: o dataset e sintetico, e cravar um numero de acuracia aqui daria
uma falsa sensacao de qualidade.
"""

from __future__ import annotations

import csv
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts.make_sample_data import concordar, gerar_exemplos, salvar_csv  # noqa: E402
from sentiment_ptbr.cli import main as cli_main  # noqa: E402
from sentiment_ptbr.lexicon import (  # noqa: E402
    LEXICO_NORMALIZADO,
    normalizar_texto,
    polaridade_do_termo,
    tamanho_do_lexico,
    tokenizar,
)
from sentiment_ptbr.ml import (  # noqa: E402
    ClassificadorML,
    carregar_dataset,
    construir_pipeline,
)
from sentiment_ptbr.rules import AnalisadorLexico, analisar_texto  # noqa: E402

CAMINHO_DATASET = Path(__file__).resolve().parents[1] / "data" / "amostra_sentimentos.csv"


@pytest.fixture(scope="module")
def analisador() -> AnalisadorLexico:
    """Analisador lexical com os parametros padrao."""
    return AnalisadorLexico()


@pytest.fixture(scope="module")
def modelo_treinado() -> ClassificadorML:
    """Modelo de ML treinado uma unica vez para todos os testes do modulo."""
    modelo = ClassificadorML()
    modelo.treinar_de_csv(CAMINHO_DATASET)
    return modelo


# ---------------------------------------------------------------------------
# Lexico e tokenizacao
# ---------------------------------------------------------------------------


def test_lexico_tem_termos_das_duas_polaridades():
    """O lexico precisa cobrir as duas pontas, e nao so elogios."""
    contagem = tamanho_do_lexico()
    assert contagem["positivos"] >= 100
    assert contagem["negativos"] >= 100
    assert contagem["total"] == len(LEXICO_NORMALIZADO)


def test_polaridades_estao_no_intervalo_valido():
    """Nenhuma polaridade pode escapar de [-1, 1]."""
    assert all(-1.0 <= valor <= 1.0 for valor in LEXICO_NORMALIZADO.values())
    assert all(valor != 0.0 for valor in LEXICO_NORMALIZADO.values())


def test_polaridade_ignora_acento_e_caixa():
    """'Otimo', 'ótimo' e 'ÓTIMO' precisam dar o mesmo resultado."""
    assert polaridade_do_termo("ótimo") == polaridade_do_termo("otimo")
    assert polaridade_do_termo("ÓTIMO") == polaridade_do_termo("otimo")
    assert polaridade_do_termo("palavra-que-nao-existe") is None


def test_normalizar_texto_remove_acentos_e_espacos():
    """A normalizacao deve produzir texto minusculo, sem acento e sem sobras."""
    assert normalizar_texto("  Não   É   PÉSSIMO ") == "nao e pessimo"


def test_tokenizar_junta_expressoes_compostas():
    """Expressoes de varias palavras viram um token so."""
    assert tokenizar("nao vale a pena") == ["nao", "vale_a_pena"]
    assert "deixa_a_desejar" in tokenizar("o produto deixa a desejar")


def test_tokenizar_preserva_pontuacao_forte_e_emoticon():
    """Pontuacao forte delimita escopo, entao precisa virar token."""
    assert tokenizar("bom! ruim?") == ["bom", "!", "ruim", "?"]
    assert ":(" in tokenizar("chegou quebrado :(")


# ---------------------------------------------------------------------------
# Classificacao basica
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "texto, esperado",
    [
        ("Adorei o atendimento", "positivo"),
        ("O produto e excelente", "positivo"),
        ("Que porcaria de servico", "negativo"),
        ("Fiquei muito decepcionado", "negativo"),
        ("O pedido foi feito pelo site as dez horas", "neutro"),
        ("A caixa tem trinta centimetros", "neutro"),
    ],
)
def test_classificacao_basica(analisador, texto, esperado):
    """Casos diretos, sem modificadores, nas tres classes."""
    assert analisador.analisar(texto).rotulo == esperado


def test_texto_sem_termo_polar_tem_escore_zero(analisador):
    """Sem termo do lexico, o escore e exatamente zero."""
    resultado = analisador.analisar("O pedido chegou na quarta-feira")
    assert resultado.escore == 0.0
    assert resultado.contribuicoes == []


# ---------------------------------------------------------------------------
# Negacao
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "texto, esperado",
    [
        ("Nao gostei do produto", "negativo"),
        ("Nao recomendo essa loja", "negativo"),
        ("Nunca vou comprar de novo, o servico nao presta", "negativo"),
        ("Nao e ruim", "positivo"),
        ("O produto nao veio quebrado", "positivo"),
        ("Nao tem nada de bom", "negativo"),
    ],
)
def test_negacao_inverte_polaridade(analisador, texto, esperado):
    """A negacao precisa virar o sinal do termo que ela alcanca."""
    assert analisador.analisar(texto).rotulo == esperado


def test_negacao_marca_a_contribuicao(analisador):
    """A contribuicao registra que houve negacao, para poder explicar."""
    resultado = analisador.analisar("Nao gostei")
    assert len(resultado.contribuicoes) == 1
    contribuicao = resultado.contribuicoes[0]
    assert contribuicao.termo == "gostei"
    assert contribuicao.negado is True
    assert contribuicao.valor < 0
    assert "negado" in contribuicao.descrever()


def test_negacao_atenua_a_intensidade(analisador):
    """'Nao e bom' precisa ser menos negativo do que 'e ruim'.

    Dizer que algo nao e bom e mais brando do que chamar de ruim, e o fator
    de atenuacao existe justamente para registrar essa diferenca.
    """
    negado = analisador.analisar("O produto nao e bom").escore
    direto = analisador.analisar("O produto e ruim").escore
    assert negado < 0
    assert abs(negado) < abs(direto)


def test_concordancia_negativa_nao_cancela_a_negacao(analisador):
    """'Nao e nada ruim' e elogio: o 'nada' reforca o 'nao'."""
    resultado = analisador.analisar("O filme nao e nada ruim")
    assert resultado.rotulo == "positivo"


def test_negacao_nao_atravessa_pontuacao_forte(analisador):
    """Depois de um ponto final, a negacao anterior nao vale mais."""
    resultado = analisador.analisar("Nao. O atendimento foi otimo")
    assert resultado.rotulo == "positivo"
    assert all(not c.negado for c in resultado.contribuicoes)


def test_negacao_nao_atravessa_adversativa(analisador):
    """A conjuncao adversativa fecha o escopo da negacao anterior."""
    resultado = analisador.analisar("Nao esperava muito, mas o hotel e otimo")
    otimo = [c for c in resultado.contribuicoes if c.termo == "otimo"]
    assert otimo and otimo[0].negado is False
    assert resultado.rotulo == "positivo"


def test_negacao_respeita_a_janela(analisador):
    """Negador distante demais nao deve alcancar o termo polar."""
    curto = AnalisadorLexico(janela_negacao=1)
    resultado = curto.analisar("nao foi um dia bom")
    assert all(not c.negado for c in resultado.contribuicoes)
    assert resultado.rotulo == "positivo"


# ---------------------------------------------------------------------------
# Intensificadores e redutores
# ---------------------------------------------------------------------------


def test_intensificador_amplifica(analisador):
    """'Muito bom' precisa pontuar mais alto que 'bom'."""
    assert analisador.analisar("muito bom").escore > analisador.analisar("bom").escore


def test_redutor_atenua(analisador):
    """'Meio bom' precisa pontuar menos que 'bom', sem trocar de sinal."""
    reduzido = analisador.analisar("meio bom").escore
    simples = analisador.analisar("bom").escore
    assert 0 < reduzido < simples


def test_intensificador_posposto_tambem_conta(analisador):
    """Em portugues o modificador tambem vem depois: 'bom demais'."""
    assert (
        analisador.analisar("bom demais").escore > analisador.analisar("bom").escore
    )


def test_intensificador_soma_com_negacao(analisador):
    """'Nao e muito bom' e negativo e mais forte que 'nao e bom'."""
    forte = analisador.analisar("nao e muito bom").escore
    fraco = analisador.analisar("nao e bom").escore
    assert forte < 0 and fraco < 0
    assert forte < fraco


@pytest.mark.parametrize(
    "texto, esperado_maior",
    [("extremamente ruim", "ruim"), ("super caro", "caro")],
)
def test_intensificadores_variados(analisador, texto, esperado_maior):
    """Outros intensificadores do dicionario tambem precisam funcionar."""
    assert abs(analisador.analisar(texto).escore) > abs(
        analisador.analisar(esperado_maior).escore
    )


def test_exclamacao_amplifica_o_escore(analisador):
    """Exclamacao aumenta a intensidade, sem mudar a classe."""
    com = analisador.analisar("produto otimo!!!")
    sem = analisador.analisar("produto otimo")
    assert com.escore > sem.escore
    assert com.rotulo == sem.rotulo == "positivo"


# ---------------------------------------------------------------------------
# Escopo por oracao
# ---------------------------------------------------------------------------


def test_adversativa_desloca_o_peso_para_a_segunda_oracao(analisador):
    """Em 'e caro, mas vale a pena' a segunda oracao manda no resultado."""
    resultado = analisador.analisar("O preco e caro, mas vale a pena")
    assert resultado.rotulo == "positivo"
    pesos = {c.termo: c.peso_oracao for c in resultado.contribuicoes}
    assert pesos["caro"] < pesos["vale_a_pena"]


def test_ordem_das_oracoes_muda_o_resultado(analisador):
    """A mesma frase invertida pelo 'mas' precisa mudar de classe."""
    positiva = analisador.analisar("e caro, mas o produto e otimo")
    negativa = analisador.analisar("o produto e otimo, mas e caro demais")
    assert positiva.rotulo == "positivo"
    assert negativa.escore < positiva.escore


# ---------------------------------------------------------------------------
# API e validacao
# ---------------------------------------------------------------------------


def test_resultado_serializa_para_json(analisador):
    """O dicionario do resultado precisa conter os campos usados pela CLI."""
    dados = analisador.analisar("nao gostei").como_dicionario()
    assert dados["rotulo"] == "negativo"
    assert dados["contribuicoes"][0]["negado"] is True
    assert isinstance(dados["escore"], float)


def test_prever_tem_a_mesma_interface_do_ml(analisador):
    """As duas abordagens precisam responder a prever(lista) -> lista."""
    rotulos = analisador.prever(["adorei", "odiei", "chegou hoje"])
    assert rotulos == ["positivo", "negativo", "neutro"]


def test_atalho_analisar_texto():
    """A funcao de conveniencia usa os parametros padrao."""
    assert analisar_texto("Produto muito bom").rotulo == "positivo"


@pytest.mark.parametrize(
    "argumentos",
    [{"janela_negacao": 0}, {"fator_negacao": 0.0}, {"fator_negacao": 1.5}, {"limiar": 1.0}],
)
def test_parametros_invalidos_sao_rejeitados(argumentos):
    """Parametro fora da faixa deve falhar na construcao, nao no uso."""
    with pytest.raises(ValueError):
        AnalisadorLexico(**argumentos)


@pytest.mark.xfail(
    strict=True,
    reason=(
        "limitacao conhecida: em 'nunca vi nada tao ruim' a negacao pertence "
        "ao verbo, nao ao adjetivo, e a janela fixa nao distingue os dois casos"
    ),
)
def test_superlativo_negado_ainda_nao_e_tratado(analisador):
    """Caso que a janela fixa de negacao ainda erra, documentado de proposito."""
    assert analisador.analisar("nunca vi nada tao ruim").rotulo == "negativo"


# ---------------------------------------------------------------------------
# Dataset sintetico
# ---------------------------------------------------------------------------


def test_gerador_e_deterministico():
    """Mesma semente, mesmo dataset: o arquivo versionado e reproduzivel."""
    assert gerar_exemplos(60, semente=7) == gerar_exemplos(60, semente=7)


def test_gerador_cobre_as_tres_classes_sem_repetir():
    """As tres classes precisam aparecer e os textos precisam ser unicos."""
    exemplos = gerar_exemplos(300, semente=1)
    rotulos = {rotulo for _, rotulo in exemplos}
    textos = [texto for texto, _ in exemplos]
    assert rotulos == {"positivo", "negativo", "neutro"}
    assert len(textos) == len(set(textos))


@pytest.mark.parametrize(
    "adjetivo, genero, esperado",
    [
        ("otimo", "f", "otima"),
        ("otimo", "m", "otimo"),
        ("bom", "f", "boa"),
        ("excelente", "f", "excelente"),
        ("horrivel", "f", "horrivel"),
    ],
)
def test_concordancia_de_genero_do_gerador(adjetivo, genero, esperado):
    """O gerador nao pode produzir 'a entrega e otimo'."""
    assert concordar(adjetivo, genero) == esperado


def test_dataset_versionado_esta_valido():
    """O CSV que acompanha o repositorio precisa carregar sem ajustes."""
    dados = carregar_dataset(CAMINHO_DATASET)
    assert set(dados.columns) >= {"texto", "rotulo"}
    assert set(dados["rotulo"]) == {"positivo", "negativo", "neutro"}
    assert len(dados) > 500


def test_carregar_dataset_recusa_rotulo_desconhecido(tmp_path):
    """Rotulo fora das tres classes precisa falhar com mensagem clara."""
    caminho = tmp_path / "ruim.csv"
    with caminho.open("w", encoding="utf-8", newline="") as arquivo:
        escritor = csv.writer(arquivo)
        escritor.writerow(["texto", "rotulo"])
        escritor.writerow(["texto qualquer", "irritado"])
    with pytest.raises(ValueError, match="rotulos desconhecidos"):
        carregar_dataset(caminho)


def test_carregar_dataset_inexistente_orienta_o_usuario(tmp_path):
    """O erro precisa dizer qual comando gera o arquivo que falta."""
    with pytest.raises(FileNotFoundError, match="make_sample_data"):
        carregar_dataset(tmp_path / "nao_existe.csv")


# ---------------------------------------------------------------------------
# Abordagem de ML
# ---------------------------------------------------------------------------


def test_modelo_treina_e_classifica(modelo_treinado):
    """Contrato basico: depois de treinar, o modelo devolve rotulos validos."""
    rotulos = modelo_treinado.prever(
        ["o produto e otimo", "odiei o atendimento", "o pedido chegou hoje"]
    )
    assert all(rotulo in {"positivo", "negativo", "neutro"} for rotulo in rotulos)
    assert all(isinstance(rotulo, str) for rotulo in rotulos)


def test_modelo_devolve_probabilidades_que_somam_um(modelo_treinado):
    """As probabilidades por classe precisam formar uma distribuicao."""
    rotulo, probabilidades = modelo_treinado.prever_um("nao gostei do produto")
    assert rotulo in probabilidades
    assert pytest.approx(sum(probabilidades.values()), abs=1e-6) == 1.0


def test_modelo_sem_treino_recusa_prever():
    """Prever antes de treinar precisa falhar com mensagem util."""
    with pytest.raises(RuntimeError, match="nao treinado"):
        ClassificadorML().prever(["qualquer coisa"])


def test_treinar_exige_duas_classes():
    """Um conjunto de uma classe so nao treina classificador."""
    with pytest.raises(ValueError, match="duas classes"):
        ClassificadorML().treinar(["a", "b"], ["positivo", "positivo"])


def test_salvar_e_carregar_preserva_as_previsoes(modelo_treinado, tmp_path):
    """O modelo recarregado do disco precisa decidir igual ao original."""
    caminho = tmp_path / "modelo.joblib"
    modelo_treinado.salvar(caminho)
    recarregado = ClassificadorML.carregar(caminho)
    textos = ["o produto e otimo", "que porcaria", "chegou na terca"]
    assert recarregado.prever(textos) == modelo_treinado.prever(textos)


def test_pipeline_usa_bigramas():
    """Sem bigramas o modelo perde 'nao gostei', que e o caso critico."""
    pipeline = construir_pipeline()
    assert pipeline.named_steps["tfidf"].ngram_range == (1, 2)


def test_termos_informativos_saem_por_classe(modelo_treinado):
    """A listagem de pesos e o contraponto de interpretabilidade do ML."""
    termos = modelo_treinado.termos_mais_informativos(5)
    assert set(termos) == {"positivo", "negativo", "neutro"}
    assert all(len(lista) == 5 for lista in termos.values())


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def test_cli_lexico_em_json(capsys):
    """O subcomando lexico precisa emitir JSON valido."""
    import json

    codigo = cli_main(["lexico", "Nao gostei do produto", "--json"])
    saida = json.loads(capsys.readouterr().out)
    assert codigo == 0
    assert saida["rotulo"] == "negativo"


def test_cli_info_mostra_tamanho_do_lexico(capsys):
    """O subcomando info resume o dicionario embutido."""
    assert cli_main(["info"]) == 0
    assert "Lexico embutido" in capsys.readouterr().out


def test_cli_ml_sem_modelo_falha_com_codigo_dois(capsys, tmp_path):
    """Sem modelo treinado, a CLI orienta em vez de estourar traceback."""
    codigo = cli_main(["ml", "teste", "--modelo", str(tmp_path / "ausente.joblib")])
    assert codigo == 2
    assert "Treine antes" in capsys.readouterr().err


def test_cli_compare_roda_as_duas_abordagens(capsys, tmp_path):
    """Teste de ponta a ponta: treina, salva e compara em um texto so."""
    modelo = tmp_path / "modelo.joblib"
    dados = tmp_path / "dados.csv"
    salvar_csv(gerar_exemplos(300, semente=3), dados)
    assert cli_main(["treinar", "--dados", str(dados), "--modelo", str(modelo)]) == 0
    capsys.readouterr()
    assert cli_main(["compare", "Nao gostei do produto", "--modelo", str(modelo)]) == 0
    saida = capsys.readouterr().out
    assert "Abordagem lexical" in saida
    assert "Abordagem ML" in saida
    assert ("DIVERGENCIA" in saida) or ("CONCORDANCIA" in saida)
