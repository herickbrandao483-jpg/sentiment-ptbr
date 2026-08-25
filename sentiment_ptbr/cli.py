"""Interface de linha de comando do sentiment-ptbr.

Subcomandos disponiveis:

    lexico   analisa um texto so com o lexico e as regras
    treinar  treina o modelo de ML a partir do dataset e salva em disco
    ml       classifica um texto com o modelo treinado
    compare  roda as duas abordagens no mesmo texto e aponta divergencia

As mensagens sao impressas sem acentuacao de proposito: e a parte do projeto
que roda em terminal de servidor, onde a codificacao nem sempre e UTF-8. O
README, esse sim, usa portugues acentuado normal.

Uso:
    python3 -m sentiment_ptbr.cli compare "Nao gostei do produto"
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import List, Optional

from sentiment_ptbr.lexicon import tamanho_do_lexico
from sentiment_ptbr.ml import (
    CAMINHO_DADOS_PADRAO,
    CAMINHO_MODELO_PADRAO,
    ClassificadorML,
)
from sentiment_ptbr.rules import AnalisadorLexico, ResultadoLexico

LARGURA = 62


def _titulo(texto: str) -> str:
    """Formata um cabecalho de secao com largura fixa."""
    return f"\n{texto}\n{'-' * LARGURA}"


def _formatar_lexico(resultado: ResultadoLexico, detalhado: bool) -> str:
    """Monta a saida textual da analise lexical."""
    linhas = [
        f"Texto:  {resultado.texto}",
        f"Rotulo: {resultado.rotulo}",
        f"Escore: {resultado.escore:+.4f} (bruto {resultado.escore_bruto:+.4f})",
    ]
    if resultado.contribuicoes:
        linhas.append("Termos encontrados:")
        for contribuicao in resultado.contribuicoes:
            linhas.append(f"  - {contribuicao.descrever()}")
    else:
        linhas.append("Termos encontrados: nenhum termo do lexico apareceu")
    if detalhado:
        linhas.append(f"Tokens: {' '.join(resultado.tokens)}")
    return "\n".join(linhas)


def _formatar_probabilidades(probabilidades: dict) -> str:
    """Formata as probabilidades por classe em uma linha."""
    ordenadas = sorted(probabilidades.items(), key=lambda par: -par[1])
    return "  ".join(f"{classe}={valor:.3f}" for classe, valor in ordenadas)


def comando_lexico(argumentos: argparse.Namespace) -> int:
    """Executa o subcomando `lexico`."""
    analisador = AnalisadorLexico(
        janela_negacao=argumentos.janela, limiar=argumentos.limiar
    )
    resultado = analisador.analisar(argumentos.texto)
    if argumentos.json:
        print(json.dumps(resultado.como_dicionario(), ensure_ascii=False, indent=2))
    else:
        print(_formatar_lexico(resultado, argumentos.detalhado))
    return 0


def comando_treinar(argumentos: argparse.Namespace) -> int:
    """Executa o subcomando `treinar`."""
    modelo = ClassificadorML()
    relatorio = modelo.treinar_de_csv(
        caminho=argumentos.dados,
        proporcao_teste=argumentos.proporcao_teste,
        semente=argumentos.semente,
    )
    caminho = modelo.salvar(argumentos.modelo)
    print(_titulo("Treino concluido"))
    print(relatorio.resumo())
    print(_titulo("Termos de maior peso por classe"))
    for classe, termos in sorted(modelo.termos_mais_informativos(8).items()):
        print(f"  {classe}: {', '.join(termos)}")
    print(f"\nModelo salvo em: {caminho}")
    print(
        "Lembrete: o dataset e sintetico. Esta acuracia mede aprendizado dos\n"
        "moldes do gerador, nao desempenho em avaliacoes reais."
    )
    return 0


def comando_ml(argumentos: argparse.Namespace) -> int:
    """Executa o subcomando `ml`."""
    try:
        modelo = ClassificadorML.carregar(argumentos.modelo)
    except FileNotFoundError as erro:
        print(f"Erro: {erro}", file=sys.stderr)
        return 2
    rotulo, probabilidades = modelo.prever_um(argumentos.texto)
    if argumentos.json:
        print(
            json.dumps(
                {
                    "texto": argumentos.texto,
                    "rotulo": rotulo,
                    "probabilidades": {
                        classe: round(valor, 4)
                        for classe, valor in probabilidades.items()
                    },
                },
                ensure_ascii=False,
                indent=2,
            )
        )
    else:
        print(f"Texto:  {argumentos.texto}")
        print(f"Rotulo: {rotulo}")
        print(f"Probabilidades: {_formatar_probabilidades(probabilidades)}")
    return 0


def comando_compare(argumentos: argparse.Namespace) -> int:
    """Executa o subcomando `compare`, rodando as duas abordagens.

    A divergencia entre as abordagens e a informacao mais util deste
    repositorio: ela mostra onde as regras escritas a mao e o modelo
    aprendido discordam, que costuma ser onde o texto e ambiguo ou onde o
    dataset de treino nao cobre o vocabulario usado.
    """
    resultado_lexico = AnalisadorLexico(
        janela_negacao=argumentos.janela, limiar=argumentos.limiar
    ).analisar(argumentos.texto)
    try:
        modelo = ClassificadorML.carregar(argumentos.modelo)
    except FileNotFoundError as erro:
        print(f"Erro: {erro}", file=sys.stderr)
        return 2
    rotulo_ml, probabilidades = modelo.prever_um(argumentos.texto)
    divergem = resultado_lexico.rotulo != rotulo_ml

    if argumentos.json:
        print(
            json.dumps(
                {
                    "texto": argumentos.texto,
                    "lexico": resultado_lexico.como_dicionario(),
                    "ml": {
                        "rotulo": rotulo_ml,
                        "probabilidades": {
                            classe: round(valor, 4)
                            for classe, valor in probabilidades.items()
                        },
                    },
                    "divergencia": divergem,
                },
                ensure_ascii=False,
                indent=2,
            )
        )
        return 0

    print(f"Texto: {argumentos.texto}")
    print(_titulo("Abordagem lexical (regras)"))
    print(_formatar_lexico(resultado_lexico, argumentos.detalhado))
    print(_titulo("Abordagem ML (TF-IDF + regressao logistica)"))
    print(f"Rotulo: {rotulo_ml}")
    print(f"Probabilidades: {_formatar_probabilidades(probabilidades)}")
    print(_titulo("Veredito"))
    if divergem:
        print(
            f"DIVERGENCIA: lexico disse '{resultado_lexico.rotulo}' e "
            f"ML disse '{rotulo_ml}'."
        )
        print(
            "Vale olhar os termos listados acima: divergencia costuma indicar\n"
            "vocabulario fora do dataset de treino ou frase ambigua."
        )
    else:
        print(f"CONCORDANCIA: as duas abordagens disseram '{rotulo_ml}'.")
    return 0


def comando_info(argumentos: argparse.Namespace) -> int:
    """Executa o subcomando `info`, que resume o tamanho do lexico."""
    contagem = tamanho_do_lexico()
    print(_titulo("Lexico embutido"))
    for chave in ("total", "positivos", "negativos", "intensificadores", "redutores", "negadores"):
        print(f"  {chave:>17s}: {contagem[chave]}")
    return 0


def construir_parser() -> argparse.ArgumentParser:
    """Monta o parser com todos os subcomandos."""
    parser = argparse.ArgumentParser(
        prog="sentiment-ptbr",
        description=(
            "Analise de sentimento em portugues brasileiro por duas "
            "abordagens: lexico com regras e TF-IDF com regressao logistica."
        ),
    )
    subcomandos = parser.add_subparsers(dest="comando", required=True)

    def _adicionar_opcoes_lexico(sub: argparse.ArgumentParser) -> None:
        sub.add_argument("texto", help="texto a analisar")
        sub.add_argument(
            "--janela",
            type=int,
            default=3,
            help="tokens inspecionados antes do termo polar (padrao: 3)",
        )
        sub.add_argument(
            "--limiar",
            type=float,
            default=0.15,
            help="zona neutra em torno de zero (padrao: 0.15)",
        )
        sub.add_argument(
            "--detalhado", action="store_true", help="mostra os tokens gerados"
        )
        sub.add_argument("--json", action="store_true", help="saida em JSON")

    sub_lexico = subcomandos.add_parser(
        "lexico", help="analisa um texto com o lexico e as regras"
    )
    _adicionar_opcoes_lexico(sub_lexico)
    sub_lexico.set_defaults(funcao=comando_lexico)

    sub_treinar = subcomandos.add_parser(
        "treinar", help="treina o modelo de ML e salva em disco"
    )
    sub_treinar.add_argument("--dados", type=Path, default=CAMINHO_DADOS_PADRAO)
    sub_treinar.add_argument("--modelo", type=Path, default=CAMINHO_MODELO_PADRAO)
    sub_treinar.add_argument("--proporcao-teste", type=float, default=0.25)
    sub_treinar.add_argument("--semente", type=int, default=42)
    sub_treinar.set_defaults(funcao=comando_treinar)

    sub_ml = subcomandos.add_parser("ml", help="classifica um texto com o modelo de ML")
    sub_ml.add_argument("texto", help="texto a classificar")
    sub_ml.add_argument("--modelo", type=Path, default=CAMINHO_MODELO_PADRAO)
    sub_ml.add_argument("--json", action="store_true", help="saida em JSON")
    sub_ml.set_defaults(funcao=comando_ml)

    sub_compare = subcomandos.add_parser(
        "compare",
        aliases=["comparar"],
        help="roda as duas abordagens e mostra a divergencia",
    )
    _adicionar_opcoes_lexico(sub_compare)
    sub_compare.add_argument("--modelo", type=Path, default=CAMINHO_MODELO_PADRAO)
    sub_compare.set_defaults(funcao=comando_compare)

    sub_info = subcomandos.add_parser("info", help="mostra o tamanho do lexico")
    sub_info.set_defaults(funcao=comando_info)

    return parser


def main(argv: Optional[List[str]] = None) -> int:
    """Ponto de entrada da CLI. Devolve o codigo de saida do processo."""
    parser = construir_parser()
    argumentos = parser.parse_args(argv if argv is not None else sys.argv[1:])
    return int(argumentos.funcao(argumentos))


if __name__ == "__main__":
    raise SystemExit(main())
