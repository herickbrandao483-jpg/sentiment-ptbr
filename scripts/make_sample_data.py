#!/usr/bin/env python3
"""Gera o conjunto de exemplos sintetico usado para treinar a abordagem de ML.

O dataset e montado por combinacao de moldes: um sujeito ("o produto", "o
atendimento"), um molde de opiniao e, as vezes, um complemento. Isso da
variedade lexical suficiente para o TF-IDF ter o que aprender, sem depender
de nenhum download.

Aviso importante, repetido no README: estes textos sao artificiais. A
acuracia medida neles diz apenas que o modelo aprendeu os moldes; nao e
estimativa de desempenho em avaliacoes reais de usuarios.

Uso:
    python3 scripts/make_sample_data.py --saida data/amostra_sentimentos.csv
"""

from __future__ import annotations

import argparse
import csv
import random
import sys
from pathlib import Path
from typing import Dict, List, Tuple

CAMINHO_PADRAO = Path("data/amostra_sentimentos.csv")
SEMENTE_PADRAO = 42
QUANTIDADE_PADRAO = 900

#: Sujeitos possiveis, ja com as formas contraidas que o portugues exige.
SUJEITOS: List[Dict[str, str]] = [
    {"nome": "o produto", "de": "do produto", "com": "com o produto", "genero": "m"},
    {"nome": "a entrega", "de": "da entrega", "com": "com a entrega", "genero": "f"},
    {"nome": "o atendimento", "de": "do atendimento", "com": "com o atendimento", "genero": "m"},
    {"nome": "o aplicativo", "de": "do aplicativo", "com": "com o aplicativo", "genero": "m"},
    {"nome": "o hotel", "de": "do hotel", "com": "com o hotel", "genero": "m"},
    {"nome": "o restaurante", "de": "do restaurante", "com": "com o restaurante", "genero": "m"},
    {"nome": "a comida", "de": "da comida", "com": "com a comida", "genero": "f"},
    {"nome": "o notebook", "de": "do notebook", "com": "com o notebook", "genero": "m"},
    {"nome": "o fone de ouvido", "de": "do fone de ouvido", "com": "com o fone", "genero": "m"},
    {"nome": "a loja", "de": "da loja", "com": "com a loja", "genero": "f"},
    {"nome": "o suporte tecnico", "de": "do suporte", "com": "com o suporte", "genero": "m"},
    {"nome": "o curso", "de": "do curso", "com": "com o curso", "genero": "m"},
    {"nome": "o filme", "de": "do filme", "com": "com o filme", "genero": "m"},
    {"nome": "a viagem", "de": "da viagem", "com": "com a viagem", "genero": "f"},
    {"nome": "o servico", "de": "do servico", "com": "com o servico", "genero": "m"},
    {"nome": "a embalagem", "de": "da embalagem", "com": "com a embalagem", "genero": "f"},
]

ADJETIVOS_POSITIVOS = [
    "otimo",
    "excelente",
    "maravilhoso",
    "perfeito",
    "impecavel",
    "sensacional",
    "bom",
    "confiavel",
    "caprichado",
]

ADJETIVOS_NEGATIVOS = [
    "pessimo",
    "horrivel",
    "terrivel",
    "ruim",
    "lamentavel",
    "decepcionante",
    "fraco",
    "inaceitavel",
    "sofrivel",
]

INTENSIFICADORES = ["muito", "bastante", "realmente", "extremamente", "super"]

MOLDES_POSITIVOS = [
    "{nome} e {intensificador} {adjetivo}",
    "{nome} foi {adjetivo} do inicio ao fim",
    "adorei {nome}, recomendo para todo mundo",
    "amei {nome}, valeu cada centavo",
    "gostei {intensificador} {de}",
    "estou {intensificador} satisfeito {com}",
    "{nome} superou as minhas expectativas",
    "nota dez para {nome}, sem nenhuma reclamacao",
    "voltarei a comprar, {nome} e {adjetivo}",
    "{nome} chegou antes do prazo e veio {adjetivo}",
    "o atendimento foi gentil e {nome} e {adjetivo}",
    "vale a pena, {nome} e {adjetivo}",
    "melhor compra do ano, {nome} e {adjetivo}",
    "{nome} funciona bem e o preco e justo",
    "parabens pela qualidade, {nome} e {adjetivo}",
    "experiencia otima, {nome} me surpreendeu",
    "indico sem medo, {nome} e {intensificador} {adjetivo}",
    "estou feliz com a compra, {nome} e {adjetivo}",
]

MOLDES_NEGATIVOS = [
    "{nome} e {intensificador} {adjetivo}",
    "{nome} foi {adjetivo} do inicio ao fim",
    "nao gostei {de}, nao recomendo",
    "odiei {nome}, perda de tempo",
    "estou insatisfeito {com}, quero o dinheiro de volta",
    "{nome} chegou com defeito e ninguem resolveu",
    "{nome} deixa a desejar, esperava muito mais",
    "arrependido da compra, {nome} e {adjetivo}",
    "nunca mais compro aqui, {nome} e {adjetivo}",
    "{nome} atrasou e o suporte ignorou meus emails",
    "propaganda enganosa, {nome} nao presta",
    "{nome} quebrou em uma semana, dinheiro jogado fora",
    "pessimo custo beneficio, {nome} e {adjetivo} pelo preco que cobram",
    "descaso total, {nome} e {intensificador} {adjetivo}",
    "nao vale o que cobram, {nome} e {adjetivo}",
    "fiquei frustrado {com}, atendimento grosseiro",
    "{nome} chegou em condicoes lamentaveis",
    "experiencia horrivel, {nome} e {adjetivo}",
]

MOLDES_NEUTROS = [
    "{nome} chegou na terca-feira pela manha",
    "recebi o codigo de rastreio {de} hoje",
    "o pagamento {de} foi feito no cartao em tres vezes",
    "a nota fiscal {de} veio por email",
    "{nome} tem doze meses de garantia",
    "o pedido foi feito pelo aplicativo as oito horas",
    "{nome} deve chegar na proxima semana",
    "abri um chamado sobre {nome} nesta segunda",
    "{nome} pesa cerca de dois quilos",
    "o manual {de} esta em portugues e ingles",
    "acompanho o status {de} pelo site",
    "{nome} foi entregue no endereco do trabalho",
    "solicitei a troca {de} pelo formulario padrao",
    "{nome} vem em uma caixa de papelao",
    "o prazo informado para {nome} era de cinco dias uteis",
    "a cor {de} e a mesma da foto do anuncio",
    "usei {nome} durante o mes de marco",
    "consultei o valor {de} antes de fechar o pedido",
]


#: Adjetivos irregulares na flexao de genero.
FLEXAO_IRREGULAR = {"bom": "boa"}


def concordar(adjetivo: str, genero: str) -> str:
    """Flexiona o adjetivo no genero do sujeito.

    Sem isso o gerador produz frases como "a entrega e otimo", que sujam o
    treino com portugues que ninguem escreve. Adjetivos terminados em -e ou
    em consoante ("excelente", "horrivel") sao invariaveis e passam batido.

    >>> concordar("otimo", "f")
    'otima'
    >>> concordar("bom", "f")
    'boa'
    >>> concordar("excelente", "f")
    'excelente'
    """
    if genero != "f" or not adjetivo:
        return adjetivo
    if adjetivo in FLEXAO_IRREGULAR:
        return FLEXAO_IRREGULAR[adjetivo]
    if adjetivo.endswith("o"):
        return adjetivo[:-1] + "a"
    return adjetivo


def _preencher(molde: str, sujeito: Dict[str, str], adjetivo: str, intensificador: str) -> str:
    """Substitui os campos de um molde por um sujeito e seus modificadores."""
    return molde.format(
        nome=sujeito["nome"],
        de=sujeito["de"],
        com=sujeito["com"],
        adjetivo=concordar(adjetivo, sujeito["genero"]),
        intensificador=intensificador,
    )


def gerar_exemplos(
    quantidade: int = QUANTIDADE_PADRAO, semente: int = SEMENTE_PADRAO
) -> List[Tuple[str, str]]:
    """Gera pares (texto, rotulo) balanceados entre as tres classes.

    A geracao e deterministica para uma dada semente e remove duplicatas, de
    modo que o mesmo comando sempre produz o mesmo arquivo.
    """
    if quantidade < 3:
        raise ValueError("quantidade deve ser >= 3")
    sorteio = random.Random(semente)
    por_classe = quantidade // 3
    configuracoes = (
        ("positivo", MOLDES_POSITIVOS, ADJETIVOS_POSITIVOS),
        ("negativo", MOLDES_NEGATIVOS, ADJETIVOS_NEGATIVOS),
        ("neutro", MOLDES_NEUTROS, [""]),
    )

    exemplos: List[Tuple[str, str]] = []
    for rotulo, moldes, adjetivos in configuracoes:
        vistos = set()
        tentativas = 0
        limite_tentativas = por_classe * 60
        while len(vistos) < por_classe and tentativas < limite_tentativas:
            tentativas += 1
            texto = _preencher(
                sorteio.choice(moldes),
                sorteio.choice(SUJEITOS),
                sorteio.choice(adjetivos),
                sorteio.choice(INTENSIFICADORES),
            )
            texto = " ".join(texto.split())
            if texto in vistos:
                continue
            vistos.add(texto)
            exemplos.append((texto, rotulo))
    sorteio.shuffle(exemplos)
    return exemplos


def salvar_csv(exemplos: List[Tuple[str, str]], caminho: Path) -> Path:
    """Escreve os exemplos em CSV com as colunas texto e rotulo."""
    caminho.parent.mkdir(parents=True, exist_ok=True)
    with caminho.open("w", encoding="utf-8", newline="") as arquivo:
        escritor = csv.writer(arquivo)
        escritor.writerow(["texto", "rotulo"])
        escritor.writerows(exemplos)
    return caminho


def _analisar_argumentos(argv: List[str]) -> argparse.Namespace:
    """Le os argumentos de linha de comando do gerador."""
    parser = argparse.ArgumentParser(
        description="Gera o dataset sintetico de sentimento em PT-BR."
    )
    parser.add_argument("--saida", type=Path, default=CAMINHO_PADRAO)
    parser.add_argument("--n", type=int, default=QUANTIDADE_PADRAO)
    parser.add_argument("--semente", type=int, default=SEMENTE_PADRAO)
    return parser.parse_args(argv)


def main(argv: List[str] | None = None) -> int:
    """Ponto de entrada do script."""
    argumentos = _analisar_argumentos(argv if argv is not None else sys.argv[1:])
    exemplos = gerar_exemplos(argumentos.n, argumentos.semente)
    caminho = salvar_csv(exemplos, argumentos.saida)
    contagem: Dict[str, int] = {}
    for _, rotulo in exemplos:
        contagem[rotulo] = contagem.get(rotulo, 0) + 1
    print(f"Arquivo gerado: {caminho}")
    print(f"Total de exemplos: {len(exemplos)}")
    for rotulo in sorted(contagem):
        print(f"  {rotulo}: {contagem[rotulo]}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
