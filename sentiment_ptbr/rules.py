"""Motor de regras da abordagem lexical: negacao, intensidade e escopo.

Um lexico sozinho erra feio em portugues. "Nao gostei" contem a palavra
"gostei" (positiva) e seria classificado como elogio; "muito bom" e "meio bom"
teriam exatamente a mesma nota. Este modulo resolve isso olhando, para cada
termo polar encontrado, a janela de tokens que vem antes dele.

Regras implementadas:

1. Negacao: um negador na janela anterior inverte o sinal do termo e reduz a
   sua intensidade (FATOR_NEGACAO). "Nao e ruim" nao e tao elogioso quanto
   "e otimo", e a atenuacao registra isso.
2. Concordancia negativa: varios negadores na mesma janela continuam valendo
   por uma unica negacao, que e como o portugues brasileiro funciona. Em
   "nao e nada ruim", o "nada" reforca o "nao" em vez de cancela-lo, e a
   frase e um elogio. Inverter o sinal duas vezes daria o resultado errado.
3. Intensificadores e redutores: multiplicam a forca do termo, antes
   ("muito bom") ou logo depois dele ("bom demais").
4. Escopo: pontuacao forte, conjuncoes adversativas e outro termo polar
   encerram a janela, evitando que uma negacao contamine a frase inteira.
5. Adversativas: em "e caro, mas vale a pena", a oracao depois do "mas"
   recebe peso maior, que e como a frase costuma ser lida.
6. Exclamacoes amplificam levemente o resultado final.

O escore bruto e a soma das contribuicoes; o escore final e comprimido para o
intervalo aberto (-1, 1), de modo que textos longos nao estourem a escala.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Dict, List, Sequence

from sentiment_ptbr.lexicon import (
    ADVERSATIVAS_NORMALIZADAS,
    DELIMITADORES,
    INTENSIFICADORES_NORMALIZADOS,
    LEXICO_NORMALIZADO,
    NEGADORES_NORMALIZADOS,
    POS_INTENSIFICADORES_NORMALIZADOS,
    REDUTORES_NORMALIZADOS,
    tokenizar,
)

#: Quantos tokens antes do termo polar sao inspecionados.
JANELA_NEGACAO_PADRAO = 3

#: Atenuacao aplicada quando a polaridade e invertida por um negador.
FATOR_NEGACAO_PADRAO = 0.75

#: Acima de +LIMIAR e positivo, abaixo de -LIMIAR e negativo, entre os dois
#: e neutro.
LIMIAR_PADRAO = 0.15

#: Pesos das oracoes separadas por conjuncao adversativa.
PESO_ANTES_ADVERSATIVA = 0.5
PESO_DEPOIS_ADVERSATIVA = 1.5

#: Ganho por ponto de exclamacao (limitado a 3 exclamacoes).
GANHO_EXCLAMACAO = 0.08
MAXIMO_EXCLAMACOES = 3

#: Constante de compressao do escore bruto para o intervalo (-1, 1).
ALFA_NORMALIZACAO = 4.0

ROTULO_POSITIVO = "positivo"
ROTULO_NEGATIVO = "negativo"
ROTULO_NEUTRO = "neutro"


@dataclass(frozen=True)
class Contribuicao:
    """Registro do que um unico termo polar somou ao escore final.

    Guardar isso e o que permite explicar a classificacao token a token, em
    vez de apenas devolver um numero.
    """

    termo: str
    posicao: int
    polaridade_base: float
    multiplicador: float
    negado: bool
    peso_oracao: float
    valor: float

    def descrever(self) -> str:
        """Explica a contribuicao em uma linha legivel."""
        partes = [f"{self.termo} ({self.polaridade_base:+.2f})"]
        if self.negado:
            partes.append("negado")
        if abs(self.multiplicador - 1.0) > 1e-9:
            partes.append(f"x{self.multiplicador:.2f}")
        if abs(self.peso_oracao - 1.0) > 1e-9:
            partes.append(f"oracao x{self.peso_oracao:.2f}")
        return f"{' | '.join(partes)} -> {self.valor:+.3f}"


@dataclass(frozen=True)
class ResultadoLexico:
    """Resultado completo da analise lexical de um texto."""

    texto: str
    rotulo: str
    escore: float
    escore_bruto: float
    tokens: List[str] = field(default_factory=list)
    contribuicoes: List[Contribuicao] = field(default_factory=list)

    @property
    def termos_encontrados(self) -> List[str]:
        """Lista os termos do lexico que apareceram no texto."""
        return [c.termo for c in self.contribuicoes]

    def como_dicionario(self) -> Dict[str, object]:
        """Converte o resultado em tipos simples, prontos para JSON."""
        return {
            "texto": self.texto,
            "rotulo": self.rotulo,
            "escore": round(self.escore, 4),
            "escore_bruto": round(self.escore_bruto, 4),
            "tokens": list(self.tokens),
            "contribuicoes": [
                {
                    "termo": c.termo,
                    "posicao": c.posicao,
                    "polaridade_base": c.polaridade_base,
                    "multiplicador": round(c.multiplicador, 4),
                    "negado": c.negado,
                    "peso_oracao": c.peso_oracao,
                    "valor": round(c.valor, 4),
                }
                for c in self.contribuicoes
            ],
        }


class AnalisadorLexico:
    """Classifica textos em positivo, negativo ou neutro usando o lexico.

    Nao precisa de treino nem de dados: o comportamento e inteiramente
    determinado pelo dicionario de `sentiment_ptbr.lexicon` e pelos
    parametros abaixo.

    Parametros:
        janela_negacao: quantos tokens antes do termo polar sao inspecionados.
        fator_negacao: atenuacao aplicada ao inverter a polaridade.
        limiar: zona morta em torno de zero considerada neutra.
    """

    def __init__(
        self,
        janela_negacao: int = JANELA_NEGACAO_PADRAO,
        fator_negacao: float = FATOR_NEGACAO_PADRAO,
        limiar: float = LIMIAR_PADRAO,
    ) -> None:
        if janela_negacao < 1:
            raise ValueError("janela_negacao deve ser >= 1")
        if not 0.0 < fator_negacao <= 1.0:
            raise ValueError("fator_negacao deve estar em (0, 1]")
        if not 0.0 <= limiar < 1.0:
            raise ValueError("limiar deve estar em [0, 1)")
        self.janela_negacao = janela_negacao
        self.fator_negacao = fator_negacao
        self.limiar = limiar

    # -- infraestrutura interna ------------------------------------------

    def _pesos_por_oracao(self, tokens: Sequence[str]) -> List[float]:
        """Da peso maior a oracao que vem depois da ultima adversativa."""
        pesos = [1.0] * len(tokens)
        posicoes = [i for i, t in enumerate(tokens) if t in ADVERSATIVAS_NORMALIZADAS]
        if not posicoes:
            return pesos
        corte = posicoes[-1]
        for i in range(len(tokens)):
            pesos[i] = (
                PESO_ANTES_ADVERSATIVA if i < corte else PESO_DEPOIS_ADVERSATIVA
            )
        return pesos

    def _analisar_janela(self, tokens: Sequence[str], indice: int) -> tuple:
        """Percorre a janela anterior a um termo polar.

        Devolve (negado, multiplicador). A varredura para em pontuacao forte,
        em conjuncao adversativa ou em outro termo polar, para que a negacao
        nao vaze para o resto da frase.

        Negadores repetidos na mesma janela nao se cancelam: em portugues
        brasileiro eles se reforcam ("nao e nada ruim" continua sendo um
        elogio), entao basta um negador para marcar a inversao.
        """
        negado = False
        multiplicador = 1.0
        passos = 0
        j = indice - 1
        while j >= 0 and passos < self.janela_negacao:
            token = tokens[j]
            if token in DELIMITADORES or token in ADVERSATIVAS_NORMALIZADAS:
                break
            if token in NEGADORES_NORMALIZADOS:
                negado = True
            elif token in INTENSIFICADORES_NORMALIZADOS:
                multiplicador *= INTENSIFICADORES_NORMALIZADOS[token]
            elif token in REDUTORES_NORMALIZADOS:
                multiplicador *= REDUTORES_NORMALIZADOS[token]
            elif token in LEXICO_NORMALIZADO:
                break
            j -= 1
            passos += 1
        return negado, multiplicador

    def _fator_exclamacao(self, tokens: Sequence[str]) -> float:
        """Amplifica o escore conforme a quantidade de exclamacoes."""
        quantidade = min(tokens.count("!"), MAXIMO_EXCLAMACOES)
        return 1.0 + GANHO_EXCLAMACAO * quantidade

    def _rotular(self, escore: float) -> str:
        """Traduz o escore numerico em um dos tres rotulos."""
        if escore > self.limiar:
            return ROTULO_POSITIVO
        if escore < -self.limiar:
            return ROTULO_NEGATIVO
        return ROTULO_NEUTRO

    @staticmethod
    def _comprimir(bruto: float) -> float:
        """Comprime o escore bruto para o intervalo aberto (-1, 1)."""
        return bruto / math.sqrt(bruto * bruto + ALFA_NORMALIZACAO)

    # -- API publica ------------------------------------------------------

    def analisar(self, texto: str) -> ResultadoLexico:
        """Analisa um texto e devolve rotulo, escore e as contribuicoes.

        >>> a = AnalisadorLexico()
        >>> a.analisar("Adorei o atendimento").rotulo
        'positivo'
        >>> a.analisar("Nao gostei do produto").rotulo
        'negativo'
        >>> a.analisar("O pedido chegou hoje").rotulo
        'neutro'
        """
        tokens = tokenizar(texto)
        pesos = self._pesos_por_oracao(tokens)
        contribuicoes: List[Contribuicao] = []

        for i, token in enumerate(tokens):
            base = LEXICO_NORMALIZADO.get(token)
            if base is None:
                continue
            negado, multiplicador = self._analisar_janela(tokens, i)
            if i + 1 < len(tokens):
                seguinte = tokens[i + 1]
                if seguinte in POS_INTENSIFICADORES_NORMALIZADOS:
                    multiplicador *= POS_INTENSIFICADORES_NORMALIZADOS[seguinte]
            valor = base * multiplicador
            if negado:
                valor = -valor * self.fator_negacao
            valor *= pesos[i]
            contribuicoes.append(
                Contribuicao(
                    termo=token,
                    posicao=i,
                    polaridade_base=base,
                    multiplicador=multiplicador,
                    negado=negado,
                    peso_oracao=pesos[i],
                    valor=valor,
                )
            )

        bruto = sum(c.valor for c in contribuicoes) * self._fator_exclamacao(tokens)
        escore = self._comprimir(bruto)
        return ResultadoLexico(
            texto=texto,
            rotulo=self._rotular(escore),
            escore=escore,
            escore_bruto=bruto,
            tokens=tokens,
            contribuicoes=contribuicoes,
        )

    def analisar_lote(self, textos: Sequence[str]) -> List[ResultadoLexico]:
        """Aplica `analisar` a uma sequencia de textos."""
        return [self.analisar(texto) for texto in textos]

    def prever(self, textos: Sequence[str]) -> List[str]:
        """Devolve apenas os rotulos, no mesmo formato do classificador de ML.

        Ter a mesma assinatura nas duas abordagens e o que permite compara-las
        sem escrever codigo especifico para cada uma.
        """
        return [resultado.rotulo for resultado in self.analisar_lote(textos)]


#: Instancia padrao reutilizada pelas funcoes de conveniencia.
_ANALISADOR_PADRAO = AnalisadorLexico()


def analisar_texto(texto: str) -> ResultadoLexico:
    """Atalho que analisa um texto com os parametros padrao.

    >>> analisar_texto("Produto muito bom").rotulo
    'positivo'
    """
    return _ANALISADOR_PADRAO.analisar(texto)
