"""Analise de sentimento em portugues brasileiro com duas abordagens.

O pacote expoe duas estrategias comparaveis para o mesmo problema:

- Abordagem lexical (`AnalisadorLexico`): dicionario de polaridade embutido
  no repositorio, com tratamento explicito de negacao, intensificadores e
  redutores. Nao precisa de treino e e totalmente interpretavel.
- Abordagem estatistica (`ClassificadorML`): TF-IDF + regressao logistica
  treinados sobre um conjunto de exemplos rotulado.

O modulo `cli` reune as duas em uma interface de linha de comando, incluindo
o subcomando `compare`, que roda ambas no mesmo texto e evidencia divergencias.
"""

from sentiment_ptbr.lexicon import (
    INTENSIFICADORES,
    LEXICO_POLARIDADE,
    NEGADORES,
    REDUTORES,
    normalizar_texto,
    polaridade_do_termo,
    tokenizar,
)
from sentiment_ptbr.rules import (
    AnalisadorLexico,
    Contribuicao,
    ResultadoLexico,
    analisar_texto,
)

__all__ = [
    "AnalisadorLexico",
    "Contribuicao",
    "INTENSIFICADORES",
    "LEXICO_POLARIDADE",
    "NEGADORES",
    "REDUTORES",
    "ResultadoLexico",
    "analisar_texto",
    "normalizar_texto",
    "polaridade_do_termo",
    "tokenizar",
]

__version__ = "0.1.0"
