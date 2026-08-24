"""Lexico de polaridade em portugues brasileiro e utilidades de tokenizacao.

Este modulo guarda os dados: o dicionario de polaridade, os modificadores
(intensificadores, redutores, negadores) e as marcas que quebram o escopo de
uma negacao. A logica que combina tudo isso vive em `sentiment_ptbr.rules`.

Convencoes adotadas aqui:

- As chaves sao escritas com acentuacao normal, porque assim sao mais faceis
  de revisar. Na carga do modulo elas sao normalizadas (minusculas e sem
  acentos) para os dicionarios usados em tempo de execucao.
- Expressoes com mais de uma palavra ("vale a pena", "deixa a desejar") sao
  aceitas: o tokenizador junta n-gramas conhecidos em um unico token com
  underscore antes de qualquer consulta.
- As polaridades vao de -1.0 a +1.0 e foram atribuidas na mao. Sao uma
  aproximacao editorial, nao uma medida experimental.
"""

from __future__ import annotations

import re
import unicodedata
from typing import Dict, FrozenSet, List, Optional

# ---------------------------------------------------------------------------
# Dicionario de polaridade
# ---------------------------------------------------------------------------

#: Termos positivos e sua forca (0.0 a 1.0).
_POSITIVOS: Dict[str, float] = {
    "bom": 0.70,
    "boa": 0.70,
    "bons": 0.65,
    "boas": 0.65,
    "ótimo": 0.90,
    "ótima": 0.90,
    "excelente": 0.95,
    "maravilhoso": 0.95,
    "maravilhosa": 0.95,
    "incrível": 0.85,
    "sensacional": 0.90,
    "espetacular": 0.90,
    "fantástico": 0.90,
    "fenomenal": 0.90,
    "perfeito": 0.95,
    "perfeita": 0.95,
    "impecável": 0.90,
    "primoroso": 0.85,
    "adorei": 0.90,
    "amei": 0.95,
    "amo": 0.90,
    "gostei": 0.70,
    "gosto": 0.60,
    "curti": 0.65,
    "recomendo": 0.80,
    "recomendaria": 0.70,
    "recomendável": 0.70,
    "indico": 0.80,
    "indicaria": 0.70,
    "aprovo": 0.60,
    "aprovado": 0.60,
    "satisfeito": 0.70,
    "satisfeita": 0.70,
    "satisfatório": 0.50,
    "feliz": 0.80,
    "felicidade": 0.80,
    "alegre": 0.75,
    "alegria": 0.75,
    "encantado": 0.85,
    "encantada": 0.85,
    "surpreendente": 0.60,
    "surpreendeu": 0.60,
    "superou": 0.70,
    "top": 0.80,
    "show": 0.70,
    "massa": 0.60,
    "bacana": 0.60,
    "legal": 0.60,
    "daora": 0.70,
    "irado": 0.70,
    "sucesso": 0.70,
    "qualidade": 0.60,
    "caprichado": 0.70,
    "caprichada": 0.70,
    "confortável": 0.60,
    "agradável": 0.65,
    "aconchegante": 0.65,
    "rápido": 0.50,
    "rápida": 0.50,
    "eficiente": 0.70,
    "eficaz": 0.65,
    "prático": 0.60,
    "prática": 0.60,
    "útil": 0.65,
    "barato": 0.50,
    "barata": 0.50,
    "acessível": 0.50,
    "justo": 0.50,
    "honesto": 0.70,
    "confiável": 0.80,
    "seguro": 0.60,
    "limpo": 0.60,
    "limpa": 0.60,
    "organizado": 0.60,
    "atencioso": 0.75,
    "atenciosa": 0.75,
    "educado": 0.65,
    "gentil": 0.75,
    "prestativo": 0.75,
    "simpático": 0.70,
    "competente": 0.75,
    "profissional": 0.55,
    "dedicado": 0.65,
    "talentoso": 0.80,
    "brilhante": 0.85,
    "genial": 0.85,
    "robusto": 0.55,
    "elogio": 0.60,
    "melhor": 0.70,
    "melhorou": 0.60,
    "resolveu": 0.60,
    "resolvido": 0.55,
    "pontual": 0.65,
    "cumpriu": 0.55,
    "agradou": 0.70,
    "delicioso": 0.85,
    "gostoso": 0.80,
    "saboroso": 0.80,
    "fresco": 0.45,
    "bonito": 0.65,
    "bonita": 0.65,
    "lindo": 0.80,
    "linda": 0.80,
    "elegante": 0.65,
    "charmoso": 0.60,
    "divertido": 0.70,
    "empolgante": 0.75,
    "emocionante": 0.70,
    "inspirador": 0.75,
    "tranquilo": 0.50,
    "generoso": 0.70,
    "arrasou": 0.85,
    "salvou": 0.60,
    "parabéns": 0.80,
    "valeu": 0.50,
    "obrigado": 0.40,
    "vale a pena": 0.85,
    "valeu a pena": 0.85,
    "de primeira": 0.85,
    "mandou bem": 0.80,
    "nota dez": 0.90,
    "funciona bem": 0.75,
    "sem defeito": 0.70,
    "acima da média": 0.70,
    "kkk": 0.35,
    ":)": 0.55,
    ":-)": 0.55,
    ":d": 0.70,
}

#: Termos negativos e sua forca (valores negativos, de -1.0 a 0.0).
_NEGATIVOS: Dict[str, float] = {
    "ruim": -0.70,
    "ruins": -0.70,
    "péssimo": -0.95,
    "péssima": -0.95,
    "horrível": -0.90,
    "horroroso": -0.90,
    "horrendo": -0.85,
    "terrível": -0.90,
    "detestei": -0.90,
    "detesto": -0.85,
    "odiei": -0.95,
    "odeio": -0.90,
    "lixo": -0.90,
    "porcaria": -0.85,
    "droga": -0.70,
    "decepção": -0.85,
    "decepcionado": -0.80,
    "decepcionante": -0.80,
    "decepcionou": -0.80,
    "frustrado": -0.75,
    "frustrante": -0.75,
    "frustração": -0.75,
    "arrependido": -0.80,
    "arrependimento": -0.75,
    "triste": -0.70,
    "tristeza": -0.70,
    "raiva": -0.80,
    "irritado": -0.75,
    "irritante": -0.75,
    "chateado": -0.65,
    "insatisfeito": -0.80,
    "insatisfação": -0.80,
    "reclamação": -0.60,
    "reclamar": -0.55,
    "problema": -0.60,
    "problemático": -0.70,
    "defeito": -0.70,
    "defeituoso": -0.80,
    "quebrado": -0.70,
    "quebrou": -0.70,
    "estragado": -0.80,
    "estragou": -0.75,
    "falha": -0.65,
    "falhou": -0.70,
    "erro": -0.60,
    "errado": -0.60,
    "atraso": -0.65,
    "atrasado": -0.65,
    "atrasou": -0.70,
    "demorado": -0.60,
    "demorou": -0.60,
    "lento": -0.60,
    "lerdo": -0.60,
    "travando": -0.65,
    "trava": -0.60,
    "bug": -0.60,
    "caro": -0.50,
    "caríssimo": -0.70,
    "abusivo": -0.80,
    "roubo": -0.85,
    "golpe": -0.90,
    "enganado": -0.85,
    "mentira": -0.80,
    "mentiroso": -0.85,
    "desonesto": -0.85,
    "descaso": -0.85,
    "descarado": -0.80,
    "grosseiro": -0.80,
    "malcriado": -0.75,
    "despreparado": -0.70,
    "incompetente": -0.85,
    "amador": -0.50,
    "desorganizado": -0.65,
    "sujo": -0.75,
    "suja": -0.75,
    "imundo": -0.85,
    "fedido": -0.80,
    "nojento": -0.85,
    "nojo": -0.85,
    "feio": -0.60,
    "desconfortável": -0.65,
    "apertado": -0.40,
    "barulhento": -0.55,
    "ridículo": -0.75,
    "vergonha": -0.80,
    "vergonhoso": -0.85,
    "lamentável": -0.85,
    "inaceitável": -0.90,
    "absurdo": -0.80,
    "revoltante": -0.85,
    "pior": -0.85,
    "piorou": -0.75,
    "fraco": -0.60,
    "fraca": -0.60,
    "medíocre": -0.70,
    "sofrível": -0.70,
    "cansativo": -0.55,
    "confuso": -0.50,
    "complicado": -0.45,
    "difícil": -0.40,
    "chato": -0.60,
    "entediante": -0.65,
    "duvidoso": -0.55,
    "preocupante": -0.60,
    "perigoso": -0.70,
    "prejuízo": -0.75,
    "danificado": -0.75,
    "cancelado": -0.50,
    "ignorado": -0.70,
    "sumiu": -0.60,
    "deixa a desejar": -0.70,
    "não presta": -0.90,
    "nada a ver": -0.70,
    "perda de tempo": -0.85,
    "dor de cabeça": -0.70,
    "sem graça": -0.55,
    "mal educado": -0.80,
    "abaixo da média": -0.70,
    ":(": -0.60,
    ":-(": -0.60,
}

#: Dicionario completo de polaridade, com acentuacao preservada nas chaves.
LEXICO_POLARIDADE: Dict[str, float] = {**_POSITIVOS, **_NEGATIVOS}

# ---------------------------------------------------------------------------
# Modificadores
# ---------------------------------------------------------------------------

#: Palavras que amplificam o termo polar seguinte (multiplicador > 1).
INTENSIFICADORES: Dict[str, float] = {
    "muito": 1.50,
    "bastante": 1.40,
    "super": 1.60,
    "hiper": 1.65,
    "mega": 1.60,
    "extremamente": 1.90,
    "absurdamente": 1.85,
    "incrivelmente": 1.75,
    "totalmente": 1.60,
    "completamente": 1.60,
    "profundamente": 1.55,
    "realmente": 1.30,
    "verdadeiramente": 1.40,
    "tão": 1.40,
    "demais": 1.50,
    "bem": 1.35,
    "puta": 1.70,
    "pra caramba": 1.70,
    "de verdade": 1.30,
    "sem duvida": 1.35,
}

#: Palavras que atenuam o termo polar seguinte (multiplicador < 1).
REDUTORES: Dict[str, float] = {
    "meio": 0.50,
    "pouco": 0.50,
    "um pouco": 0.50,
    "levemente": 0.45,
    "ligeiramente": 0.40,
    "razoavelmente": 0.60,
    "relativamente": 0.70,
    "mais ou menos": 0.40,
    "quase": 0.60,
    "apenas": 0.70,
    "só": 0.75,
    "meio que": 0.50,
}

#: Palavras que invertem a polaridade do termo seguinte.
NEGADORES: FrozenSet[str] = frozenset(
    {
        "não",
        "nao",
        "nunca",
        "jamais",
        "nem",
        "nenhum",
        "nenhuma",
        "ninguém",
        "nada",
        "sem",
        "tampouco",
        "deixou de",
        "longe de ser",
    }
)

#: Conjuncoes adversativas: encerram o escopo da negacao e deslocam o peso
#: da frase para a oracao seguinte ("o preco e alto, mas vale a pena").
ADVERSATIVAS: FrozenSet[str] = frozenset(
    {"mas", "porém", "contudo", "entretanto", "todavia", "no entanto", "só que"}
)

#: Pontuacao que encerra o escopo de uma negacao.
DELIMITADORES: FrozenSet[str] = frozenset({".", "!", "?", ";"})

#: Modificadores que vem depois do termo polar ("bom demais", "ruim pacas").
POS_INTENSIFICADORES: Dict[str, float] = {
    "demais": 1.50,
    "pra caramba": 1.70,
    "mesmo": 1.25,
    "à beça": 1.60,
    "pacas": 1.55,
    "viu": 1.10,
}


# ---------------------------------------------------------------------------
# Normalizacao e tokenizacao
# ---------------------------------------------------------------------------

_PADRAO_TOKEN = re.compile(r"[:;=]-?[()dpo]|[a-z0-9]+(?:-[a-z0-9]+)*|[.!?;]")


def normalizar_texto(texto: str) -> str:
    """Passa o texto para minusculas e remove acentos.

    A remocao de acentos e proposital: em avaliacoes reais de usuarios muita
    gente escreve "otimo" e "pessimo" sem acento, e nao vale a pena manter
    duas entradas no lexico para cada palavra.
    """
    if not isinstance(texto, str):
        raise TypeError("texto deve ser uma string")
    decomposto = unicodedata.normalize("NFD", texto.lower())
    sem_acento = "".join(c for c in decomposto if unicodedata.category(c) != "Mn")
    return re.sub(r"\s+", " ", unicodedata.normalize("NFC", sem_acento)).strip()


def _normalizar_chave(chave: str) -> str:
    """Converte uma chave do lexico em sua forma interna (sem acento, com _)."""
    return normalizar_texto(chave).replace(" ", "_")


def _normalizar_dicionario(bruto: Dict[str, float]) -> Dict[str, float]:
    """Reescreve um dicionario de termos usando as chaves normalizadas."""
    return {_normalizar_chave(termo): valor for termo, valor in bruto.items()}


#: Versoes normalizadas usadas em tempo de execucao pelo motor de regras.
LEXICO_NORMALIZADO: Dict[str, float] = _normalizar_dicionario(LEXICO_POLARIDADE)
INTENSIFICADORES_NORMALIZADOS: Dict[str, float] = _normalizar_dicionario(INTENSIFICADORES)
REDUTORES_NORMALIZADOS: Dict[str, float] = _normalizar_dicionario(REDUTORES)
POS_INTENSIFICADORES_NORMALIZADOS: Dict[str, float] = _normalizar_dicionario(
    POS_INTENSIFICADORES
)
NEGADORES_NORMALIZADOS: FrozenSet[str] = frozenset(
    _normalizar_chave(termo) for termo in NEGADORES
)
ADVERSATIVAS_NORMALIZADAS: FrozenSet[str] = frozenset(
    _normalizar_chave(termo) for termo in ADVERSATIVAS
)


def _construir_expressoes_compostas() -> Dict[int, FrozenSet[str]]:
    """Agrupa por tamanho todas as expressoes de mais de uma palavra.

    O tokenizador usa esse mapa para juntar n-gramas conhecidos antes de
    consultar o lexico, sempre preferindo a maior correspondencia.
    """
    compostas: Dict[int, set] = {}
    fontes = (
        LEXICO_NORMALIZADO,
        INTENSIFICADORES_NORMALIZADOS,
        REDUTORES_NORMALIZADOS,
        POS_INTENSIFICADORES_NORMALIZADOS,
        {termo: 0.0 for termo in NEGADORES_NORMALIZADOS},
        {termo: 0.0 for termo in ADVERSATIVAS_NORMALIZADAS},
    )
    for fonte in fontes:
        for termo in fonte:
            partes = termo.split("_")
            if len(partes) > 1:
                compostas.setdefault(len(partes), set()).add(termo)
    return {tamanho: frozenset(termos) for tamanho, termos in compostas.items()}


_EXPRESSOES_COMPOSTAS: Dict[int, FrozenSet[str]] = _construir_expressoes_compostas()
_MAIOR_EXPRESSAO: int = max(_EXPRESSOES_COMPOSTAS, default=1)


def tokenizar(texto: str) -> List[str]:
    """Divide o texto em tokens normalizados, juntando expressoes conhecidas.

    Pontuacao forte ('.', '!', '?', ';') vira token proprio, porque delimita
    o escopo das regras de negacao. Emoticons simples como ':)' e ':(' sao
    preservados como tokens.

    >>> tokenizar("Nao vale a pena!")
    ['nao', 'vale_a_pena', '!']
    """
    brutos = _PADRAO_TOKEN.findall(normalizar_texto(texto))
    tokens: List[str] = []
    i = 0
    total = len(brutos)
    while i < total:
        casou = False
        maior = min(_MAIOR_EXPRESSAO, total - i)
        for tamanho in range(maior, 1, -1):
            candidato = "_".join(brutos[i : i + tamanho])
            if candidato in _EXPRESSOES_COMPOSTAS.get(tamanho, frozenset()):
                tokens.append(candidato)
                i += tamanho
                casou = True
                break
        if not casou:
            tokens.append(brutos[i])
            i += 1
    return tokens


def polaridade_do_termo(termo: str) -> Optional[float]:
    """Devolve a polaridade de um termo do lexico, ou None se ele nao existir.

    Aceita o termo com ou sem acento e com espacos ou underscore.

    >>> polaridade_do_termo("ótimo")
    0.9
    >>> polaridade_do_termo("vale a pena")
    0.85
    >>> polaridade_do_termo("mesa") is None
    True
    """
    return LEXICO_NORMALIZADO.get(_normalizar_chave(termo))


def tamanho_do_lexico() -> Dict[str, int]:
    """Resume quantos termos existem em cada parte do lexico."""
    positivos = sum(1 for valor in LEXICO_NORMALIZADO.values() if valor > 0)
    negativos = sum(1 for valor in LEXICO_NORMALIZADO.values() if valor < 0)
    return {
        "total": len(LEXICO_NORMALIZADO),
        "positivos": positivos,
        "negativos": negativos,
        "intensificadores": len(INTENSIFICADORES_NORMALIZADOS),
        "redutores": len(REDUTORES_NORMALIZADOS),
        "negadores": len(NEGADORES_NORMALIZADOS),
    }
