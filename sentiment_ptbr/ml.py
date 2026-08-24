"""Abordagem estatistica: TF-IDF + regressao logistica.

Enquanto o modulo `rules` decide por regras escritas a mao, aqui a decisao vem
dos dados. O pipeline e deliberadamente simples e sem dependencia de rede:
vetorizacao TF-IDF de palavras (unigramas e bigramas) seguida de uma regressao
logistica multinomial.

Duas escolhas do vetorizador merecem nota:

- `ngram_range=(1, 2)`: sem bigramas o modelo perde "nao gostei" e "nao
  recomendo", que sao exatamente os casos em que a analise ingenua erra.
- `strip_accents="unicode"`: usuario brasileiro escreve "otimo" e "ótimo" na
  mesma frase, e nao ha motivo para tratar como palavras diferentes.

Nao existe lista de stopwords: "nao" e "nem" sao as palavras mais
informativas do problema e seriam justamente as descartadas.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

import joblib
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline

#: Local padrao do dataset gerado por scripts/make_sample_data.py.
CAMINHO_DADOS_PADRAO = Path("data/amostra_sentimentos.csv")

#: Local padrao do modelo treinado (ignorado pelo git, e um artefato).
CAMINHO_MODELO_PADRAO = Path("models/modelo_tfidf_lr.joblib")

ROTULOS_VALIDOS = ("positivo", "negativo", "neutro")


@dataclass(frozen=True)
class RelatorioTreino:
    """Numeros de um treino, para serem impressos ou registrados."""

    n_treino: int
    n_teste: int
    acuracia_treino: float
    acuracia_teste: float
    relatorio_classificacao: str
    matriz_confusao: List[List[int]]
    rotulos: List[str]

    def resumo(self) -> str:
        """Monta um resumo textual do treino, pronto para o terminal."""
        linhas = [
            f"Exemplos de treino: {self.n_treino}",
            f"Exemplos de teste:  {self.n_teste}",
            f"Acuracia (treino):  {self.acuracia_treino:.4f}",
            f"Acuracia (teste):   {self.acuracia_teste:.4f}",
            "",
            "Relatorio por classe:",
            self.relatorio_classificacao.rstrip(),
            "",
            "Matriz de confusao (linhas = verdadeiro, colunas = previsto):",
            "           " + "  ".join(f"{r:>9s}" for r in self.rotulos),
        ]
        for rotulo, linha in zip(self.rotulos, self.matriz_confusao):
            linhas.append(f"{rotulo:>9s}  " + "  ".join(f"{v:>9d}" for v in linha))
        return "\n".join(linhas)


def carregar_dataset(caminho: Path = CAMINHO_DADOS_PADRAO) -> pd.DataFrame:
    """Le o CSV de exemplos e valida o formato minimo esperado.

    Espera as colunas 'texto' e 'rotulo'. Falhar aqui, com mensagem clara, e
    melhor do que deixar o erro aparecer la dentro do scikit-learn.
    """
    caminho = Path(caminho)
    if not caminho.exists():
        raise FileNotFoundError(
            f"dataset nao encontrado em '{caminho}'. "
            "Gere-o com: python3 scripts/make_sample_data.py"
        )
    dados = pd.read_csv(caminho)
    faltando = {"texto", "rotulo"} - set(dados.columns)
    if faltando:
        raise ValueError(f"colunas ausentes no dataset: {sorted(faltando)}")
    dados = dados.dropna(subset=["texto", "rotulo"])
    if dados.empty:
        raise ValueError(f"dataset '{caminho}' esta vazio")
    desconhecidos = set(dados["rotulo"]) - set(ROTULOS_VALIDOS)
    if desconhecidos:
        raise ValueError(f"rotulos desconhecidos no dataset: {sorted(desconhecidos)}")
    return dados.reset_index(drop=True)


def construir_pipeline(
    ngramas: Tuple[int, int] = (1, 2), c_regularizacao: float = 4.0
) -> Pipeline:
    """Monta o pipeline TF-IDF + regressao logistica.

    O C relativamente alto (pouca regularizacao) faz sentido em um conjunto
    pequeno e limpo como o sintetico; em dados reais e ruidosos, o valor
    deveria ser escolhido por validacao cruzada.
    """
    return Pipeline(
        steps=[
            (
                "tfidf",
                TfidfVectorizer(
                    ngram_range=ngramas,
                    strip_accents="unicode",
                    lowercase=True,
                    sublinear_tf=True,
                    min_df=1,
                ),
            ),
            (
                "clf",
                LogisticRegression(
                    C=c_regularizacao,
                    max_iter=1000,
                    class_weight="balanced",
                    random_state=42,
                ),
            ),
        ]
    )


class ClassificadorML:
    """Classificador de sentimento treinado a partir de exemplos rotulados.

    Espelha de proposito a interface do `AnalisadorLexico`: os dois expoem
    `prever(textos) -> List[str]`, o que permite compara-los sem escrever
    codigo especifico para cada abordagem.
    """

    def __init__(self, pipeline: Pipeline | None = None) -> None:
        self.pipeline = pipeline if pipeline is not None else construir_pipeline()
        self._treinado = False

    @property
    def esta_treinado(self) -> bool:
        """Informa se o modelo ja passou por `treinar`."""
        return self._treinado

    def treinar(self, textos: Sequence[str], rotulos: Sequence[str]) -> "ClassificadorML":
        """Ajusta o pipeline a partir de textos e rotulos ja separados."""
        if len(textos) != len(rotulos):
            raise ValueError("textos e rotulos precisam ter o mesmo tamanho")
        if len(set(rotulos)) < 2:
            raise ValueError("e preciso pelo menos duas classes para treinar")
        self.pipeline.fit(list(textos), list(rotulos))
        self._treinado = True
        return self

    def treinar_de_csv(
        self,
        caminho: Path = CAMINHO_DADOS_PADRAO,
        proporcao_teste: float = 0.25,
        semente: int = 42,
    ) -> RelatorioTreino:
        """Treina a partir do CSV e devolve as metricas em um holdout.

        A separacao e estratificada para que as tres classes aparecam nas
        mesmas proporcoes no treino e no teste.
        """
        dados = carregar_dataset(caminho)
        x_treino, x_teste, y_treino, y_teste = train_test_split(
            dados["texto"].tolist(),
            dados["rotulo"].tolist(),
            test_size=proporcao_teste,
            random_state=semente,
            stratify=dados["rotulo"].tolist(),
        )
        self.treinar(x_treino, y_treino)
        rotulos = sorted(set(dados["rotulo"]))
        previsto_teste = self.pipeline.predict(x_teste)
        return RelatorioTreino(
            n_treino=len(x_treino),
            n_teste=len(x_teste),
            acuracia_treino=float(
                accuracy_score(y_treino, self.pipeline.predict(x_treino))
            ),
            acuracia_teste=float(accuracy_score(y_teste, previsto_teste)),
            relatorio_classificacao=classification_report(
                y_teste, previsto_teste, labels=rotulos, zero_division=0
            ),
            matriz_confusao=confusion_matrix(
                y_teste, previsto_teste, labels=rotulos
            ).tolist(),
            rotulos=rotulos,
        )

    def _garantir_treinado(self) -> None:
        """Levanta erro claro quando o modelo ainda nao foi ajustado."""
        if not self._treinado:
            raise RuntimeError(
                "modelo ainda nao treinado. Use treinar(), treinar_de_csv() "
                "ou carregar()"
            )

    def prever(self, textos: Sequence[str]) -> List[str]:
        """Devolve o rotulo previsto para cada texto."""
        self._garantir_treinado()
        # str() explicito: o numpy devolve np.str_, que polui repr e JSON.
        return [str(rotulo) for rotulo in self.pipeline.predict(list(textos))]

    def prever_um(self, texto: str) -> Tuple[str, Dict[str, float]]:
        """Classifica um unico texto e devolve (rotulo, probabilidades).

        As probabilidades ajudam a distinguir uma decisao confiante de um
        chute, informacao que o subcomando `compare` usa ao mostrar
        divergencia entre as duas abordagens.
        """
        self._garantir_treinado()
        rotulo = str(self.pipeline.predict([texto])[0])
        probabilidades = self.pipeline.predict_proba([texto])[0]
        classes = self.pipeline.named_steps["clf"].classes_
        return rotulo, {
            str(classe): float(valor)
            for classe, valor in zip(classes, probabilidades)
        }

    def termos_mais_informativos(self, quantidade: int = 10) -> Dict[str, List[str]]:
        """Lista os termos de maior peso para cada classe.

        E o contraponto de interpretabilidade da abordagem lexical: aqui os
        "pesos" foram aprendidos, nao escritos a mao.
        """
        self._garantir_treinado()
        vetorizador = self.pipeline.named_steps["tfidf"]
        modelo = self.pipeline.named_steps["clf"]
        vocabulario = vetorizador.get_feature_names_out()
        resultado: Dict[str, List[str]] = {}
        for indice, classe in enumerate(modelo.classes_):
            pesos = modelo.coef_[indice]
            melhores = pesos.argsort()[::-1][:quantidade]
            resultado[str(classe)] = [str(vocabulario[i]) for i in melhores]
        return resultado

    def salvar(self, caminho: Path = CAMINHO_MODELO_PADRAO) -> Path:
        """Grava o pipeline treinado em disco com joblib."""
        self._garantir_treinado()
        caminho = Path(caminho)
        caminho.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(self.pipeline, caminho)
        return caminho

    @classmethod
    def carregar(cls, caminho: Path = CAMINHO_MODELO_PADRAO) -> "ClassificadorML":
        """Recupera um pipeline salvo anteriormente."""
        caminho = Path(caminho)
        if not caminho.exists():
            raise FileNotFoundError(
                f"modelo nao encontrado em '{caminho}'. "
                "Treine antes com: python3 -m sentiment_ptbr.cli treinar"
            )
        instancia = cls(pipeline=joblib.load(caminho))
        instancia._treinado = True
        return instancia
