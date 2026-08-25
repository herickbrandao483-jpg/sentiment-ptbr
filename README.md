# sentiment-ptbr

Análise de sentimento em português brasileiro por **duas abordagens comparáveis**: um léxico de polaridade com regras de negação escritas à mão e um classificador TF-IDF + regressão logística. As duas expõem a mesma interface, e o comando `compare` roda ambas no mesmo texto para mostrar onde elas discordam.

A graça não está em nenhuma das duas isoladamente, e sim no contraste. Um léxico ingênuo erra feio em português: "não gostei" contém a palavra "gostei" e vira elogio. Um modelo estatístico treinado em pouco dado aprende atalhos: qualquer frase com "não" vira negativa. Ver as duas lado a lado deixa esses defeitos visíveis em vez de escondidos atrás de uma acurácia.

Roda inteiramente offline, sem chave de API e sem download de modelo.

## O que tem aqui

| Arquivo | O que faz |
| --- | --- |
| `sentiment_ptbr/lexicon.py` | Dicionário de polaridade com 248 termos (128 positivos, 120 negativos), intensificadores, redutores, negadores e o tokenizador que junta expressões como "vale a pena" |
| `sentiment_ptbr/rules.py` | Motor que aplica negação, intensificação, escopo por pontuação e peso por oração adversativa |
| `sentiment_ptbr/ml.py` | Pipeline TF-IDF + regressão logística, com treino, avaliação, salvamento e carga |
| `sentiment_ptbr/cli.py` | CLI com os subcomandos `lexico`, `treinar`, `ml`, `compare` e `info` |
| `scripts/make_sample_data.py` | Gera o dataset sintético (873 exemplos nas três classes) |
| `data/amostra_sentimentos.csv` | Dataset já gerado e versionado |
| `tests/test_sentiment.py` | 63 testes (62 passam, 1 é um `xfail` que documenta uma limitação), a maioria sobre negação e intensificadores |

## Instalação

```bash
git clone <url-do-repositorio>
cd sentiment-ptbr
python3 -m pip install -r requirements.txt
```

A abordagem lexical funciona só com a biblioteca padrão; as dependências existem para a parte de machine learning e para os testes.

## Exemplo de uso

Todas as saídas abaixo foram copiadas de execuções reais. A CLI imprime sem acentuação de propósito, porque é a parte que costuma rodar em terminal de servidor com codificação imprevisível.

### Análise lexical

```console
$ python3 -m sentiment_ptbr.cli lexico "Não gostei do produto, mas o atendimento foi muito bom"
Texto:  Não gostei do produto, mas o atendimento foi muito bom
Rotulo: positivo
Escore: +0.5487 (bruto +1.3125)
Termos encontrados:
  - gostei (+0.70) | negado | oracao x0.50 -> -0.262
  - bom (+0.70) | x1.50 | oracao x1.50 -> +1.575
```

Cada linha mostra o que entrou na conta: `gostei` foi negado pelo "não" e ficou negativo, `bom` foi amplificado pelo "muito", e a oração depois do "mas" pesou mais.

### Treino do modelo

```console
$ python3 scripts/make_sample_data.py
Arquivo gerado: data/amostra_sentimentos.csv
Total de exemplos: 873
  negativo: 300
  neutro: 273
  positivo: 300

$ python3 -m sentiment_ptbr.cli treinar

Treino concluido
--------------------------------------------------------------
Exemplos de treino: 654
Exemplos de teste:  219
Acuracia (treino):  1.0000
Acuracia (teste):   0.9863

Relatorio por classe:
              precision    recall  f1-score   support

    negativo       0.96      1.00      0.98        75
      neutro       1.00      1.00      1.00        69
    positivo       1.00      0.96      0.98        75

    accuracy                           0.99       219
   macro avg       0.99      0.99      0.99       219
weighted avg       0.99      0.99      0.99       219

Matriz de confusao (linhas = verdadeiro, colunas = previsto):
            negativo     neutro   positivo
 negativo         75          0          0
   neutro          0         69          0
 positivo          3          0         72

Termos de maior peso por classe
--------------------------------------------------------------
  negativo: nao, horrivel, pessimo, ruim, inaceitavel, terrivel, sofrivel, decepcionante
  neutro: de, na, do, no, pelo, da, em, mes de
  positivo: impecavel, gostei, excelente, confiavel, sensacional, perfeito, caprichado, maravilhoso

Modelo salvo em: models/modelo_tfidf_lr.joblib
Lembrete: o dataset e sintetico. Esta acuracia mede aprendizado dos
moldes do gerador, nao desempenho em avaliacoes reais.
```

**Esses 98,6% não significam nada sobre dados reais.** O dataset é sintético, montado por combinação de moldes; o modelo só precisou aprender os moldes do gerador. Em avaliações escritas por pessoas de verdade — com gíria, ironia, erro de digitação e assunto fora do vocabulário — o número seria bem menor. O dataset existe para o pipeline ser executável de ponta a ponta sem download, não para medir qualidade.

Repare também no que o modelo elegeu como termo mais informativo da classe negativa: `nao`. É o atalho que o próximo exemplo cobra caro.

### Comparação entre as duas abordagens

```console
$ python3 -m sentiment_ptbr.cli compare "O filme não é nada ruim"
Texto: O filme não é nada ruim

Abordagem lexical (regras)
--------------------------------------------------------------
Texto:  O filme não é nada ruim
Rotulo: positivo
Escore: +0.2539 (bruto +0.5250)
Termos encontrados:
  - ruim (-0.70) | negado -> +0.525

Abordagem ML (TF-IDF + regressao logistica)
--------------------------------------------------------------
Rotulo: negativo
Probabilidades: negativo=0.934  neutro=0.034  positivo=0.033

Veredito
--------------------------------------------------------------
DIVERGENCIA: lexico disse 'positivo' e ML disse 'negativo'.
Vale olhar os termos listados acima: divergencia costuma indicar
vocabulario fora do dataset de treino ou frase ambigua.
```

Aqui o léxico acerta e o modelo erra com 93% de confiança: "não é nada ruim" é elogio, mas o modelo aprendeu que "não" indica reclamação.

A divergência também acontece na direção contrária:

```console
$ python3 -m sentiment_ptbr.cli compare "Nunca mais compro nessa loja"
Texto: Nunca mais compro nessa loja

Abordagem lexical (regras)
--------------------------------------------------------------
Texto:  Nunca mais compro nessa loja
Rotulo: neutro
Escore: +0.0000 (bruto +0.0000)
Termos encontrados: nenhum termo do lexico apareceu

Abordagem ML (TF-IDF + regressao logistica)
--------------------------------------------------------------
Rotulo: negativo
Probabilidades: negativo=0.888  positivo=0.071  neutro=0.041

Veredito
--------------------------------------------------------------
DIVERGENCIA: lexico disse 'neutro' e ML disse 'negativo'.
Vale olhar os termos listados acima: divergencia costuma indicar
vocabulario fora do dataset de treino ou frase ambigua.
```

Agora é o léxico que falha: a frase não tem nenhuma palavra de polaridade, só uma construção idiomática, e o dicionário não tem o que somar. O modelo, que viu "nunca mais compro aqui" no treino, acerta. Nenhuma das duas abordagens domina a outra — é por isso que o repositório mantém as duas.

## Decisões que valem explicação

### Negação, que é o motivo de existir o `rules.py`

Um léxico puro soma a polaridade das palavras encontradas. Em português isso quebra imediatamente, porque a negação e os modificadores ficam **fora** da palavra que carrega o sentimento. Rodando o léxico sem nenhuma regra contra o léxico com regras:

| Texto | Léxico ingênuo | Com as regras | Rótulo final |
| --- | --- | --- | --- |
| "Não gostei do produto" | +0,70 | **-0,52** | negativo |
| "muito bom" | +0,70 | **+1,05** | positivo |
| "bom" | +0,70 | +0,70 | positivo |
| "meio bom" | +0,70 | **+0,35** | positivo |

As quatro frases dão exatamente a mesma nota sem as regras, e uma delas é uma reclamação. O motor faz o seguinte, para cada termo de polaridade encontrado:

1. **Olha os três tokens anteriores.** Se houver um negador ("não", "nunca", "jamais", "nem", "sem"), o sinal inverte e a intensidade cai para 75%. Essa atenuação é proposital: "não é bom" é mais brando do que "é ruim", e a nota registra isso.
2. **Aplica intensificadores e redutores**, antes ("muito bom") ou logo depois do termo ("bom demais").
3. **Fecha o escopo** em pontuação forte, conjunção adversativa ou em outro termo polar, para uma negação não contaminar a frase inteira.
4. **Pesa as orações** separadas por "mas", "porém", "contudo": a oração seguinte vale 1,5 e a anterior vale 0,5, que é como "é caro, mas vale a pena" é lido.

### Concordância negativa, e não dupla negação

Este foi o detalhe que mudou uma decisão de projeto no meio do caminho. A implementação original alternava o sinal a cada negador encontrado, do jeito que a lógica formal manda. Com isso, "não é **nada** ruim" era classificado como negativo — dois negadores, dois giros, volta ao original.

Só que o português brasileiro usa concordância negativa: o "nada" **reforça** o "não" em vez de cancelá-lo, e a frase é um elogio. A regra atual é a linguística, não a lógica: qualquer quantidade de negadores na mesma janela vale por uma única negação. É a diferença entre `positivo` e `negativo` na saída do `compare` mostrada acima.

### Limitação conhecida, e assumida

A janela fixa de três tokens não distingue a que palavra a negação pertence. Em "nunca vi nada tão ruim", a negação incide sobre o verbo ("vi"), não sobre o adjetivo, e a frase continua sendo uma reclamação — mas o motor inverte "ruim" e responde `positivo`. Resolver isso exige análise sintática, o que sairia do escopo de um léxico com regras.

Essa limitação está marcada na suíte com `pytest.mark.xfail(strict=True)`: o teste declara o resultado correto, é contabilizado como falha esperada, e avisa automaticamente se alguém consertar o comportamento. É o `1 xfailed` da saída abaixo.

### Escolhas do lado do ML

- **Bigramas ligados** (`ngram_range=(1, 2)`). Sem eles "não gostei" vira "não" + "gostei" e o modelo perde justamente o caso difícil.
- **Sem lista de stopwords.** As listas prontas de português removem "não" e "nem", que são as palavras mais informativas deste problema.
- **Gerador com gramática correta.** O `make_sample_data.py` cuida de concordância de gênero ("a entrega é ótima", não "ótimo") e de regência ("odiei o produto", não "odiei do produto"). Texto agramatical no treino ensina o modelo a associar erro de gramática à classe, que não é o que se quer medir.

## Testes

```console
$ python3 -m pytest tests/ -q
.........................................x.....................          [100%]
62 passed, 1 xfailed in 2.38s
```

A suíte cobre, em ordem de peso: negação (inversão, atenuação, concordância negativa, escopo por pontuação, escopo por adversativa, tamanho da janela), intensificadores e redutores (antes e depois do termo, combinados com negação), tokenização de expressões compostas, validação do dataset, contrato do classificador de ML (treina, prevê, salva, recarrega) e um teste de ponta a ponta que treina um modelo e roda o `compare`.

Os testes de ML checam contrato, não acurácia. Cravar um limiar de acurácia sobre dados sintéticos daria uma falsa sensação de qualidade.

## Status de verificação

✅ **Executado e conferido nesta máquina** (Python 3.11.15, scikit-learn 1.8.0, pandas 3.0.2, numpy 2.4.4):

- `python3 -m pytest tests/ -q` — 62 passaram, 1 xfailed
- `python3 -m pytest --doctest-modules sentiment_ptbr/ scripts/ -q` — 5 doctests passaram
- Dataset regerado do zero e conferido byte a byte: o gerador é reproduzível para a mesma semente
- `python3 scripts/make_sample_data.py` — dataset com 873 exemplos gerado
- `python3 -m sentiment_ptbr.cli treinar` — modelo treinado e salvo
- `python3 -m sentiment_ptbr.cli lexico`, `ml`, `compare` e `info` — todos rodados de ponta a ponta
- Todas as saídas deste README foram copiadas de execuções reais, sem edição

⚠️ **Não executado / fora de escopo:**

- Nunca foi avaliado em dataset real de sentimento em português. Nenhum número aqui é estimativa de desempenho em produção.
- Sem comparação com bibliotecas consagradas (LeIA, VADER adaptado, modelos do HuggingFace) — o ambiente de desenvolvimento estava offline.
- Testado apenas em Linux com Python 3.11. Outras versões e sistemas devem funcionar, mas não foram verificados.
- O léxico foi escrito à mão e nunca foi validado contra julgamento humano; as polaridades são uma aproximação editorial.
- Sem empacotamento (`pyproject.toml`), sem publicação em PyPI e sem CI configurado.

## Licença

[MIT](LICENSE).
