# Comparação SVD × ORB (odometria visual em vídeo)

Dois arquivos:

| arquivo | o que faz |
|---|---|
| `odometria_simples.py` | Lê o vídeo, estima o deslocamento entre quadros com cada método em cada janela, salva CSVs, um resumo e gráficos. |
| `escolher_janela.py` | Abre um quadro; você desenha um retângulo com o mouse e ele imprime a linha para colar em `JANELAS`. |

## Rodar

```
pip install opencv-python numpy scipy matplotlib
python odometria_simples.py
```

Tudo que se ajusta fica no bloco `CONFIGURAÇÃO`, no topo do script:

- `VIDEO`, `QUADRO_INICIAL`, `QUADRO_FINAL`: qual vídeo e qual trecho processar.
- `PASSO`: compara o quadro *i* com o *i + PASSO*.
- `ESCALA`: reduz a imagem antes de processar (0.5 = metade, ~4× mais rápido). Os resultados continuam em pixels do vídeo original.
- `JANELAS`: recortes a testar, no formato `(y_ini, y_fim, x_ini, x_fim)`. Para processar em lote, deixe só a janela escolhida.
- `METODOS`: `"svd"`, `"svd_duplo"`, `"orb"`. Para processar em lote, deixe só o método escolhido.

## Como cada método funciona

**SVD (Hoge, 2003).** Aplica uma janela de Hann em cada imagem, faz a FFT e fica só com as frequências baixas. Em seguida calcula a correlação de fase normalizada `Q = F0·conj(F1)/|…|`. Para uma translação pura, `Q` tem posto 1 e a fase dos seus vetores singulares é uma reta. A inclinação da reta dá o deslocamento: o vetor de colunas dá `dx` e o de linhas dá `dy`.

**SVD duplo.** É o SVD rodado duas vezes. A 1ª passada dá o deslocamento aproximado. O script recorta as duas imagens deixando só a parte em comum e roda o SVD de novo nos recortes, o que corrige o resíduo. Isso equivale a `reprocess_displacement=True` na biblioteca `visual-odometer`.

**ORB.** Desfoca levemente as duas imagens, detecta pontos característicos e casa os pares pelo descritor. Depois o RANSAC escolhe a translação com a qual mais pares concordam. Os parâmetros (`ORB_PARAMETROS`) são os do branch `dev` da biblioteca. Se a fração de pares aceitos pelo RANSAC ficar abaixo de `ORB_MIN_ACEITOS`, o quadro é descartado e aparece como vazio (NaN) no CSV. Limites altos deixam só os quadros "fáceis", em geral os mais lentos, e puxam a velocidade média para baixo.

**Nota (coluna `nota`).** É a correlação entre os dois quadros depois de desfazer o deslocamento estimado, calculada sobre o gradiente horizontal. Quanto maior, melhor. Só compare notas **dentro da mesma janela**. `%venceu` diz em quantos quadros cada método teve a maior nota naquela janela.

## Saídas (`resultados/`)

- `<janela>_<metodo>.csv`: `quadro, tempo_s, dx_px, dy_px, nota, ms`.
- `resumo.csv`: uma linha por combinação de janela e método.
- `graficos.png`: deslocamento por quadro (esquerda) e posição acumulada (direita).

Convenção de sinal: `dx > 0` quer dizer que o conteúdo andou para a direita; `dy > 0`, para baixo.
