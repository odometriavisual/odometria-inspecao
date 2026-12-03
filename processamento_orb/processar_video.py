"""
Odometria visual com ORB (biblioteca visual-odometer, branch dev) em vídeos.

Uso:
    1. Coloque em ENTRADA (bloco CONFIGURAÇÃO) a pasta com os vídeos ou o caminho de um vídeo.
    2. python processar_video.py

Para cada vídeo são gerados, em resultados/<nome_do_video>/:
    dados.csv    uma linha por quadro (abre no Excel)
    dados.npz    os mesmos dados em numpy:  d = np.load("dados.npz"); d["dx_suave_px"]
    grafico.png  deslocamento por quadro, posição acumulada e qualidade

Colunas:
    quadro, tempo_s     número do quadro e instante no vídeo
    dx_px, dy_px        deslocamento estimado entre este quadro e o anterior (px do vídeo original)
    qualidade           fração dos pares de pontos que concordam com o deslocamento (0 a 1)
    valido              1 se qualidade >= QUALIDADE_MINIMA, 0 se o quadro foi descartado
    dx_suave_px         mediana móvel dos quadros válidos; os descartados são preenchidos por ela
    velocidade_px_s     dx_suave_px convertido para px/s
    x_acumulado_px      soma de dx_suave_px (posição ao longo do tempo)

Sinal: dx > 0 = o conteúdo andou para a direita na imagem; dy > 0 = para baixo.
"""
import glob
import os
import time

import cv2
import matplotlib.pyplot as plt
import numpy as np
import visual_odometer.displacement_estimators.orb as orb_da_biblioteca
from visual_odometer import VisualOdometer

# ============================ CONFIGURAÇÃO ============================
ENTRADA = r"videos"           # pasta com os vídeos (processa todos os .mp4) ou o caminho de um vídeo
PASTA_SAIDA = "resultados"    # cada vídeo gera uma subpasta aqui

JANELA = (360, 850, 0, 1920)  # recorte (y_inicial, y_final, x_inicial, x_final) em px do vídeo original.
                              # Para desenhar outro com o mouse: escolher_janela.py
ESCALA = 0.5                  # reduz a imagem antes de processar (1 = original; 0.5 = metade, mais rápido)
PASSO = 1                     # compara o quadro i com o i + PASSO
QUADRO_INICIAL = 0
QUADRO_FINAL = None           # None = até o fim do vídeo

QUALIDADE_MINIMA = 0.1        # abaixo disso o quadro é descartado. Valores altos guardam só os quadros
                              # "fáceis" (em geral os mais lentos) e puxam a velocidade para baixo.
SUAVIZACAO = 30               # nº de quadros da mediana móvel (30 quadros = 0,5 s a 60 fps)
ORB_PONTOS = 1000             # máximo de pontos ORB detectados por imagem

MOSTRAR_GRAFICO = True       # False para processar vários vídeos sem parar em cada gráfico
# =====================================================================

# A biblioteca cria o detector ORB com 200 pontos e parâmetros fixos (variável _orb em orb.py).
# Nestes vídeos, 1000 pontos com os parâmetros padrão do OpenCV deram resultado melhor.
# Esta linha troca o detector da biblioteca; quando ela aceitar parâmetros de ORB, a linha pode sair.
orb_da_biblioteca._orb = cv2.ORB_create(nfeatures=ORB_PONTOS)


def preparar(quadro):
    """Recorta a janela, converte para cinza e reduz."""
    y0, y1, x0, x1 = JANELA
    cinza = cv2.cvtColor(quadro[y0:y1, x0:x1], cv2.COLOR_BGR2GRAY)
    return cv2.resize(cinza, None, fx=ESCALA, fy=ESCALA, interpolation=cv2.INTER_AREA)


def mediana_movel(x, n):
    """Mediana de cada trecho de n quadros, ignorando os descartados (NaN). Trechos sem nenhum válido são
    preenchidos por interpolação entre os vizinhos."""
    meio = n // 2
    trechos = np.lib.stride_tricks.sliding_window_view(np.pad(x, (meio, n - 1 - meio), constant_values=np.nan), n)
    m = np.array([np.nanmedian(t) if np.any(~np.isnan(t)) else np.nan for t in trechos])
    ok = ~np.isnan(m)
    return np.interp(np.arange(len(m)), np.flatnonzero(ok), m[ok]) if ok.any() else np.zeros(len(m))


def processar(caminho):
    nome = os.path.splitext(os.path.basename(caminho))[0]
    pasta = os.path.join(PASTA_SAIDA, nome)
    os.makedirs(pasta, exist_ok=True)

    video = cv2.VideoCapture(caminho)
    fps = video.get(cv2.CAP_PROP_FPS)
    fim = QUADRO_FINAL or int(video.get(cv2.CAP_PROP_FRAME_COUNT))
    video.set(cv2.CAP_PROP_POS_FRAMES, QUADRO_INICIAL)
    print(f"\n{caminho}: {fps:.2f} fps, quadros {QUADRO_INICIAL} a {fim}")

    ok, quadro = video.read()
    anterior = preparar(quadro)
    odometro = VisualOdometer(anterior.shape, displacement_estimation_method="orb")

    quadros, dx, dy, qualidade = [], [], [], []
    n, t0 = QUADRO_INICIAL, time.time()
    while n + PASSO < fim:
        for _ in range(PASSO - 1):
            video.grab()
        ok, quadro = video.read()
        if not ok:
            break
        n += PASSO
        atual = preparar(quadro)

        try:
            # a biblioteca devolve (dx, dy, rotação, escala, qualidade)
            d_x, d_y, _, _, q = odometro.estimate_displacement_between(anterior, atual)
        except (cv2.error, TypeError, ValueError):  # poucos pontos: não deu para estimar
            d_x, d_y, q = np.nan, np.nan, 0.0

        quadros.append(n)
        dx.append(d_x / ESCALA)
        dy.append(d_y / ESCALA)
        qualidade.append(q)
        anterior = atual
        if n % 500 == 0:
            print(f"  quadro {n}/{fim}")

    # ---- organiza os resultados ----
    quadros = np.array(quadros)
    tempo_s = quadros / fps
    dx, dy, qualidade = np.array(dx), np.array(dy), np.array(qualidade)
    valido = (qualidade >= QUALIDADE_MINIMA) & ~np.isnan(dx)
    dx_suave = mediana_movel(np.where(valido, dx, np.nan), SUAVIZACAO)
    velocidade = dx_suave * fps / PASSO
    x_acumulado = np.cumsum(dx_suave)

    # ---- salva CSV e numpy ----
    colunas = {"quadro": quadros, "tempo_s": tempo_s, "dx_px": dx, "dy_px": dy, "qualidade": qualidade,
               "valido": valido.astype(int), "dx_suave_px": dx_suave, "velocidade_px_s": velocidade,
               "x_acumulado_px": x_acumulado}
    np.savetxt(os.path.join(pasta, "dados.csv"), np.column_stack(list(colunas.values())),
               delimiter=",", fmt="%.4f", header=",".join(colunas), comments="")
    np.savez(os.path.join(pasta, "dados.npz"), **colunas)

    # ---- gráfico ----
    fig, (g1, g2, g3) = plt.subplots(3, 1, figsize=(13, 9), sharex=True)
    g1.plot(tempo_s[~valido], dx[~valido], "x", color="lightgray", ms=3, label="descartado")
    g1.plot(tempo_s[valido], dx[valido], ".", color="tab:blue", ms=3, label="válido")
    g1.plot(tempo_s, dx_suave, color="tab:red", lw=1.5, label=f"mediana móvel ({SUAVIZACAO} quadros)")
    lim = np.nanpercentile(np.abs(dx[valido]), 99) * 1.3 if valido.any() else 100
    g1.set_ylim(-lim, lim)
    g1.set_ylabel("dx (px/quadro)")
    g1.legend(loc="upper right", fontsize=8)
    g1.set_title(f"{nome}  |  {100 * (1 - valido.mean()):.0f}% dos quadros descartados  |  "
                 f"velocidade mediana {np.median(velocidade):.0f} px/s")
    g2.plot(tempo_s, x_acumulado, color="tab:red")
    g2.set_ylabel("x acumulado (px)")
    g3.plot(tempo_s, qualidade, color="tab:gray", lw=0.6)
    g3.axhline(QUALIDADE_MINIMA, color="tab:red", ls="--", lw=1, label="qualidade mínima")
    g3.set_ylabel("qualidade")
    g3.set_xlabel("tempo (s)")
    g3.legend(loc="upper right", fontsize=8)
    fig.tight_layout()
    fig.savefig(os.path.join(pasta, "grafico.png"), dpi=120)

    print(f"  {len(quadros)} quadros em {time.time() - t0:.0f} s | {100 * (1 - valido.mean()):.0f}% descartados | "
          f"velocidade mediana {np.median(velocidade):.0f} px/s")
    print(f"  resultados em {pasta}/")
    if MOSTRAR_GRAFICO:
        plt.show()
    plt.close(fig)


if __name__ == "__main__":
    if os.path.isdir(ENTRADA):
        # no Windows *.mp4 e *.MP4 acham os mesmos arquivos; dict.fromkeys tira os repetidos
        videos = sorted(dict.fromkeys(glob.glob(os.path.join(ENTRADA, "*.mp4")) + glob.glob(os.path.join(ENTRADA, "*.MP4"))))
    else:
        videos = [ENTRADA]
    if not videos or not os.path.exists(videos[0]):
        raise SystemExit(f"Nenhum vídeo encontrado em ENTRADA = {ENTRADA!r}")
    for v in videos:
        processar(v)
