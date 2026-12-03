"""
Odometria visual simples: compara SVD (simples e com duplo processamento) e ORB
em várias janelas (recortes) de um vídeo.

Como usar:
    1. Ajuste o bloco CONFIGURAÇÃO abaixo (janelas, métodos, trecho).
    2. python odometria_simples.py video/A1-1.MP4     (sem argumento usa VIDEO)
    3. Veja a pasta resultados/<nome_do_video>/:
         - <janela>_<metodo>.csv : deslocamento de cada quadro
         - resumo.csv            : uma linha por (janela, método)
         - graficos.png          : deslocamento por quadro e posição acumulada

Convenção: dx > 0 = o conteúdo da imagem andou para a direita; dy > 0 = para baixo.
Deslocamentos sempre em pixels do vídeo ORIGINAL (mesmo usando ESCALA < 1).

Os métodos reproduzem a biblioteca do grupo (github.com/odometriavisual/visual-odometer):
SVD e duplo processamento do branch main, ORB do branch dev.
"""
import os
import sys
import time

import cv2
import matplotlib.pyplot as plt
import numpy as np
from scipy.sparse.linalg import svds

# ============================ CONFIGURAÇÃO ============================
VIDEO = sys.argv[1] if len(sys.argv) > 1 else "video/A12-2.MP4"
PASTA_SAIDA = os.path.join("resultados", os.path.splitext(os.path.basename(VIDEO))[0])

QUADRO_INICIAL = 0
QUADRO_FINAL = None  # None = até o fim do vídeo
PASSO = 1            # compara o quadro i com o quadro i + PASSO
ESCALA = 0.5         # reduz a imagem antes de processar (1 = tamanho original; menor = mais rápido)

# Janelas a testar: nome -> (y_inicial, y_final, x_inicial, x_final), em pixels do vídeo original.
# Para desenhar uma janela nova com o mouse: python escolher_janela.py
JANELAS = {
    "quadro_inteiro": (0, 1080, 0, 1920),
    "tubo":           (360, 850, 0, 1920),  # a da janela.jpg (parede a parede)
    "tubo_interno":   (440, 820, 0, 1920),  # sem as linhas das paredes
    "interface":      (560, 760, 0, 1920),  # faixa da interface líquido/gás
}

METODOS = ["svd", "svd_duplo", "orb"]

# SVD (valores padrão da biblioteca)
SVD_FATOR_PASSA_BAIXA = 0.6  # fração das frequências mantidas (0 a 1)
SVD_MEIA_JANELA_FASE = 50    # amostras de fase usadas na reta, para cada lado do centro

# ORB (parâmetros do branch dev da biblioteca, ajustados pelo grupo)
ORB_PARAMETROS = dict(
    nfeatures=200,       # máximo de pontos detectados por imagem
    scaleFactor=2,       # razão entre níveis da pirâmide de escalas
    nlevels=8,           # número de níveis da pirâmide
    edgeThreshold=11,    # margem da borda onde não se detectam pontos
    patchSize=25,        # tamanho do recorte usado no descritor
    fastThreshold=11,    # limiar do detector FAST (menor = mais pontos)
)
ORB_LIMIAR_RANSAC = 3.0  # px: distância máxima para um par contar como "aceito"
ORB_MIN_ACEITOS = 0.1    # fração mínima de pares aceitos; abaixo disso o quadro é descartado (0 = nunca descarta).
                         # Cuidado: valores altos guardam só quadros "fáceis" (mais lentos) e puxam a média para baixo.
# =====================================================================


# ------------------------------- SVD ---------------------------------
def espectro(img):
    """Janela de Hann (cosseno levantado) -> FFT -> mantém só as frequências baixas (quadrado central)."""
    h, w = img.shape
    img = img * np.outer(np.hanning(h), np.hanning(w))
    F = np.fft.fftshift(np.fft.fft2(img))
    r = int(SVD_FATOR_PASSA_BAIXA * min(h, w) / 2)
    return F[h // 2 - r:h // 2 + r, w // 2 - r:w // 2 + r]


def inclinacao_em_pixels(fase, n_pixels):
    """Ajusta uma reta à fase (desenrolada) perto do centro; inclinação -> deslocamento em pixels."""
    fase = np.unwrap(fase)
    meio, k = len(fase) // 2, SVD_MEIA_JANELA_FASE
    i = np.arange(max(meio - k, 0), min(meio + k, len(fase)))
    inclinacao = np.polyfit(i, fase[i], 1)[0]
    return inclinacao * n_pixels / (2 * np.pi)


def svd(img0, img1):
    """Hoge (2003): a matriz de correlação de fase tem posto 1; a fase dos vetores singulares é uma reta."""
    h, w = img0.shape
    Q = espectro(img0) * np.conj(espectro(img1))
    Q /= np.abs(Q) + 1e-10
    u, s, vt = svds(Q, k=1)
    dx = inclinacao_em_pixels(np.angle(vt[0, :]), w)
    dy = inclinacao_em_pixels(np.angle(u[:, 0]), h)
    return dx, dy


def sobreposicao(img0, img1, dx, dy):
    """Recorta as duas imagens deixando só a parte em comum, dado um deslocamento inteiro (dx, dy)."""
    h, w = img0.shape
    a = img0[max(0, -dy):h - max(0, dy), max(0, -dx):w - max(0, dx)]
    b = img1[max(0, dy):h - max(0, -dy), max(0, dx):w - max(0, -dx)]
    return a, b


def svd_duplo(img0, img1):
    """1ª passada estima o deslocamento; recorta a parte em comum; 2ª passada estima o resto."""
    dx, dy = svd(img0, img1)
    dx_int, dy_int = int(round(dx)), int(round(dy))
    a, b = sobreposicao(img0, img1, dx_int, dy_int)
    if min(a.shape) < 32:  # sobrou pouca imagem: fica com a 1ª passada
        return dx, dy
    resto_x, resto_y = svd(a, b)
    return dx_int + resto_x, dy_int + resto_y


# ------------------------------- ORB ---------------------------------
orb_detector = cv2.ORB_create(**ORB_PARAMETROS)
orb_casador = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=True)


def orb(img0, img1):
    """
    Detecta pontos nas duas imagens, casa os pares e acha a translação que mais pares concordam (RANSAC).
    Se a fração de pares aceitos for menor que ORB_MIN_ACEITOS, o quadro é descartado (devolve NaN).
    """
    kp0, desc0 = orb_detector.detectAndCompute(cv2.GaussianBlur(img0, (3, 3), -1), None)
    kp1, desc1 = orb_detector.detectAndCompute(cv2.GaussianBlur(img1, (3, 3), -1), None)
    if desc0 is None or desc1 is None:
        return np.nan, np.nan
    pares = orb_casador.match(desc0, desc1)
    if len(pares) < 4:
        return np.nan, np.nan
    p0 = np.float32([kp0[p.queryIdx].pt for p in pares])
    p1 = np.float32([kp1[p.trainIdx].pt for p in pares])
    T, aceitos = cv2.estimateTranslation2D(p0, p1, method=cv2.RANSAC, ransacReprojThreshold=ORB_LIMIAR_RANSAC)
    if T is None or np.mean(aceitos) < ORB_MIN_ACEITOS:
        return np.nan, np.nan
    return float(T[0]), float(T[1])


FUNCOES = {"svd": svd, "svd_duplo": svd_duplo, "orb": orb}


# --------------------------- Nota de qualidade ----------------------------
def nota_alinhamento(img0, img1, dx, dy):
    """
    Correlação (-1 a 1) entre as imagens depois de desfazer o deslocamento estimado. Maior = melhor.
    Usa o gradiente horizontal (bordas verticais): listras horizontais (paredes, interface) casam com
    qualquer dx e deixariam a nota alta mesmo com dx errado. A suavização tira o ruído de compressão.
    Só compare notas de métodos diferentes na MESMA janela (janelas diferentes têm conteúdo diferente).
    """
    if np.isnan(dx) or np.isnan(dy):
        return np.nan
    a, b = sobreposicao(img0, img1, int(round(dx)), int(round(dy)))
    if a.size < 100:
        return np.nan
    a = cv2.Sobel(cv2.GaussianBlur(a.astype(np.float32), (0, 0), 2), cv2.CV_32F, 1, 0)
    b = cv2.Sobel(cv2.GaussianBlur(b.astype(np.float32), (0, 0), 2), cv2.CV_32F, 1, 0)
    a = a - a.mean()
    b = b.astype(np.float32) - b.mean()
    return float((a * b).sum() / (np.sqrt((a * a).sum() * (b * b).sum()) + 1e-10))


# ------------------------------ Principal -------------------------------
def preparar(quadro, janela):
    y0, y1, x0, x1 = janela
    cinza = cv2.cvtColor(quadro[y0:y1, x0:x1], cv2.COLOR_BGR2GRAY)
    if ESCALA != 1:
        cinza = cv2.resize(cinza, None, fx=ESCALA, fy=ESCALA, interpolation=cv2.INTER_AREA)
    return cinza


def main():
    os.makedirs(PASTA_SAIDA, exist_ok=True)
    video = cv2.VideoCapture(VIDEO)
    fps = video.get(cv2.CAP_PROP_FPS)
    fim = QUADRO_FINAL or int(video.get(cv2.CAP_PROP_FRAME_COUNT))
    video.set(cv2.CAP_PROP_POS_FRAMES, QUADRO_INICIAL)
    print(f"{VIDEO}: {fps:.2f} fps, quadros {QUADRO_INICIAL} a {fim}")

    # linhas[(janela, metodo)] = lista de [quadro, tempo_s, dx, dy, nota, ms]
    linhas = {(j, m): [] for j in JANELAS for m in METODOS}

    ok, anterior = video.read()
    n = QUADRO_INICIAL
    while ok and n + PASSO < fim:
        for _ in range(PASSO - 1):
            video.grab()
        ok, atual = video.read()
        if not ok:
            break
        n += PASSO

        for nome_janela, janela in JANELAS.items():
            img0, img1 = preparar(anterior, janela), preparar(atual, janela)
            for metodo in METODOS:
                t = time.perf_counter()
                dx, dy = FUNCOES[metodo](img0, img1)
                ms = (time.perf_counter() - t) * 1000
                nota = nota_alinhamento(img0, img1, dx, dy)
                linhas[(nome_janela, metodo)].append([n, n / fps, dx / ESCALA, dy / ESCALA, nota, ms])

        anterior = atual
        if n % 200 == 0:
            print(f"  quadro {n}/{fim}")

    # ---- salva CSVs e resumo ----
    resumo = []
    for j in JANELAS:
        # em cada quadro, qual método teve a maior nota nesta janela?
        notas = np.array([[x[4] for x in linhas[(j, m)]] for m in METODOS])
        vencedor = np.argmax(np.nan_to_num(notas, nan=-2), axis=0)
        for i, m in enumerate(METODOS):
            d = np.array(linhas[(j, m)])
            np.savetxt(f"{PASTA_SAIDA}/{j}_{m}.csv", d, delimiter=",", fmt="%.4f",
                       header="quadro,tempo_s,dx_px,dy_px,nota,ms", comments="")
            resumo.append([j, m, np.nanmedian(d[:, 4]), np.mean(vencedor == i) * 100,
                           np.nansum(d[:, 2]), np.nansum(d[:, 3]), np.isnan(d[:, 2]).mean() * 100, d[:, 5].mean()])

    with open(f"{PASTA_SAIDA}/resumo.csv", "w") as f:
        f.write("janela,metodo,nota_mediana,pct_quadros_venceu,dx_total_px,dy_total_px,pct_falhas,ms_por_quadro\n")
        for r in resumo:
            f.write(",".join([r[0], r[1]] + [f"{v:.3f}" for v in r[2:]]) + "\n")
    print(f"\n{'janela':16s}{'metodo':11s}{'nota med':>9s}{'%venceu':>8s}{'dx total':>11s}{'dy total':>10s}{'%falha':>7s}{'ms':>7s}")
    for r in resumo:
        print(f"{r[0]:16s}{r[1]:11s}{r[2]:9.3f}{r[3]:8.1f}{r[4]:11.0f}{r[5]:10.0f}{r[6]:7.1f}{r[7]:7.1f}")

    # ---- gráficos: uma linha por janela; esquerda = dx por quadro, direita = posição acumulada ----
    fig, eixos = plt.subplots(len(JANELAS), 2, figsize=(14, 3 * len(JANELAS)), sharex=True, squeeze=False)
    for i, j in enumerate(JANELAS):
        for m in METODOS:
            d = np.array(linhas[(j, m)])
            eixos[i, 0].plot(d[:, 1], d[:, 2], lw=0.6, label=m)
            eixos[i, 1].plot(d[:, 1], np.nancumsum(d[:, 2]), lw=1, label=m)
        eixos[i, 0].set_ylabel(f"{j}\ndx (px/quadro)")
        eixos[i, 1].set_ylabel("x acumulado (px)")
        eixos[i, 0].legend(fontsize=8)
    eixos[-1, 0].set_xlabel("tempo (s)")
    eixos[-1, 1].set_xlabel("tempo (s)")
    fig.tight_layout()
    fig.savefig(f"{PASTA_SAIDA}/graficos.png", dpi=120)
    print(f"\nResultados em {PASTA_SAIDA}/")


if __name__ == "__main__":
    main()
