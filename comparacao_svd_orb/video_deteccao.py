"""
Gera um vídeo para conferir a detecção a olho.

Em cada quadro (dentro da janela escolhida):
  - linhas verdes : pares de pontos ORB aceitos pelo RANSAC (do quadro anterior -> atual)
  - linhas vermelhas: pares ORB rejeitados
  - seta amarela  : deslocamento estimado pelo ORB
  - seta azul     : deslocamento estimado pelo SVD duplo
As setas saem do centro da janela e têm o tamanho real do deslocamento (em px do vídeo original).

Uso: python video_deteccao.py video/A1-1.MP4   (ajuste o bloco abaixo; sem argumento usa o VIDEO de odometria_simples.py)
"""
import os

import cv2
import numpy as np

import odometria_simples as od  # reaproveita os métodos e as configurações de lá

# ============================ CONFIGURAÇÃO ============================
JANELA = "tubo"           # um dos nomes de od.JANELAS
QUADRO_INICIAL = 3600
QUADRO_FINAL = 3900
FPS_SAIDA = 10            # mais baixo que o original (60) para dar tempo de ver
SAIDA = os.path.join(od.PASTA_SAIDA, f"deteccao_{JANELA}.mp4")
# =====================================================================


def orb_com_pares(img0, img1):
    """Igual a od.orb, mas devolve também os pares e quais foram aceitos (para desenhar)."""
    kp0, d0 = od.orb_detector.detectAndCompute(cv2.GaussianBlur(img0, (3, 3), -1), None)
    kp1, d1 = od.orb_detector.detectAndCompute(cv2.GaussianBlur(img1, (3, 3), -1), None)
    if d0 is None or d1 is None:
        return np.nan, np.nan, [], [], []
    pares = od.orb_casador.match(d0, d1)
    if len(pares) < 4:
        return np.nan, np.nan, [], [], []
    p0 = np.float32([kp0[p.queryIdx].pt for p in pares])
    p1 = np.float32([kp1[p.trainIdx].pt for p in pares])
    T, aceitos = cv2.estimateTranslation2D(p0, p1, method=cv2.RANSAC, ransacReprojThreshold=od.ORB_LIMIAR_RANSAC)
    if T is None:
        return np.nan, np.nan, p0, p1, np.zeros(len(p0), bool)
    return float(T[0]), float(T[1]), p0, p1, aceitos.ravel().astype(bool)


def seta(tela, painel, dx, dy, cor, texto, y_texto):
    """Seta na imagem (saindo do centro) e texto no painel de cima."""
    if not np.isnan(dx):
        centro = (tela.shape[1] // 2, tela.shape[0] // 2)
        cv2.arrowedLine(tela, centro, (int(centro[0] + dx), int(centro[1] + dy)), cor, 4, tipLength=0.05)
    cv2.putText(painel, texto, (15, y_texto), cv2.FONT_HERSHEY_SIMPLEX, 0.9, cor, 2)


def main():
    os.makedirs(od.PASTA_SAIDA, exist_ok=True)
    y0, y1, x0, x1 = od.JANELAS[JANELA]
    video = cv2.VideoCapture(od.VIDEO)
    video.set(cv2.CAP_PROP_POS_FRAMES, QUADRO_INICIAL)
    saida = cv2.VideoWriter(SAIDA, cv2.VideoWriter_fourcc(*"mp4v"), FPS_SAIDA, (x1 - x0, y1 - y0 + 100))

    ok, anterior = video.read()
    n = QUADRO_INICIAL
    while ok and n < QUADRO_FINAL:
        ok, atual = video.read()
        if not ok:
            break
        n += 1
        img0, img1 = od.preparar(anterior, od.JANELAS[JANELA]), od.preparar(atual, od.JANELAS[JANELA])

        dx_orb, dy_orb, p0, p1, aceitos = orb_com_pares(img0, img1)
        dx_svd, dy_svd = od.svd_duplo(img0, img1)

        # desenha sobre o quadro atual, em tamanho original
        tela = atual[y0:y1, x0:x1].copy()
        for a, b, ok_par in zip(p0, p1, aceitos):
            a, b = tuple((a / od.ESCALA).astype(int)), tuple((b / od.ESCALA).astype(int))
            cv2.line(tela, a, b, (0, 200, 0) if ok_par else (0, 0, 255), 1)
            cv2.circle(tela, b, 3, (0, 200, 0) if ok_par else (0, 0, 255), -1)

        painel = np.zeros((100, tela.shape[1], 3), np.uint8)
        seta(tela, painel, dx_orb / od.ESCALA, dy_orb / od.ESCALA, (0, 255, 255),
             f"ORB:       dx={dx_orb / od.ESCALA:7.1f}  dy={dy_orb / od.ESCALA:6.1f} px  "
             f"({int(np.sum(aceitos))}/{len(p0)} pares aceitos)", 35)
        seta(tela, painel, dx_svd / od.ESCALA, dy_svd / od.ESCALA, (255, 150, 0),
             f"SVD duplo: dx={dx_svd / od.ESCALA:7.1f}  dy={dy_svd / od.ESCALA:6.1f} px", 75)
        cv2.putText(painel, f"quadro {n}", (tela.shape[1] - 220, 35), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (255, 255, 255), 2)
        saida.write(np.vstack([painel, tela]))

        anterior = atual
        if n % 50 == 0:
            print(f"  quadro {n}/{QUADRO_FINAL}")

    saida.release()
    print(f"Vídeo salvo em {SAIDA}")


if __name__ == "__main__":
    main()
