"""
Desenhe uma janela com o mouse sobre um quadro do vídeo e copie a linha impressa para JANELAS
em odometria_simples.py.

Uso: python escolher_janela.py [video] [quadro]
     Arraste o retângulo, ENTER confirma, C cancela.
"""
import sys

import cv2

video = sys.argv[1] if len(sys.argv) > 1 else "video/A12-2.MP4"
quadro = int(sys.argv[2]) if len(sys.argv) > 2 else 0

cap = cv2.VideoCapture(video)
cap.set(cv2.CAP_PROP_POS_FRAMES, quadro)
ok, img = cap.read()

reducao = 0.5  # mostra o quadro pela metade para caber na tela
x, y, w, h = cv2.selectROI("Escolha a janela (ENTER confirma)", cv2.resize(img, None, fx=reducao, fy=reducao))
cv2.destroyAllWindows()
x, y, w, h = (int(v / reducao) for v in (x, y, w, h))
print(f'    "nova_janela": ({y}, {y + h}, {x}, {x + w}),')
