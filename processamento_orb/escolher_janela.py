"""
Desenhe uma janela com o mouse sobre um quadro do vídeo e copie a linha impressa para JANELA
em processar_video.py.

Uso: ajuste VIDEO e QUADRO abaixo e rode  python escolher_janela.py
     Arraste o retângulo, ENTER confirma, C cancela.
"""
import cv2

VIDEO = r"videos/A1-1.MP4"  # vídeo de onde tirar o quadro
QUADRO = 0                  # número do quadro mostrado

cap = cv2.VideoCapture(VIDEO)
cap.set(cv2.CAP_PROP_POS_FRAMES, QUADRO)
ok, img = cap.read()
if not ok:
    raise SystemExit(f"Não consegui ler o quadro {QUADRO} de {VIDEO!r}")

reducao = 0.5  # mostra o quadro pela metade para caber na tela
x, y, w, h = cv2.selectROI("Escolha a janela (ENTER confirma)", cv2.resize(img, None, fx=reducao, fy=reducao))
cv2.destroyAllWindows()
x, y, w, h = (int(v / reducao) for v in (x, y, w, h))
print(f"JANELA = ({y}, {y + h}, {x}, {x + w})")
