"""Genera assets/ejemplo_contenedor.png: una escena sintética propia para probar la predicción en vivo.

  python scripts/generar_imagen_ejemplo.py

Las fotografías de HAZMAT-13 no se redistribuyen, así que el botón "Usar imagen de ejemplo" de la página Modelos carga
esta escena dibujada aquí: la cara corrugada de un contenedor bajo luz lateral, con un rombo de clase 3 y un panel
naranja con número ONU, en leve perspectiva, con ruido y desenfoque de cámara. Semilla fija: el archivo es
reproducible byte a byte con las mismas versiones de numpy y Pillow.
"""
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont

SALIDA = Path(__file__).resolve().parents[1] / "assets" / "ejemplo_contenedor.png"
W, H = 800, 600


def fuente(tam):
    for nombre in ("arialbd.ttf", "DejaVuSans-Bold.ttf"):
        try:
            return ImageFont.truetype(nombre, tam)
        except OSError:
            continue
    return ImageFont.load_default()


def main():
    rng = np.random.default_rng(20261128)
    # fondo: cielo nublado arriba, piso de concreto abajo
    y = np.linspace(0, 1, H)[:, None]
    fondo = np.zeros((H, W, 3), np.float32)
    fondo[:] = (200 - 25 * y)[..., None] * np.array([1.0, 1.0, 1.04])
    fondo[int(H * .82):] = np.array([150, 146, 136])
    # contenedor corrugado con sombreado lateral
    x0, x1, y0, y1 = 60, 760, 70, 500
    xs = np.arange(x0, x1)
    onda = 0.5 + 0.5 * np.sin((xs - x0) / 14.0 * np.pi)
    luz = 0.75 + 0.35 * (xs - x0) / (x1 - x0)
    base = np.array([63, 111, 143], np.float32)
    franja = (base[None, :] * (0.78 + 0.32 * onda[:, None]) * luz[:, None])
    fondo[y0:y1, x0:x1] = franja[None, :, :]
    fondo[y0:y0 + 16, x0:x1] = base * .55
    fondo[y1 - 16:y1, x0:x1] = base * .55
    img = Image.fromarray(np.clip(fondo, 0, 255).astype(np.uint8))
    d = ImageDraw.Draw(img)
    d.text((95, 100), "ABCU 123456 7", font=fuente(26), fill=(225, 222, 212))
    # rombo de clase 3
    cx, cy, r = 250, 300, 95
    rombo = [(cx, cy - r), (cx + r, cy), (cx, cy + r), (cx - r, cy)]
    d.polygon(rombo, fill=(250, 250, 250))
    r2 = r - 9
    d.polygon([(cx, cy - r2), (cx + r2, cy), (cx, cy + r2), (cx - r2, cy)], fill=(200, 45, 38))
    r3 = r - 16
    d.line([(cx, cy - r3), (cx + r3, cy), (cx, cy + r3), (cx - r3, cy), (cx, cy - r3)], fill=(25, 25, 25), width=2)
    llama = [(cx, cy - 62), (cx - 18, cy - 22), (cx - 10, cy - 8), (cx - 2, cy - 28), (cx + 4, cy - 6),
             (cx + 16, cy - 22), (cx + 6, cy - 44)]
    d.polygon(llama, fill=(25, 25, 25))
    d.text((cx - 9, cy + 34), "3", font=fuente(34), fill=(25, 25, 25))
    # panel naranja
    px, py = 470, 255
    d.rectangle([px, py, px + 200, py + 100], fill=(224, 123, 34), outline=(25, 25, 25), width=6)
    d.line([(px, py + 50), (px + 200, py + 50)], fill=(25, 25, 25), width=5)
    d.text((px + 78, py + 8), "33", font=fuente(34), fill=(25, 25, 25))
    d.text((px + 58, py + 56), "1203", font=fuente(34), fill=(25, 25, 25))
    # leve perspectiva, desenfoque y ruido de sensor
    img = img.transform((W, H), Image.Transform.PERSPECTIVE,
                        (1.02, 0.03, -12, 0.01, 1.0, -6, 0.00002, 0.00001), Image.Resampling.BICUBIC,
                        fillcolor=(190, 190, 194))
    img = img.filter(ImageFilter.GaussianBlur(1.1))
    a = np.asarray(img, np.float32) + rng.normal(0, 4.0, (H, W, 3))
    Image.fromarray(np.clip(a, 0, 255).astype(np.uint8)).save(SALIDA, optimize=True)
    print("escrito:", SALIDA, SALIDA.stat().st_size, "bytes")


if __name__ == "__main__":
    main()
