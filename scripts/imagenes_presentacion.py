"""Copia al tablero las imágenes de contexto de la presentación de defensa (HAZMAT13_Defensa_tecnica_extendida.pptx).

  python scripts/imagenes_presentacion.py RUTA_PPTX

Son ilustraciones sintéticas que no pertenecen a HAZMAT-13 (la presentación lo declara en cada diapositiva): un contenedor
con un rótulo de clase 3 (UN 1203), su máscara trazada a mano y la superposición. Se identifican por su SHA-1 (8 primeros
dígitos) para no depender del orden de las diapositivas. Escribe en assets/ como WebP (la máscara como PNG; los .jpg están ignorados en el repo para no subir fotos del conjunto), reducidas.
Requiere python-pptx y Pillow (Python base de la máquina).
"""
import hashlib
import io
import sys
from pathlib import Path

from PIL import Image
from pptx import Presentation

DESTINO = Path(__file__).resolve().parents[1] / "assets"
IMAGENES = {  # sha1[:8] -> (archivo, ancho máximo)
    "8250a723": ("contexto_contenedor.webp", 1200),   # diapositiva 1
    "e4953960": ("contexto_rgb.webp", 640),           # diapositiva 2, imagen RGB
    "6dcc5294": ("contexto_mascara.png", 640),       # diapositiva 2, máscara binaria
    "8e7520a6": ("contexto_superposicion.webp", 640),  # diapositiva 2, superposición
}


def main(ruta):
    vistos = {}
    for diapo in Presentation(ruta).slides:
        for forma in diapo.shapes:
            if forma.shape_type == 13:
                blob = forma.image.blob
                vistos.setdefault(hashlib.sha1(blob).hexdigest()[:8], blob)
    faltan = set(IMAGENES) - set(vistos)
    assert not faltan, f"no están en la presentación: {faltan}"
    for clave, (nombre, ancho) in IMAGENES.items():
        im = Image.open(io.BytesIO(vistos[clave]))
        if im.width > ancho:
            im = im.resize((ancho, round(im.height * ancho / im.width)), Image.LANCZOS)
        salida = DESTINO / nombre
        if nombre.endswith(".png"):
            im.convert("L").save(salida, optimize=True)
        else:
            im.convert("RGB").save(salida, quality=82, method=6)
        print(f"{salida.name}: {im.width}x{im.height}, {salida.stat().st_size // 1024} KB")


if __name__ == "__main__":
    main(sys.argv[1])
