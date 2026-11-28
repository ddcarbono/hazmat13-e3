"""Copia al tablero un corte integrado de la campaña E3 y ajusta la tarjeta de avance.

  python scripts/integrar_corte_campana.py RUTA_INTEGRADA

RUTA_INTEGRADA es la salida de `e3/experiments/integrar_avance_colab.py` (avance_colab.json, avance_colab_corridas.csv
y avance_colab_curvas.csv). Se copian a data/ con finales de línea LF. Corte del 2026-11-28 04:26 UTC: 60 corridas
verificadas (original 2 x 10, SegFormer-B0 10, compactas a0498 3 x 10 con las semillas 11 a 71 de la búsqueda de
arquitectura y 89 a 107 de la campaña).
"""
import json
import sys
from pathlib import Path

RAIZ = Path(__file__).resolve().parents[1]
ARCHIVOS = ("avance_colab.json", "avance_colab_corridas.csv", "avance_colab_curvas.csv")


def main():
    origen = Path(sys.argv[1])
    for nombre in ARCHIVOS:
        datos = (origen / nombre).read_bytes().replace(b"\r\n", b"\n")
        (RAIZ / "data" / nombre).write_bytes(datos)
    av = json.loads((RAIZ / "data" / "avance_colab.json").read_text(encoding="utf-8"))
    print("corridas:", av["corridas"])
    for r in av["resumen"]:
        print(f"  {r['modelo']}: {r['n']}/{r['esperadas']} media {r['media']:.4f}")


if __name__ == "__main__":
    main()
