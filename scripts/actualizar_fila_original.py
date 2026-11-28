"""Actualiza la fila `original` de data/tabla_maestra.csv con la validación del modelo original (UNet-AT).

  python scripts/actualizar_fila_original.py

Fuente: data/avance_colab.json (integrado por experiments/integrar_avance_colab.py a partir de la campaña de Colab,
10 semillas por brazo, mejor Dice de validación por corrida). Solo se llenan las columnas de validación, parámetros y
horas; las de test quedan vacías porque el test no se ha evaluado. Se reescribe únicamente esa línea del CSV (las demás
quedan byte a byte iguales) y se actualiza el hash del CSV en data/tabla_maestra_meta.json.
"""
import csv
import hashlib
import io
import json
from pathlib import Path

DATA = Path(__file__).resolve().parents[1] / "data"
CSV = DATA / "tabla_maestra.csv"
META = DATA / "tabla_maestra_meta.json"
PARAMETROS_UNETAT = 118290  # result.json del humo CPU (UNetAT, cabezas 1x1); MODELO_ORIGINAL_ESTADO.md


def main():
    av = json.loads((DATA / "avance_colab.json").read_text(encoding="utf-8"))
    at = next(r for r in av["resumen"] if r["modelo"] == "unetat_dbnet_at")
    assert at["n"] == at["esperadas"] == 10, at
    assert av["test_evaluado"] is False

    texto = CSV.read_bytes().decode("utf-8")
    lineas = texto.split("\n")
    cab = next(csv.reader([lineas[0]]))
    idx = next(i for i, l in enumerate(lineas) if l.startswith("original,"))
    fila = dict(zip(cab, next(csv.reader([lineas[idx]]))))
    fila.update({
        "familia": "Original (DBNet + C1/C2)",
        "dice_val": f"{at['media']:.4f}",
        "de_semillas": f"{at['de']:.4f}",
        "parametros": f"{PARAMETROS_UNETAT:.1f}",
        "horas_entrenamiento": f"{at['horas']:.3f}",
        "n_semillas": f"{at['n']:.1f}",
        "estado": "validación E3 (10 semillas); test sin evaluar",
    })
    buf = io.StringIO()
    csv.writer(buf, lineterminator="").writerow([fila[c] for c in cab])
    lineas[idx] = buf.getvalue()
    CSV.write_bytes("\n".join(lineas).encode("utf-8"))

    meta = json.loads(META.read_text(encoding="utf-8"))
    meta["tabla_maestra_sha256"] = hashlib.sha256(CSV.read_bytes()).hexdigest()
    meta["fila_original"] = {
        "script": "scripts/actualizar_fila_original.py",
        "fuente": "data/avance_colab.json",
        "fuente_sha256": hashlib.sha256((DATA / "avance_colab.json").read_bytes()).hexdigest(),
        "alcance": av["alcance"],
    }
    META.write_text(json.dumps(meta, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print("fila original:", lineas[idx])


if __name__ == "__main__":
    main()
