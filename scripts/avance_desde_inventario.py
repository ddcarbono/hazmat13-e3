"""Actualiza data/avance_colab.json con el inventario final de la campaña E3 (120 corridas).

  python scripts/avance_desde_inventario.py CARPETA_PAQUETE

CARPETA_PAQUETE es la extracción de `resultados_para_revision.zip` del Drive de la campaña. Debe traer
`inventario_campana.csv` (modelo, semilla, directorio, estado, dice_val) y `estado_campana.json`.
La verificación de las 120 corridas la hizo el arnés de la campaña en Colab: huella de la configuración y SHA-256 del
checkpoint, y la reevaluación en A100 de evaluacion_validacion. Aquí no se recalcula el SHA-256 porque los checkpoints
de rivales B no se descargaron. Se comprueba la consistencia: 120 corridas, todas "verificado", 10 semillas por modelo,
y cada corrida ya integrada localmente con el mismo Dice (tolerancia 1e-6).
Las horas de entrenamiento se conservan de la integración local cuando existen; de los modelos sin ellas queda None.
No cambia avance_colab_corridas.csv ni avance_colab_curvas.csv, que alimentan la validación pareada original-base.
"""
import csv
import json
import statistics as st
import sys
from pathlib import Path

DATA = Path(__file__).resolve().parents[1] / "data"
NOMBRE = {"unet": "unet_a0498", "segnet": "segnet_a0498", "fcn": "fcn_a0498"}  # compactas en el inventario


def main(carpeta):
    carpeta = Path(carpeta)
    estado = json.loads((carpeta / "estado_campana.json").read_text(encoding="utf-8"))
    filas = list(csv.DictReader((carpeta / "inventario_campana.csv").open(encoding="utf-8")))
    assert estado["verificadas"] == estado["esperadas"] == len(filas) == 120 and not estado["test_evaluado"], estado
    assert all(f["estado"] == "verificado" for f in filas)
    previo = json.loads((DATA / "avance_colab.json").read_text(encoding="utf-8"))
    horas = {r["modelo"]: r.get("horas") for r in previo["resumen"]}
    locales = {(r["modelo"], int(r["semilla"])): float(r["dice_val"])
               for r in csv.DictReader((DATA / "avance_colab_corridas.csv").open(encoding="utf-8"))}
    por_modelo = {}
    for f in filas:
        m = NOMBRE.get(f["modelo"], f["modelo"])
        s, d = int(f["semilla"]), float(f["dice_val"])
        if (m, s) in locales:
            assert abs(locales[(m, s)] - d) < 1e-6, (m, s, locales[(m, s)], d)
        por_modelo.setdefault(m, []).append((s, d))
    resumen = []
    for m, v in sorted(por_modelo.items()):
        ds = [d for _, d in v]
        assert len(ds) == 10, (m, len(ds))
        mediana = sorted(v, key=lambda x: x[1])[len(v) // 2][0]
        resumen.append({"modelo": m, "n": 10, "esperadas": 10, "media": st.mean(ds), "de": st.stdev(ds),
                        "minimo": min(ds), "maximo": max(ds), "horas": horas.get(m), "semilla_representativa": mediana,
                        "estado": "completo"})
    previo.update(corridas=len(filas), resumen=resumen, test_evaluado=False,
                  verificacion="Arnés de la campaña en Colab (huella y SHA-256); inventario_campana.csv y "
                               "estado_campana.json del 2026-11-29, lista_para_revision_pretest="
                               f"{estado.get('lista_para_revision_pretest')}")
    (DATA / "avance_colab.json").write_text(json.dumps(previo, indent=1, ensure_ascii=False) + "\n", encoding="utf-8",
                                            newline="\n")
    for r in sorted(resumen, key=lambda r: -r["media"]):
        print(f"{r['modelo']:16s} {r['media']:.4f} ± {r['de']:.4f}")


if __name__ == "__main__":
    main(sys.argv[1])
