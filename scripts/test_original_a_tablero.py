"""Escribe data/test_original.json para el tablero desde resultados_original.json (analizar_original_sin_rivales.py).

Solo agregados (Dice por grupo, contrastes); ninguna imagen ni máscara. Agrega el Dice de validación de t4 (y de v3,
con --v3) desde los result.json de sus 10 corridas, y las secundarias (§7) con --secundarias.

  python scripts/test_original_a_tablero.py RESULTADOS_ORIGINAL.json CARPETA_T4 [--v3 CARPETA_V3]
         [--secundarias secundarias_original.json] [--completo resultados_test.json] [--destino RUTA]
"""
import argparse
import json
from pathlib import Path

import numpy as np

ap = argparse.ArgumentParser()
ap.add_argument("resultados", type=Path)
ap.add_argument("carpeta_t4", type=Path)
ap.add_argument("--v3", type=Path)
ap.add_argument("--secundarias", type=Path)
ap.add_argument("--completo", type=Path, help="resultados_test.json con los rivales (§5)")
ap.add_argument("--destino", type=Path, default=Path(__file__).resolve().parents[1] / "data" / "test_original.json")
a = ap.parse_args()
R = json.loads(a.resultados.read_text(encoding="utf-8"))


def val(carpeta, clave=None):
    r = [json.loads(p.read_text(encoding="utf-8")) for p in sorted(carpeta.glob("*seed*/result.json"))]
    assert len(r) == 10, f"{carpeta}: {len(r)} corridas"
    v = [x["val_group_Dice_final"][clave] if clave else x["best_val_group_Dice"] for x in r]
    return {"media": float(np.mean(v)), "de": float(np.std(v, ddof=1))}


claves = {"v1_dbnet_at:dbnet_at": "UNet-AT v1 (preregistrado)", "v1_dbnet:dbnet": "Base DBNet (v1)",
          "t4:dbnet_at": "t4 (exploratorio)", "base_t4:dbnet": "base_t4 (control de t4, misma receta)",
          "v3:v3": "UNet-AT v3 (enmienda, salida declarada)", "v3:mascara": "v3, máscara sola (sin C2)",
          "base_v3:mascara": "base_v3 (control de v3, sin C1)"}
salida = {
    "fuente": "maestria/deep_learning/entregable_3/test_final/analizar_original_sin_rivales.py; evaluación única en test",
    "n_grupos": R["n_grupos"], "n_tercil_chico": R["n_tercil_chico"],
    "modelos": [{"clave": k, "nombre": n, "dice": R["dice_por_grupo"][k], "dice_chico": R["dice_tercil_chico"][k]}
                for k, n in claves.items() if k in R["dice_por_grupo"]],
    "val_t4": val(a.carpeta_t4),
    "H1a": {k: R["H1a_tercil_chico"][k] for k in ("media_d", "ic95", "p_wilcoxon", "p_bootstrap", "p_t", "cumple")},
    "H1b": {k: R["H1b_no_inferioridad"][k] for k in ("media_d", "ic90", "cumple")},
    "refutada": R["H_refutada"],
    "efectos": R["ablacion"]["efectos"],
    "celdas": {v: {"todos": R["ablacion"]["todos"][v]["media_d"], "p_todos": R["ablacion"]["todos"][v]["p_max_holm"],
                   "chico": R["ablacion"]["tercil_chico"][v]["media_d"],
                   "p_chico": R["ablacion"]["tercil_chico"][v]["p_max_holm"]} for v in R["ablacion"]["todos"]},
    "okr": {a_: {k: R["ablacion"][f"okr_{a_}"][k] for k in ("media_d", "ic95")} for a_ in ("todos", "tercil_chico")},
    "t4_menos_v1": {k: R["exploratorias_sin_rivales"]["t4"]["contra_v1"][k] for k in ("media_d", "ic95")},
    "t4_menos_base": {amb: {k: R["exploratorias_sin_rivales"]["t4"][clave][k]
                            for k in ("media_d", "ic95", "p_wilcoxon", "p_bootstrap", "p_t")}
                      for amb, clave in (("todos", "contra_su_base"), ("tercil_chico", "contra_su_base_tercil_chico"))},
}
E = R.get("enmienda_v3")
if E:                                    # protocolo_v3.md §3.3; solo existe cuando v3 y base_v3 están en test
    campos = ("media_d", "ic95", "p_wilcoxon", "p_bootstrap", "p_t")
    salida["v3"] = {
        "principal": {amb: {k: E["principal_v3_menos_base_v3"][amb][k] for k in campos + ("p_max_holm", "a_favor")}
                      for amb in ("todos", "tercil_chico")},
        "c2_en_inferencia": {amb: {k: E["secundario_v3_menos_mascara"][amb][k] for k in campos}
                             for amb in ("todos", "tercil_chico")},
        "c1_mascara_menos_base": {amb: {k: E["mascara_v3_menos_base_v3"][amb][k] for k in campos}
                                  for amb in ("todos", "tercil_chico")},
        "contra_v1": {k: R["exploratorias_sin_rivales"]["v3"]["contra_v1"][k] for k in ("media_d", "ic95")},
    }
    if a.v3:
        salida["val_v3"] = val(a.v3, "unet3_v3")
if a.secundarias:
    S = json.loads(a.secundarias.read_text(encoding="utf-8"))
    v1 = S["pares"]["v1"]
    salida["secundarias_v1"] = {
        "IoU": {amb: {k: v1["IoU"][amb][k] for k in ("media_d", "ic95")} for amb in ("todos", "tercil_chico")},
        "HD95": {amb: {k: v1["HD95"][amb][k] for k in ("media_d", "ic95")} for amb in ("todos", "tercil_chico")},
        "brecha_chico_menos_resto": v1["brecha_chico_menos_resto"],
        "regiones_perdidas": v1["regiones_perdidas"],
        "prediccion_hd95": S["prediccion_hd95_tercil_chico_baja"],
    }
if a.completo:                           # §5: los 10 rivales, desde resultados_test.json (analizar_test_e3.py)
    C = json.loads(a.completo.read_text(encoding="utf-8"))
    nombres = {"fcn": "FCN compacta", "unet": "U-Net compacta", "segnet": "SegNet compacta",
               "deeplabv3plus": "DeepLabv3+ R18", "unetplusplus": "U-Net++ R18", "pidnet_s": "PIDNet-S",
               "segnext_t": "SegNeXt-T", "segformer_b0": "SegFormer-B0", "transunet_2d": "TransUNet",
               "vmunet": "VM-UNet"}
    campos = ("media_d", "ic95", "p_max_holm", "cliff", "supera")
    salida["rivales"] = [{"clave": k, "nombre": n, "dice": C["dice_por_grupo"][k], "dice_chico": C["dice_tercil_chico"][k],
                          "v1": {c: C["familia_confirmatoria"][k][c] for c in campos},
                          "v3": {c: C["exploratorias"]["v3"]["contra_rivales"][k][c]
                                 for c in campos + ("p_max_holm20", "supera_holm20")}}
                         for k, n in nombres.items()]
    salida["R3_supera_a_los_10"] = C["R3_supera_a_los_10"]
    salida["friedman"] = C["friedman"]
    salida["fuente"] += "; rivales: analizar_test_e3.py (resultados_test.json)"
a.destino.write_text(json.dumps(salida, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
print(a.destino)
