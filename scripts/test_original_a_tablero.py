"""Escribe data/test_original.json para el tablero desde resultados_original.json (analizar_original_sin_rivales.py).

Solo agregados (Dice por grupo, contrastes); ninguna imagen ni máscara. Agrega el Dice de validación de t4 desde los
result.json de sus 10 corridas.

  python scripts/test_original_a_tablero.py RESULTADOS_ORIGINAL.json CARPETA_T4
"""
import json
import sys
from pathlib import Path

import numpy as np

res, carpeta_t4 = Path(sys.argv[1]), Path(sys.argv[2])
R = json.loads(res.read_text(encoding="utf-8"))
val_t4 = [json.loads(p.read_text(encoding="utf-8"))["best_val_group_Dice"] for p in sorted(carpeta_t4.glob("*seed*/result.json"))]
assert len(val_t4) == 10
claves = {"v1_dbnet_at:dbnet_at": "UNet-AT v1 (preregistrado)", "v1_dbnet:dbnet": "Base DBNet (v1)",
          "t4:dbnet_at": "t4 (exploratorio)", "base_t4:dbnet": "base_t4 (control de t4, misma receta)"}
salida = {
    "fuente": "maestria/deep_learning/entregable_3/test_final/analizar_original_sin_rivales.py; evaluación única en test",
    "n_grupos": R["n_grupos"], "n_tercil_chico": R["n_tercil_chico"],
    "modelos": [{"clave": k, "nombre": n, "dice": R["dice_por_grupo"][k], "dice_chico": R["dice_tercil_chico"][k]}
                for k, n in claves.items() if k in R["dice_por_grupo"]],
    "val_t4": {"media": float(np.mean(val_t4)), "de": float(np.std(val_t4, ddof=1))},
    "H1a": {k: R["H1a_tercil_chico"][k] for k in ("media_d", "ic95", "p_wilcoxon", "p_bootstrap", "p_t", "cumple")},
    "H1b": {k: R["H1b_no_inferioridad"][k] for k in ("media_d", "ic90", "cumple")},
    "refutada": R["H_refutada"],
    "efectos": R["ablacion"]["efectos"],
    "celdas": {v: {"todos": R["ablacion"]["todos"][v]["media_d"], "p_todos": R["ablacion"]["todos"][v]["p_max_holm"],
                   "chico": R["ablacion"]["tercil_chico"][v]["media_d"],
                   "p_chico": R["ablacion"]["tercil_chico"][v]["p_max_holm"]} for v in R["ablacion"]["todos"]},
    "okr": {a: {k: R["ablacion"][f"okr_{a}"][k] for k in ("media_d", "ic95")} for a in ("todos", "tercil_chico")},
    "t4_menos_v1": {k: R["exploratorias_sin_rivales"]["t4"]["contra_v1"][k] for k in ("media_d", "ic95")},
    "t4_menos_base": {amb: {k: R["exploratorias_sin_rivales"]["t4"][clave][k]
                            for k in ("media_d", "ic95", "p_wilcoxon", "p_bootstrap", "p_t")}
                      for amb, clave in (("todos", "contra_su_base"), ("tercil_chico", "contra_su_base_tercil_chico"))},
}
destino = Path(__file__).resolve().parents[1] / "data" / "test_original.json"
destino.write_text(json.dumps(salida, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
print(destino)
