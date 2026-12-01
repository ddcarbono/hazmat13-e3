"""Exporta UNet-AT v1 (brazo dbnet_at) a ONNX para la predicción en vivo del tablero, con prueba de ida y vuelta.

- Checkpoint: la semilla 11, la misma del comparador de test (artifacts/demo_test/original: «mediana inferior de
  validación entre diez semillas»), con su SHA-256 verificado contra congelamiento_pretest.json. No se elige nada con
  test.
- Salida del ONNX: la probabilidad P (1, 1, 256, 256), lo que entrega UNetAT en modo eval. La máscara final la hace el
  tablero con el posproceso congelado (src/geometria_at.at_post: umbral 0,3, área mínima 9 px, puntaje 0,5, expansión
  consistente C2 en inglete), copiado del repo del E3 con su SHA-256.
- Ida y vuelta en las 218 imágenes de validación: (1) el preprocesamiento del tablero coincide con
  dataset_ready.load_example (entrada y zona válida); (2) error absoluto máximo de P entre ONNX y PyTorch < 1e-4;
  (3) máscaras finales idénticas; (4) Dice por grupo del ONNX igual al registrado de la corrida (tolerancia 0,002).

Tres fases, porque ningún entorno local tiene a la vez PyTorch y onnxruntime:
  env_e2\\python.exe       scripts/exportar_original_onnx.py exportar  --congelamiento .../congelamiento_pretest.json --trabajo DIR
  venv_e3_dash\\python.exe scripts/exportar_original_onnx.py onnx      --trabajo DIR
  env_e2\\python.exe       scripts/exportar_original_onnx.py verificar --congelamiento ... --trabajo DIR
"""
import argparse
import hashlib
import json
import shutil
import sys
import time
from datetime import datetime
from pathlib import Path

import numpy as np

AQUI = Path(__file__).resolve().parents[1]
E3 = Path(r"C:\Proyectos\estudio\datos\deep_learning\repo_dl_imo\e3")
E2S = Path(r"C:\Proyectos\estudio\datos\deep_learning\repo_dl_imo\e2\tesis_imo_para_codex\scripts")
VOC = Path(r"C:\Proyectos\estudio\datos\hazmat13_drive")
CONGELADO = dict(umbral=0.3, area_min=9, puntaje_min=0.5)
OUT = AQUI / "artifacts" / "original"
ONNX = OUT / "original.onnx"


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def corrida(congelamiento, semilla):
    man = json.loads(Path(congelamiento).read_text(encoding="utf-8"))
    c = next(x for x in man["corridas"] if x["familia"] == "original" and x.get("version") == "v1"
             and x["variante"] == "dbnet_at" and int(x["semilla"]) == semilla)
    assert sha(c["checkpoint"]) == c["sha256"], "checkpoint distinto del congelado"
    return c


def exportar(a):
    sys.path[:0] = [str(E2S), str(E3), str(AQUI)]
    import torch
    import dataset_ready as DS
    from src.original_model import UNetAT
    from src import inference as INF
    c = corrida(a.congelamiento, a.semilla)
    m = UNetAT()
    m.load_state_dict(torch.load(c["checkpoint"], map_location="cpu", weights_only=True)["model"], strict=True)
    m.eval()
    OUT.mkdir(parents=True, exist_ok=True)
    torch.onnx.export(m, (torch.zeros(1, 3, 256, 256),), str(ONNX), input_names=["imagen"], output_names=["prob"],
                      opset_version=17, dynamo=False)
    shutil.copy2(E3 / "src" / "geometria_at.py", AQUI / "src" / "geometria_at.py")
    filas = DS.partition("val")
    X, XT, V, VT, Y, PT = [], [], [], [], [], []
    for f in filas:
        x, y, v = DS.load_example(f, data_root=VOC)
        xt, (x0, y0, x1, y1) = INF.preprocesar((VOC / f["image_path"]).read_bytes())
        vt = np.zeros((256, 256), bool)
        vt[y0:y1, x0:x1] = True
        with torch.no_grad():
            pt = m(torch.from_numpy(x[None]))[0, 0].numpy()
        X.append(x); XT.append(xt[0]); V.append(v); VT.append(vt); Y.append(y); PT.append(pt)
    a.trabajo.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(a.trabajo / "val.npz", x=np.stack(X), xt=np.stack(XT), v=np.stack(V), vt=np.stack(VT),
                        y=np.stack(Y), pt=np.stack(PT), grupos=np.array([f["group_id"] for f in filas]),
                        torch=np.array(torch.__version__))
    print("exportado", ONNX, round(ONNX.stat().st_size / 1e6, 2), "MB;", len(filas), "imágenes de validación")


def onnx(a):
    import onnxruntime as ort
    z = np.load(a.trabajo / "val.npz")
    s = ort.InferenceSession(str(ONNX), providers=["CPUExecutionProvider"])
    po = np.stack([s.run(None, {"imagen": xt[None]})[0][0, 0] for xt in z["xt"]])
    lat = []
    for _ in range(25):
        t = time.perf_counter(); s.run(None, {"imagen": z["xt"][:1]}); lat.append((time.perf_counter() - t) * 1000)
    np.savez_compressed(a.trabajo / "onnx.npz", po=po, lat=np.array(lat), ort=np.array(ort.__version__))
    print("onnx", po.shape, "mediana", round(float(np.median(lat)), 1), "ms")


def verificar(a):
    sys.path[:0] = [str(E2S), str(E3)]
    import cv2
    import dataset_ready as DS
    from src import geometria_at as G
    c = corrida(a.congelamiento, a.semilla)
    z, o = np.load(a.trabajo / "val.npz"), np.load(a.trabajo / "onnx.npz")
    g0, cons, ing = G.VARIANTES["dbnet_at"]
    kw = dict(umbral=CONGELADO["umbral"], puntaje_min=CONGELADO["puntaje_min"], g0=g0, consistente=cons, inglete=ing,
              area_min=CONGELADO["area_min"])
    err_x = float(np.abs(z["xt"] - z["x"]).max())
    zona = bool((z["vt"] == z["v"]).all())
    err_p = float(np.abs(o["po"] - z["pt"]).max())
    iguales, grupos = 0, {}
    for i in range(len(z["y"])):
        mt, mo = G.at_post(z["pt"][i], z["v"][i], **kw), G.at_post(o["po"][i], z["vt"][i], **kw)
        iguales += int((mt == mo).all())
        grupos.setdefault(str(z["grupos"][i]), []).append(DS.metrics(mo.astype(np.float32), z["y"][i], z["v"][i])["Dice"])
    n = len(z["y"])
    dice = float(np.mean([np.mean(g) for g in grupos.values()]))
    aprueba = err_x < 1e-5 and zona and err_p < 1e-4 and iguales == n and abs(dice - c["dice_val"]) <= 0.002
    geo = AQUI / "src" / "geometria_at.py"
    assert sha(geo) == sha(E3 / "src" / "geometria_at.py")
    meta = {
        "modelo": "original", "fecha": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "estado": "ok" if aprueba else "ida_y_vuelta_fallida", "semilla": a.semilla,
        "arquitectura": "UNet-AT v1 · C1+C2", "variante": "dbnet_at",
        "criterio": "Semilla 11: la misma del comparador de test (mediana inferior de validación entre diez semillas)",
        "checkpoint": c["checkpoint"].split("tesis_imo_e3_secuencia_v4\\")[-1], "checkpoint_sha256": c["sha256"],
        "val_dice": c["dice_val"],
        "posproceso": {"tipo": "at_post", **CONGELADO, "g0": g0, "consistente": cons, "inglete": ing,
                       "codigo": "src/geometria_at.py",   # SHA-256 con finales de línea LF (git puede convertirlos)
                       "codigo_sha256": hashlib.sha256(geo.read_bytes().replace(b"\r\n", b"\n")).hexdigest()},
        "ida_y_vuelta": {"imagenes": n, "error_preprocesamiento_max": err_x, "zona_valida_igual": zona,
                         "error_abs_max": err_p, "tolerancia": 1e-4, "coincidencia_mascara": iguales / n,
                         "val_dice_onnx": dice, "diferencia_dice": dice - c["dice_val"], "aprueba": bool(aprueba)},
        "latencia_cpu": {"mediana_ms": float(np.median(o["lat"]))},
        "onnx_mb": ONNX.stat().st_size / 1e6, "artefacto": "original.onnx", "artefacto_sha256": sha(ONNX),
        "entorno": {"torch": str(z["torch"]), "onnxruntime": str(o["ort"]), "opencv": cv2.__version__},
    }
    (OUT / "metadata.json").write_text(json.dumps(meta, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps(meta["ida_y_vuelta"], indent=1), "\naprueba:", aprueba)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("fase", choices=["exportar", "onnx", "verificar"])
    ap.add_argument("--congelamiento", type=Path)
    ap.add_argument("--semilla", type=int, default=11)
    ap.add_argument("--trabajo", type=Path, required=True)
    a = ap.parse_args()
    {"exportar": exportar, "onnx": onnx, "verificar": verificar}[a.fase](a)
