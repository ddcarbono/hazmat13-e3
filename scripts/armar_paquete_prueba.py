"""Copia al tablero el paquete de test que usa el comparador: las 218 fotografías y máscaras binarias de test de
HAZMAT-13 y las predicciones precalculadas (artifacts/demo_test), verificando el SHA-256 de cada archivo contra el
manifiesto congelado del E2 (resultados/preentrenamiento/test.csv).

HAZMAT-13 se distribuye desde https://github.com/mrl-amrl/HAZMAT13 con licencia MIT
(Copyright (c) 2021 MRL Advanced Mobile Robotics Laboratory); se copia su texto a datos_test/LICENSE_HAZMAT13.

  python scripts/armar_paquete_prueba.py --e2 .../tesis_imo_para_codex --imagenes .../hazmat13_drive \
         --demo .../repo_dl_imo/e3/artifacts/demo_test --licencia LICENSE_descargada
"""
import argparse
import csv
import hashlib
import shutil
from pathlib import Path

AQUI = Path(__file__).resolve().parents[1]


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


ap = argparse.ArgumentParser()
ap.add_argument("--e2", type=Path, required=True)
ap.add_argument("--imagenes", type=Path, required=True, help="raíz que contiene VOC2012/JPEGImages")
ap.add_argument("--demo", type=Path, required=True)
ap.add_argument("--licencia", type=Path, required=True, help="LICENSE del repositorio mrl-amrl/HAZMAT13")
a = ap.parse_args()

texto = a.licencia.read_text(encoding="utf-8")
assert texto.startswith("MIT License") and "MRL Advanced Mobile Robotics Laboratory" in texto
dest = AQUI / "datos_test"
if dest.exists():
    shutil.rmtree(dest)
manifiesto = a.e2 / "resultados/preentrenamiento/test.csv"
with manifiesto.open(encoding="utf-8-sig", newline="") as f:
    filas = list(csv.DictReader(f))
assert len(filas) == 218 and all(r["split"] == "test" for r in filas)
(dest / "e2/resultados/preentrenamiento").mkdir(parents=True)
shutil.copy2(manifiesto, dest / "e2/resultados/preentrenamiento/test.csv")
for r in filas:
    for origen, rel, clave, base in ((a.imagenes, r["image_path"], "image_sha256", "raiz"),
                                    (a.e2, r["binary_mask_path"], "binary_mask_sha256", "e2")):
        src = origen / rel
        assert sha(src) == r[clave], f"SHA distinto: {src}"
        d = dest / base / rel
        d.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src, d)
(dest / "LICENSE_HAZMAT13").write_text(texto, encoding="utf-8")
demo = AQUI / "artifacts/demo_test"
if demo.exists():
    shutil.rmtree(demo)
shutil.copytree(a.demo, demo)
tam = sum(p.stat().st_size for p in dest.rglob("*") if p.is_file()) + sum(
    p.stat().st_size for p in demo.rglob("*") if p.is_file())
print(f"datos_test: 218 imágenes y máscaras verificadas; demo_test copiado; {tam / 1e6:.1f} MB")
