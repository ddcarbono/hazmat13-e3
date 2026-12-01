# Segmentación de rótulos de mercancías peligrosas (HAZMAT-13): dashboard

**Autores:** Daniel Carbonó y Luis Pérez.
Curso de Deep Learning, Maestría en Estadística Aplicada, Universidad del Norte, 2026. Entregable 3.

- **Dashboard:** https://hazmat13-e3.onrender.com (Render, plan gratuito: la primera visita tras un rato sin uso tarda
  unos 30 a 60 s).
- **Repositorio del proyecto (código, libro, entrenamiento):** https://github.com/luisperez03/Deep_Learning_IMO

## Qué es

Dashboard Dash del proyecto: benchmark de diez redes de segmentación binaria del rótulo de peligro en HAZMAT-13 y el
modelo original UNet-AT. Tres páginas:

| Página | Contenido |
|---|---|
| **Contexto** | problema y relevancia, Data Card, preguntas de investigación, diagrama del proceso, limitaciones y ética |
| **EDA** | filtros globales; área del rótulo y desbalance de píxeles; categorías; intensidades; calidad de datos; cambio de distribución entre particiones; explorador de variables |
| **Modelos** | cuatro pestañas: 1) benchmark (tabla, IC, Pareto, diferencia crítica, Dice por tamaño); 2) modelo original UNet-AT (mecanismo, hipótesis congelada, validación de 10 semillas, curvas); 3) validación estadística (diferencias pareadas por semilla, Wilcoxon exacto, IC bootstrap, potencia y MDD); 4) predicción en vivo con explicación local por oclusión, diagnóstico por caso y comparador de test |

No entrena nada. Lee las tablas de `data/` (generadas en el repositorio del proyecto) y sirve en CPU, con
`onnxruntime`, las compactas FCN y U-Net de la arquitectura a0498 (`artifacts/`, con su `metadata.json` y la prueba de
ida y vuelta en las 218 imágenes de validación).

## Datos que no se publican

HAZMAT-13 tiene licencia MIT (Copyright (c) 2021 MRL Advanced Mobile Robotics Laboratory,
<https://github.com/mrl-amrl/HAZMAT13>); detalle y cita en `data/DATA_STATEMENT.md`. Las 218 fotografías de test, sus
máscaras binarias y las predicciones precalculadas viajan en `datos_test/` y `artifacts/demo_test/`, con el texto de la
licencia en `datos_test/LICENSE_HAZMAT13`, así que el comparador de test funciona en el sitio publicado. Se regeneran
con `scripts/armar_paquete_prueba.py`, que verifica el SHA-256 de cada archivo contra el manifiesto congelado. La galería del
EDA necesita las 1.685 imágenes y no se incluye por tamaño. La predicción en vivo acepta una fotografía propia (PNG o
JPG, hasta 5 MB), que se procesa en memoria y no se guarda. En local, las variables de entorno sustituyen esas
carpetas:

| Variable | Carpeta |
|---|---|
| `E3_DATOS_IMAGENES` | `VOC2012/JPEGImages` (galería del EDA) |
| `E3_TEST_E2` | la carpeta del E2 que contiene `resultados/preentrenamiento/test.csv` y las máscaras binarias |
| `E3_TEST_RAIZ` | la carpeta que contiene las rutas `image_path` del CSV |

## Uso local

```bash
python -m venv .venv
.venv/Scripts/python -m pip install -r requirements-dev.txt     # en Linux: .venv/bin/python
.venv/Scripts/python app.py                                    # http://127.0.0.1:8050 (o la variable PORT)
.venv/Scripts/python -m pytest -q
```

## Despliegue

Render construye el servicio con `render.yaml`: Python 3.11.9, `pip install -r requirements.txt` (versiones exactas) y
`gunicorn app:server`. Cada push a `main` redespliega. GitHub Actions corre las pruebas con el mismo Python
(`.github/workflows/ci.yml`); las que necesitan las fotografías se saltan.

## Licencia y cita

Código y tablas propias bajo licencia MIT (`LICENSE`); no cubre las fotografías ni las máscaras de HAZMAT-13. Metadatos
de cita en `CITATION.cff`.

## Contenedor

```bash
docker build -t hazmat13-e3 .
docker run --rm -p 8050:8050 hazmat13-e3                # http://localhost:8050
docker run --rm hazmat13-e3 python -m pytest -q
```

La integración continua construye la imagen, corre las pruebas dentro y pasa la prueba de humo contra el contenedor.

## Prueba de humo

`python scripts/prueba_humo.py [URL] --salida reporte.json` (solo biblioteca estándar) comprueba las tres páginas, las
cabeceras de seguridad, la predicción en vivo de FCN y U-Net, el rechazo de archivos que no son imagen y la explicación
por oclusión. El último reporte contra el servicio publicado está en `resultados/prueba_humo.json`.

## Estructura

| Ruta | Contenido |
|---|---|
| `app.py` | Aplicación Dash multipágina; producción con `gunicorn app:server` |
| `pages/` | `contexto.py`, `eda.py`, `modelos.py` |
| `src/` | carga de datos (`data.py`), figuras (`plots.py`), componentes (`ui.py`), inferencia ONNX (`inference.py`) y comparador de test (`comparador_test.py`) |
| `data/` | tabla maestra de experimentos y tablas livianas del EDA y del avance; `DATA_STATEMENT.md` |
| `artifacts/` | `fcn/` y `unet/`: modelo ONNX y `metadata.json` |
| `assets/` | estilos y ficha del modelo |
| `tests/` | pruebas del tablero, de la tabla maestra, de la inferencia, de la validación y de la explicación |
| `scripts/` | `prueba_humo.py` (prueba de humo del servicio publicado), `actualizar_fila_original.py`, `textos_cierre_e3.py` |
