"""Inferencia en vivo (STUB).

Estado: el artefacto ONNX de cada red aun no existe (bloque B del plan: exportacion con prueba de ida y vuelta).
Mientras no exista `<E3_MODELOS_ONNX>/<modelo>.onnx`, `predecir` devuelve el estado "pendiente" y la app sigue
funcionando. Reglas de diseno que se mantienen cuando se complete:

- Solo onnxruntime en CPU. Nunca se importa torch ni el codigo de entrenamiento.
- Carga bajo demanda y como maximo dos sesiones vivas (`functools.lru_cache(maxsize=2)`).
- Privacidad: la imagen se procesa en memoria; no se escribe a disco ni se registra.

Aviso de entrada fuera de dominio (heuristica PROVISIONAL, no calibrada). Reglas, en orden:
  R1  lado menor < 128 px                      resolucion insuficiente para un rotulo pequeno (el modelo trabaja a 256 px).
  R2  relacion de aspecto fuera de [0,3; 3,0]   encuadres extremos (panoramas, tiras) no aparecen en el corpus (tamanos comunes 388x520, 749x1000, 485x1000).
  R3  desviacion tipica de la luminancia < 0,03  imagen casi uniforme: no hay estructura que segmentar.
  R4  luminancia media < 0,08 o > 0,92           imagen casi negra o casi blanca.
Los umbrales son de sentido comun, no se estimaron con el conjunto de entrenamiento. Al exportar el ONNX se deben
sustituir por percentiles de entrenamiento (2,5 % y 97,5 %) de las mismas medidas. Un aviso no bloquea la prediccion.
"""
from __future__ import annotations

import base64
import io
import json
import hashlib
import time
from pathlib import Path
from functools import lru_cache
from typing import Optional

import numpy as np

from . import data as D

MAX_BYTES = 5 * 1024 * 1024
FORMATOS = {"image/png": "PNG", "image/jpeg": "JPEG"}
LADO = 256
# Media y DE de entrenamiento (resultados/preentrenamiento/normalization_train.json del E2, RGB en 0..1).
MEDIA = (0.6040505855357633, 0.5607523535908079, 0.5072384738005108)
DE = (0.2325267080314736, 0.22660245690198325, 0.2396770034095485)

MENSAJE_PENDIENTE = "Artefacto ONNX pendiente"


def decodificar(contents: str) -> tuple[Optional[str], Optional[bytes]]:
    """Separa el prefijo `data:<tipo>;base64,` de un dcc.Upload. Devuelve (tipo, bytes) o (None, None)."""
    try:
        cab, b64 = contents.split(",", 1)
        tipo = cab.split(":", 1)[1].split(";", 1)[0].lower()
        return tipo, base64.b64decode(b64, validate=True)
    except Exception:  # noqa: BLE001 - entrada del usuario: cualquier fallo es "no valida"
        return None, None


def validar_archivo(contents: Optional[str], filename: Optional[str]) -> tuple[bool, str, Optional[bytes]]:
    """Valida formato (PNG o JPG), tamano (<= 5 MB) y que el contenido sea realmente una imagen."""
    if not contents:
        return False, "No se recibió ningún archivo.", None
    tipo, raw = decodificar(contents)
    if raw is None:
        return False, "El archivo no se pudo leer.", None
    if len(raw) > MAX_BYTES:
        return False, f"El archivo pesa {len(raw) / 1048576:.1f} MB; el máximo es 5 MB.", None
    if tipo not in FORMATOS:
        return False, "Formato no admitido: solo PNG o JPG.", None
    try:
        from PIL import Image
        with Image.open(io.BytesIO(raw)) as im:
            im.verify()
        with Image.open(io.BytesIO(raw)) as im:
            if im.format != FORMATOS[tipo]:
                return False, "El contenido no coincide con el formato declarado.", None
    except Exception:  # noqa: BLE001
        return False, "El archivo no es una imagen válida.", None
    return True, "Archivo válido.", raw


def avisos_fuera_de_dominio(raw: bytes) -> list[str]:
    """Aplica las reglas R1 a R4 (ver el encabezado). Devuelve la lista de avisos, vacia si no salta ninguna."""
    from PIL import Image
    with Image.open(io.BytesIO(raw)) as im:
        w, h = im.size
        g = np.asarray(im.convert("L"), dtype=np.float32) / 255.0
    av = []
    if min(w, h) < 128:
        av.append(f"R1: lado menor de {min(w, h)} px (< 128 px); la resolución puede ser insuficiente.")
    asp = w / h
    if not 0.3 <= asp <= 3.0:
        av.append(f"R2: relación de aspecto {asp:.2f} fuera de [0,30; 3,00].")
    if float(g.std()) < 0.03:
        av.append("R3: imagen casi uniforme (desviación de luminancia < 0,03).")
    m = float(g.mean())
    if m < 0.08 or m > 0.92:
        av.append(f"R4: luminancia media {m:.2f} fuera de [0,08; 0,92].")
    return av


def preprocesar(raw: bytes) -> tuple[np.ndarray, tuple[int, int, int, int]]:
    """Letterbox a 256x256 con interpolacion bilineal y normalizacion de entrenamiento. Devuelve (1,3,256,256) float32
    y la caja (x0, y0, x1, y1) del contenido dentro del lienzo. El relleno vale 0 tras normalizar.
    Coincidencia con dataset_ready.load_example comprobada en tests de integración."""
    from PIL import Image
    with Image.open(io.BytesIO(raw)) as im:
        im = im.convert("RGB")
        w, h = im.size
        s = LADO / max(w, h)
        nw, nh = max(1, round(w * s)), max(1, round(h * s))
        im = im.resize((nw, nh), Image.BILINEAR)
    a = (np.asarray(im, dtype=np.float32) / 255.0 - np.array(MEDIA, np.float32)) / np.array(DE, np.float32)
    lienzo = np.zeros((LADO, LADO, 3), np.float32)
    x0, y0 = (LADO - nw) // 2, (LADO - nh) // 2
    lienzo[y0:y0 + nh, x0:x0 + nw] = a
    return lienzo.transpose(2, 0, 1)[None], (x0, y0, x0 + nw, y0 + nh)


def metadatos(modelo):
    if modelo not in D.nombres():
        raise ValueError('Modelo desconocido')
    ruta = D.dir_modelos() / modelo / 'metadata.json'
    return json.loads(ruta.read_text(encoding='utf-8')) if ruta.is_file() else {}


@lru_cache(maxsize=1)
def _sesion(modelo: str):
    """Sesion de onnxruntime en CPU, cargada bajo demanda. Devuelve None si falta el artefacto o la biblioteca."""
    meta = metadatos(modelo)
    nombre = meta.get('artefacto')
    if meta.get('estado') != 'ok' or not (meta.get('ida_y_vuelta') or {}).get('aprueba') or not nombre:
        return None
    if Path(nombre).name != nombre:
        raise ValueError('Nombre de artefacto inválido')
    ruta = D.dir_modelos() / modelo / nombre
    if not ruta.is_file():
        return None
    if hashlib.sha256(ruta.read_bytes()).hexdigest() != meta['artefacto_sha256']:
        raise ValueError('El artefacto no coincide con su firma')
    try:
        import onnxruntime as ort
    except ImportError:
        return None
    op = ort.SessionOptions()
    op.intra_op_num_threads = 2
    return ort.InferenceSession(str(ruta), sess_options=op, providers=["CPUExecutionProvider"])


def predecir(modelo: str, raw: bytes) -> dict:
    """Inferencia CPU de artefactos verificados; no guarda la imagen recibida."""
    sesion = _sesion(modelo)
    if sesion is None:
        meta = metadatos(modelo)
        mensaje = meta.get('motivo_sin_artefacto', MENSAJE_PENDIENTE)
        if (meta.get('respaldo_torchscript') or {}).get('aprueba'):
            mensaje += '. Respaldo TorchScript verificado para uso fuera del dashboard'
        return {"estado": "pendiente", "mensaje": mensaje, "modelo": modelo}
    from PIL import Image
    entrada, (x0, y0, x1, y1) = preprocesar(raw)
    inicio = time.perf_counter()
    prob = sesion.run(None, {sesion.get_inputs()[0].name: entrada})[0]
    ms = (time.perf_counter() - inicio) * 1000
    if prob.shape != (1, 1, LADO, LADO) or not np.isfinite(prob).all():
        raise ValueError('Salida del modelo inválida')
    meta = metadatos(modelo)
    post = meta.get('posproceso') or {}
    if post.get('tipo') == 'at_post':                # UNet-AT: posproceso congelado de su variante (C2), no umbral 0,5
        from . import geometria_at as G
        codigo = (Path(__file__).parent / 'geometria_at.py').read_bytes().replace(b'\r\n', b'\n')  # git puede cambiar CRLF/LF
        if hashlib.sha256(codigo).hexdigest() != post['codigo_sha256']:
            raise ValueError('El posproceso no coincide con su firma')
        valida = np.zeros((LADO, LADO), bool)
        valida[y0:y1, x0:x1] = True
        completa = G.at_post(prob[0, 0], valida, umbral=post['umbral'], puntaje_min=post['puntaje_min'], g0=post['g0'],
                             consistente=post['consistente'], inglete=post['inglete'], area_min=post['area_min'])
        pred = completa[y0:y1, x0:x1]
        detalle = "posproceso congelado de UNet-AT (P > 0,3, área ≥ 9 px, puntaje ≥ 0,5, expansión consistente C2)"
    else:
        pred = prob[0, 0, y0:y1, x0:x1] >= 0.5
        detalle = "Umbral 0,5; probabilidades sin calibración"
    with Image.open(io.BytesIO(raw)) as imagen:
        imagen = imagen.convert('RGB')
        mascara = Image.fromarray(pred.astype(np.uint8) * 255).resize(imagen.size, Image.Resampling.NEAREST)
        base = np.asarray(imagen).copy()
        seleccion = np.asarray(mascara) > 0
        base[seleccion] = (0.55 * base[seleccion] + 0.45 * np.array([255, 80, 30])).astype(np.uint8)
    def png(im):
        buffer = io.BytesIO()
        im.save(buffer, format='PNG')
        return 'data:image/png;base64,' + base64.b64encode(buffer.getvalue()).decode('ascii')
    return {'estado': 'ok', 'modelo': modelo, 'latencia_ms': ms,
            'mascara': png(mascara), 'superposicion': png(Image.fromarray(base)),
            'mensaje': f"{meta.get('arquitectura', 'E2 histórico')}, semilla {meta['semilla']}; "
                       f"inferencia CPU {D.fmt(ms, 1)} ms. {detalle}",
            'arquitectura': meta.get('arquitectura'), 'semilla': meta['semilla']}


# Lado del parche de oclusión en el lienzo de 256 px. U-Net tarda unas tres veces más que FCN por inferencia: con
# parches de 64 (rejilla 4 x 4) su explicación cabe en el límite de 120 s de gunicorn en el plan gratuito de Render.
PARCHE = {'fcn': 32, 'unet': 64}


def atribucion_oclusion(modelo: str, raw: bytes, parche: int | None = None) -> dict:
    """Explicación local por oclusión (Zeiler y Fergus, 2014), sin gradientes: sirve con el ONNX tal cual.

    Se tapa cada parche del lienzo con el valor del relleno (0 tras normalizar, el gris medio de entrenamiento) y se
    mide cuánto cae la evidencia del modelo: la media de la probabilidad dentro de la máscara predicha sin tapar (o
    de toda la imagen si la máscara sale vacía). Importancia del parche = evidencia original − evidencia tapada;
    positiva si el parche sostenía la predicción. Solo se recorren los parches que tocan la foto (no el relleno).
    Coste: una inferencia por parche (hasta 64)."""
    if (metadatos(modelo).get('posproceso') or {}).get('tipo') == 'at_post':
        return {'estado': 'pendiente', 'mensaje': 'La explicación por oclusión no está disponible para el modelo original: '
                'su máscara pasa por el posproceso C2 y cada inferencia tarda unas diez veces más que la de FCN.'}
    sesion = _sesion(modelo)
    if sesion is None:
        return {'estado': 'pendiente', 'mensaje': 'Sin artefacto verificado para este modelo'}
    from PIL import Image
    parche = parche or PARCHE.get(modelo, 32)
    if LADO % parche:
        raise ValueError('El parche debe dividir el lado del lienzo')
    entrada, (x0, y0, x1, y1) = preprocesar(raw)
    nombre = sesion.get_inputs()[0].name
    inicio = time.perf_counter()
    prob = sesion.run(None, {nombre: entrada})[0][0, 0]
    zona = prob >= 0.5
    if not zona[y0:y1, x0:x1].any():
        zona = np.zeros_like(zona)
        zona[y0:y1, x0:x1] = True
    ref = float(prob[zona].mean())
    n = LADO // parche
    imp = np.full((n, n), np.nan, np.float32)
    for i in range(n):
        for j in range(n):
            ya, yb, xa, xb = i * parche, (i + 1) * parche, j * parche, (j + 1) * parche
            if yb <= y0 or ya >= y1 or xb <= x0 or xa >= x1:
                continue
            tapada = entrada.copy()
            tapada[:, :, ya:yb, xa:xb] = 0.0
            p = sesion.run(None, {nombre: tapada})[0][0, 0]
            imp[i, j] = ref - float(p[zona].mean())
    ms = (time.perf_counter() - inicio) * 1000
    if not np.isfinite(imp[~np.isnan(imp)]).all():
        raise ValueError('Atribución inválida')
    escala = float(np.nanmax(np.abs(imp))) if np.isfinite(imp).any() else 0.0
    mapa = np.zeros((LADO, LADO), np.float32)
    if escala > 0:
        mapa = np.kron(np.nan_to_num(np.clip(imp, 0, None)) / escala, np.ones((parche, parche), np.float32))
    mapa = mapa[y0:y1, x0:x1]
    with Image.open(io.BytesIO(raw)) as imagen:
        imagen = imagen.convert('RGB')
        m = Image.fromarray((mapa * 255).astype(np.uint8)).resize(imagen.size, Image.Resampling.BILINEAR)
        a = (np.asarray(m, np.float32) / 255.0)[..., None]
        base = np.asarray(imagen, np.float32)
        gris = base.mean(axis=2, keepdims=True).repeat(3, axis=2)
        color = np.array([220, 40, 30], np.float32)
        salida = (0.6 * gris + 0.4 * base) * (1 - 0.7 * a) + color * 0.7 * a
    buffer = io.BytesIO()
    Image.fromarray(np.clip(salida, 0, 255).astype(np.uint8)).save(buffer, format='PNG')
    validos = imp[np.isfinite(imp)]
    return {'estado': 'ok', 'modelo': modelo, 'latencia_ms': ms, 'parches': int(validos.size), 'lado': parche,
            'evidencia': ref, 'max_caida': float(validos.max()) if validos.size else 0.0,
            'parches_negativos': int((validos < 0).sum()),
            'mapa': 'data:image/png;base64,' + base64.b64encode(buffer.getvalue()).decode('ascii')}
