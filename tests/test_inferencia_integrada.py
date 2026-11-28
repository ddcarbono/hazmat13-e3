"""Pruebas reales de los artefactos ONNX (FCN y U-Net a0498) y del contrato de preprocesamiento del E2.

En el repo del tablero no viajan las fotografías de HAZMAT-13 (licencia sin declarar): la inferencia se prueba con una
imagen sintética. La comparación con el arnés del E2 solo corre si E3_TEST_E2 apunta a la carpeta del E2 con
`scripts/dataset_ready.py` y E3_TEST_RAIZ a la raíz de las imágenes; si no, se salta.
"""
import base64
import io
import json
import os
import sys
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

E3 = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(E3))
from src import data as D, inference  # noqa: E402


def _jpg(w=640, h=480) -> bytes:
    """Fotografía sintética: fondo con ruido y un rombo claro, en JPEG."""
    rng = np.random.default_rng(7)
    a = rng.integers(40, 120, (h, w, 3)).astype("uint8")
    yy, xx = np.mgrid[0:h, 0:w]
    a[(np.abs(xx - w / 2) + np.abs(yy - h / 2)) < min(w, h) / 4] = (230, 60, 40)
    b = io.BytesIO()
    Image.fromarray(a).save(b, "JPEG", quality=90)
    return b.getvalue()


@pytest.mark.parametrize('modelo', ['fcn', 'unet'])
def test_inferencia_real_y_tabla_coherente(modelo):
    meta = inference.metadatos(modelo)
    assert meta['estado'] == 'ok' and meta['arquitectura'] == 'a0498'
    assert meta['ida_y_vuelta']['imagenes'] == 218
    assert meta['ida_y_vuelta']['coincidencia_mascara'] == 1
    raw = _jpg()
    out = inference.predecir(modelo, raw)
    assert out['estado'] == 'ok' and out['semilla'] == meta['semilla']
    for key in ('mascara', 'superposicion'):
        with Image.open(io.BytesIO(base64.b64decode(out[key].split(',')[1]))) as im:
            assert im.size == (640, 480)
    fila = next(r for r in D.tabla_artefactos() if r['Modelo'] == D.nombres()[modelo])
    assert fila['Dice val. artefacto'] == round(meta['val_dice_memoria'], 4)
    assert fila['Semilla'] == meta['semilla']


def test_preprocesamiento_coincide_con_arnes_e2():
    e2, raiz = os.environ.get('E3_TEST_E2'), os.environ.get('E3_TEST_RAIZ')
    if not e2 or not raiz or not (Path(e2) / 'scripts' / 'dataset_ready.py').is_file():
        pytest.skip('Sin el arnés del E2 conectado (E3_TEST_E2, E3_TEST_RAIZ)')
    sys.path.insert(0, str(Path(e2) / 'scripts'))
    from dataset_ready import partition, load_example
    for row in partition('val')[:8]:
        raw = (Path(raiz) / row['image_path']).read_bytes()
        x, caja = inference.preprocesar(raw)
        ref, _, valid = load_example(row, data_root=Path(raiz))
        np.testing.assert_array_equal(x[0], ref)
        x0, y0, x1, y1 = caja
        assert valid.sum() == (x1 - x0) * (y1 - y0)


def test_no_habilita_artefacto_fallido(tmp_path, monkeypatch):
    (tmp_path / 'fcn').mkdir()
    (tmp_path / 'fcn/metadata.json').write_text(json.dumps({'estado': 'ida_y_vuelta_fallida', 'artefacto': 'fcn.onnx'}))
    monkeypatch.setenv('E3_MODELOS_ONNX', str(tmp_path))
    inference._sesion.cache_clear()
    assert inference._sesion('fcn') is None
    inference._sesion.cache_clear()


def test_callback_prediccion_http():
    import app
    client = app.server.test_client()
    client.get('/_dash-layout')
    contents = 'data:image/jpeg;base64,' + base64.b64encode(_jpg()).decode('ascii')
    respuesta = client.post('/_dash-update-component', json={
        'output': 'salida-prediccion.children',
        'outputs': {'id': 'salida-prediccion', 'property': 'children'},
        'inputs': [{'id': 'upload', 'property': 'contents', 'value': contents},
                   {'id': 'sel-modelo-vivo', 'property': 'value', 'value': 'fcn'},
                  {'id': 'sel-atribucion', 'property': 'value', 'value': []}],
        'state': [{'id': 'upload', 'property': 'filename', 'value': 'imagen.jpg'}],
        'changedPropIds': ['sel-modelo-vivo.value']})
    assert respuesta.status_code == 200
    texto = json.dumps(respuesta.get_json())
    assert 'a0498' in texto and 'data:image/png;base64' in texto
