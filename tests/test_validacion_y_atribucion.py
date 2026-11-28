"""Validación estadística del original (sin test) y explicación local por oclusión."""
import base64
import io

import numpy as np
import pytest

from src import inference, validacion


def test_pares_tiene_diez_semillas_y_diferencia_consistente():
    p = validacion.pares()
    assert len(p) == 10 and p.semilla.is_unique
    assert np.allclose(p.d, p.orig - p.base)


def test_wilcoxon_exacto_casos_conocidos():
    # todos positivos con n = 10: p bilateral = 2 / 2^10
    w, pv = validacion.wilcoxon_exacto(np.arange(1, 11) / 100)
    assert w == 55 and pv == pytest.approx(2 / 1024)
    # simétrico: p = 1
    assert validacion.wilcoxon_exacto(np.array([-1.0, 1.0]))[1] == pytest.approx(1.0)


def test_resumen_coherente_con_avance():
    s = validacion.resumen()
    lo, hi = s["ic95"]
    assert lo <= s["media_d"] <= hi
    assert s["media_d"] == pytest.approx(-0.02145, abs=1e-4)


def _png():
    from PIL import Image
    a = np.full((240, 320, 3), 90, np.uint8)
    yy, xx = np.mgrid[:240, :320]
    a[(abs(xx - 160) + abs(yy - 120)) < 60] = (220, 50, 40)
    b = io.BytesIO()
    Image.fromarray(a).save(b, format="PNG")
    return b.getvalue()


def test_atribucion_oclusion_devuelve_mapa():
    ex = inference.atribucion_oclusion("fcn", _png())
    assert ex["estado"] == "ok"
    assert ex["mapa"].startswith("data:image/png;base64,")
    assert 0 < ex["parches"] <= 64
    base64.b64decode(ex["mapa"].split(",", 1)[1])
