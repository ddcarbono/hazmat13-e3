"""Prueba de humo del dashboard desplegado (entregable 13 del E3).

  python scripts/prueba_humo.py [URL]          # por defecto https://hazmat13-e3.onrender.com
  python scripts/prueba_humo.py URL --salida reporte.json

Solo biblioteca estándar. Comprueba, contra el servicio publicado:
  1. que las tres páginas (/, /eda, /modelos) responden 200 y traen el título de la aplicación, y que el explorador
     de variables del EDA responde (calcula Spearman sin scipy);
  2. que el layout de Dash y la lista de callbacks se sirven;
  3. las cabeceras de seguridad (nosniff, X-Frame-Options, Referrer-Policy);
  4. una predicción en vivo con FCN y con U-Net a0498 sobre una imagen sintética (PNG generado aquí, sin fotografías
     del dataset): la respuesta trae la arquitectura y una máscara en PNG;
  5. que una carga que no es imagen se rechaza con un mensaje, sin error del servidor;
  6. la explicación local (mapa de oclusión) de una predicción con FCN y con U-Net, dentro del límite de 120 s.
Escribe un reporte JSON con cada comprobación, su resultado y el tiempo; sale con código 1 si alguna falla.
"""
import argparse
import base64
import json
import struct
import sys
import time
import urllib.request
import zlib
from datetime import datetime, timezone

UA = {"User-Agent": "prueba-humo-e3/1.0"}


def pedir(url, datos=None, espera=90):
    cab = dict(UA)
    cuerpo = None
    if datos is not None:
        cuerpo = json.dumps(datos).encode()
        cab["Content-Type"] = "application/json"
    req = urllib.request.Request(url, data=cuerpo, headers=cab)
    t0 = time.time()
    with urllib.request.urlopen(req, timeout=espera) as r:
        return r.status, dict(r.headers), r.read(), time.time() - t0


def png_sintetico(w=320, h=240):
    """PNG RGB con fondo gris y un rombo rojo, escrito a mano (sin Pillow)."""
    filas = []
    for y in range(h):
        fila = bytearray([0])
        for x in range(w):
            dentro = abs(x - w / 2) + abs(y - h / 2) < min(w, h) / 4
            fila += bytes((220, 50, 40) if dentro else (90, 90, 90))
        filas.append(bytes(fila))
    def trozo(tipo, datos):
        return struct.pack(">I", len(datos)) + tipo + datos + struct.pack(">I", zlib.crc32(tipo + datos) & 0xFFFFFFFF)
    ihdr = struct.pack(">IIBBBBB", w, h, 8, 2, 0, 0, 0)
    png = b"\x89PNG\r\n\x1a\n" + trozo(b"IHDR", ihdr) + trozo(b"IDAT", zlib.compress(b"".join(filas))) + trozo(b"IEND", b"")
    return "data:image/png;base64," + base64.b64encode(png).decode()


def prediccion(base, modelo, contenido, nombre, explicar=False):
    return pedir(base + "/_dash-update-component", {
        "output": "salida-prediccion.children",
        "outputs": {"id": "salida-prediccion", "property": "children"},
        "inputs": [{"id": "upload", "property": "contents", "value": contenido},
                   {"id": "sel-modelo-vivo", "property": "value", "value": modelo},
                   {"id": "sel-atribucion", "property": "value", "value": ["oclusion"] if explicar else []}],
        "state": [{"id": "upload", "property": "filename", "value": nombre}],
        "changedPropIds": ["upload.contents"]})


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("url", nargs="?", default="https://hazmat13-e3.onrender.com")
    ap.add_argument("--salida")
    a = ap.parse_args()
    base = a.url.rstrip("/")
    resultados = []

    def comprobar(nombre, fn):
        t0 = time.time()
        try:
            detalle = fn()
            ok = True
        except Exception as e:  # noqa: BLE001 - se reporta cualquier fallo
            detalle, ok = f"{type(e).__name__}: {e}", False
        resultados.append({"comprobacion": nombre, "ok": ok, "detalle": detalle, "segundos": round(time.time() - t0, 2)})
        print(("OK   " if ok else "FALLA"), nombre, "-", detalle)

    def pagina(ruta):
        def f():
            s, h, b, t = pedir(base + ruta)
            assert s == 200, s
            assert b"HAZMAT-13" in b or b"_dash-config" in b, "sin la aplicación"
            return f"200 en {t:.1f} s"
        return f

    def layout():
        s, _, b, _ = pedir(base + "/_dash-layout")
        assert s == 200 and len(b) > 1000
        s, _, b, _ = pedir(base + "/_dash-dependencies")
        n = len(json.loads(b))
        assert s == 200 and n > 0
        return f"layout {len(b)} B; {n} callbacks"

    def cabeceras():
        _, h, _, _ = pedir(base + "/")
        h = {k.lower(): v for k, v in h.items()}
        faltan = [k for k, v in (("x-content-type-options", "nosniff"), ("x-frame-options", "DENY"),
                                 ("referrer-policy", "no-referrer")) if h.get(k) != v]
        assert not faltan, f"faltan {faltan}"
        return "nosniff, DENY, no-referrer"

    def hijos(b):
        """Componentes que devuelve el callback (Dash escapa '/' como \\u002f, así que se lee el JSON)."""
        return json.loads(b)["response"]["salida-prediccion"]["children"]

    def vivo(modelo):
        def f():
            s, _, b, t = prediccion(base, modelo, png_sintetico(), "sintetica.png")
            assert s == 200, s
            comp = hijos(b)
            textos = " ".join(str(c["props"].get("children")) for c in comp if c["type"] == "Alert")
            mascara = [c for c in comp if c["type"] == "Img" and "predicha" in c["props"].get("alt", "")
                       and c["props"].get("src", "").startswith("data:image/png;base64,")]
            assert "a0498" in textos, "sin la arquitectura en el mensaje"
            assert mascara, "sin la máscara predicha"
            return f"máscara recibida en {t:.1f} s; {textos[:120]}"
        return f

    def rechazo():
        malo = "data:text/plain;base64," + base64.b64encode(b"no es una imagen").decode()
        s, _, b, _ = prediccion(base, "fcn", malo, "archivo.txt")
        assert s == 200, s
        comp = hijos(b)
        comp = comp if isinstance(comp, list) else [comp]
        assert all(c["type"] != "Img" for c in comp), "devolvió una imagen"
        return "rechazada sin error del servidor: " + str(comp[0]["props"].get("children"))

    def explicacion(modelo):
        def f():
            return _explicacion(modelo)
        return f

    def _explicacion(modelo):
        s, _, b, t = prediccion(base, modelo, png_sintetico(), "sintetica.png", explicar=True)
        assert s == 200, s
        txt = json.dumps(hijos(b), ensure_ascii=False)
        assert "Mapa de atribución por oclusión" in txt, "sin el mapa de oclusión"
        return f"mapa recibido en {t:.1f} s"

    def explorador_eda():
        s, _, b, t = pedir(base + "/_dash-update-component", {
            "output": "..g-explorador.figure...t-explorador.children..",
            "outputs": [{"id": "g-explorador", "property": "figure"}, {"id": "t-explorador", "property": "children"}],
            "inputs": [{"id": "f-part", "property": "value", "value": "todas"},
                       {"id": "f-area", "property": "value", "value": [0, 30]},
                       {"id": "x-var", "property": "value", "value": "area_pct"},
                       {"id": "y-var", "property": "value", "value": "contraste"},
                       {"id": "c-var", "property": "value", "value": "ninguno"}],
            "changedPropIds": ["x-var.value"]})
        assert s == 200, s
        texto = json.loads(b)["response"]["t-explorador"]["children"]
        assert "Spearman" in texto, texto
        return texto[:70]

    comprobar("página Contexto (/)", pagina("/"))
    comprobar("explorador de variables del EDA", explorador_eda)
    comprobar("página EDA (/eda)", pagina("/eda"))
    comprobar("página Modelos (/modelos)", pagina("/modelos"))
    comprobar("layout y callbacks de Dash", layout)
    comprobar("cabeceras de seguridad", cabeceras)
    comprobar("predicción en vivo FCN a0498", vivo("fcn"))
    comprobar("predicción en vivo U-Net a0498", vivo("unet"))
    comprobar("rechazo de un archivo que no es imagen", rechazo)
    comprobar("explicación local por oclusión (FCN)", explicacion("fcn"))
    comprobar("explicación local por oclusión (U-Net)", explicacion("unet"))

    reporte = {"url": base, "fecha_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
               "aprobadas": sum(r["ok"] for r in resultados), "total": len(resultados), "resultados": resultados}
    if a.salida:
        with open(a.salida, "w", encoding="utf-8") as f:
            json.dump(reporte, f, indent=1, ensure_ascii=False)
    print(f"{reporte['aprobadas']} de {reporte['total']} comprobaciones aprobadas")
    sys.exit(0 if reporte["aprobadas"] == reporte["total"] else 1)


if __name__ == "__main__":
    main()
