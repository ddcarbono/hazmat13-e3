"""Conecta las ilustraciones propias al tablero (2026-11-28).

  python scripts/imagenes_tablero.py

- Contexto: assets/portada.svg (la tarea, de la fotografía a la máscara) bajo el título.
- Modelos, pestaña del original: assets/mecanismo.svg (C1 y C2 en un rótulo grande y uno delgado).
- Modelos, predicción en vivo: botón "Usar imagen de ejemplo" que carga assets/ejemplo_contenedor.png
  (escena sintética de scripts/generar_imagen_ejemplo.py) en el componente de carga.
Ninguna imagen proviene de HAZMAT-13. Idempotente.
"""
from pathlib import Path

RAIZ = Path(__file__).resolve().parents[1]

CAMBIOS = {
    "pages/contexto.py": [
        ('''        html.P("Benchmark de diez redes sobre HAZMAT-13 y modelo original. Entregable 3, Deep Learning.", className="lead"),''',
         '''        html.P("Benchmark de diez redes sobre HAZMAT-13 y modelo original. Entregable 3, Deep Learning.", className="lead"),
        dbc.Card(dbc.CardBody([
            html.Img(src=dash.get_asset_url("portada.svg"), className="portada",
                     alt="Ilustración: un contenedor con un rótulo de peligro en rombo y un panel naranja, y a su lado "
                         "la máscara binaria del rótulo que debe predecir la red"),
            html.P("Ilustración propia: la red recibe la fotografía y devuelve, píxel a píxel, la máscara del rótulo. "
                   "Las fotografías de HAZMAT-13 no se muestran porque su licencia no permite redistribuirlas.",
                   className="ilustracion-pie text-center mb-0"),
        ]), className="mb-3"),'''),
    ],
    "pages/modelos.py": [
        ('''        ui.seccion("Modelo original: UNet-AT", "Esqueleto de la U-Net compacta con la representación de DBNet y dos reglas propias."),
        dbc.Row([''',
         '''        ui.seccion("Modelo original: UNet-AT", "Esqueleto de la U-Net compacta con la representación de DBNet y dos reglas propias."),
        dbc.Card(dbc.CardBody([
            html.Img(src=dash.get_asset_url("mecanismo.svg"), className="ilustracion",
                     alt="Esquema del mecanismo: la región etiquetada, el núcleo encogido con la regla de DBNet y con C1, "
                         "y la expansión C2 que recupera la región, para un rótulo grande y uno delgado"),
            html.P("Con la regla de DBNet, el núcleo de un rótulo delgado queda de un píxel y se pierde al bajar de "
                   "resolución; C1 atenúa el encogimiento según el grosor g, y C2 expande con la distancia que invierte "
                   "esa misma regla.", className="ilustracion-pie mb-0"),
        ]), className="mb-3"),
        dbc.Row(['''),
        ('''        dcc.Upload(id="upload", children=html.Div(["Arrastre una imagen o ", html.A("seleccione un archivo")]),''',
         '''        dbc.Button("Usar imagen de ejemplo", id="btn-ejemplo", color="primary", outline=True, size="sm",
                   className="mb-2", n_clicks=0),
        html.Small(" Escena sintética propia: un contenedor con un rombo de clase 3 y un panel naranja.",
                   className="text-muted"),
        dcc.Upload(id="upload", children=html.Div(["Arrastre una imagen o ", html.A("seleccione un archivo")]),'''),
        ('''@callback(Output("salida-prediccion", "children"), Input("upload", "contents"), Input("sel-modelo-vivo", "value"),''',
         '''@callback(Output("upload", "contents"), Output("upload", "filename"), Input("btn-ejemplo", "n_clicks"),
          prevent_initial_call=True)
def cargar_ejemplo(_):
    return _EJEMPLO, "ejemplo_contenedor.png"


@callback(Output("salida-prediccion", "children"), Input("upload", "contents"), Input("sel-modelo-vivo", "value"),'''),
        ('''dash.register_page(__name__, path="/modelos", name="Modelos", order=2, title="Modelos | HAZMAT-13")''',
         '''dash.register_page(__name__, path="/modelos", name="Modelos", order=2, title="Modelos | HAZMAT-13")

_RUTA_EJEMPLO = Path(__file__).resolve().parents[1] / "assets" / "ejemplo_contenedor.png"
_EJEMPLO = "data:image/png;base64," + base64.b64encode(_RUTA_EJEMPLO.read_bytes()).decode("ascii")'''),
        ('''import dash
import json''', '''import base64
import dash
import json
from pathlib import Path'''),
    ],
}


def main():
    for rel, pares in CAMBIOS.items():
        p = RAIZ / rel
        s = p.read_bytes().decode("utf-8")
        crlf = "\r\n" in s
        s = s.replace("\r\n", "\n")
        for viejo, nuevo in pares:
            if s.count(viejo) == 0 and nuevo in s:
                print("ya aplicado:", rel, viejo[:50])
                continue
            assert s.count(viejo) == 1, (rel, viejo[:60])
            s = s.replace(viejo, nuevo)
            print("cambiado:", rel, viejo[:50])
        p.write_bytes((s.replace("\n", "\r\n") if crlf else s).encode("utf-8"))


if __name__ == "__main__":
    main()
