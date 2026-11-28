"""Ajustes de forma del tablero a partir de la revisión que compartió Luis (2026-11-28). Solo presentación.

  python scripts/ajustes_forma.py

Se aplican:
  - Contexto: línea de institución sobre el título; indicadores agrupados por contexto (dimensión del estudio, prueba
    del E2, validación del E3) para no mezclar cifras de prueba y de validación; glosario de métricas; enlaces a los
    repositorios en la tarjeta de autores.
  - Modelos, benchmark: el gráfico de Dice con IC va antes de la tabla; la tabla tiene un selector de vista
    (desempeño, estabilidad, eficiencia, completa) para no desplazarse a lo ancho.
  - Tabla: el test del original se rotula "sin evaluar" (distinto de "n/d", que es "no medido").
  - Validación estadística: tarjeta con pregunta, H0, H1, evidencia e interpretación.
Se descartan (ver el commit): otra paleta, foto real en la portada (licencia), ocho páginas, modo sustentación, modo
oscuro y galería con fotografías del conjunto en el sitio público. Idempotente.
"""
import re
from pathlib import Path

RAIZ = Path(__file__).resolve().parents[1]

KPIS_NUEVOS = '''        html.Div([
            html.Div("Dimensión del estudio", className="grupo-kpi"),
            dbc.Row([
                dbc.Col(dbc.Card(dbc.CardBody([html.Div("Imágenes elegibles", className="kpi-etiqueta"),
                                               html.Div(D.fmt_miles(sum(pi.values())), className="kpi-valor"),
                                               html.Small("de 1.685 fotografías")])), md=6, className="mb-2"),
                dbc.Col(dbc.Card(dbc.CardBody([html.Div("Corridas del E2", className="kpi-etiqueta"),
                                               html.Div(f"{len(D.redes())} × 5", className="kpi-valor"),
                                               html.Small("redes × semillas")])), md=6, className="mb-2"),
            ]),
        ], className="col-lg-4 mb-3"),
        html.Div([
            html.Div("Resultados en prueba · E2", className="grupo-kpi"),
            dbc.Row([
                dbc.Col(dbc.Card(dbc.CardBody([html.Div("Mejor Dice", className="kpi-etiqueta"),
                                               html.Div(D.fmt(best.dice_test), className="kpi-valor"),
                                               html.Small(best.nombre)])), md=6, className="mb-2"),
                dbc.Col(dbc.Card(dbc.CardBody([html.Div("Baseline clásico", className="kpi-etiqueta"),
                                               html.Div(D.fmt(base.dice_test), className="kpi-valor"),
                                               html.Small("referente, fuera de la familia")])), md=6, className="mb-2"),
            ]),
        ], className="col-lg-4 mb-3"),
        html.Div([
            html.Div("Modelo original · E3 (validación)", className="grupo-kpi"),
            dbc.Row([
                dbc.Col(dbc.Card(dbc.CardBody([html.Div("Dice UNet-AT", className="kpi-etiqueta"),
                                               html.Div(D.fmt(D.fila("original").dice_val), className="kpi-valor"),
                                               html.Small("10 semillas; test sin evaluar")])), md=6, className="mb-2"),
                dbc.Col(dbc.Card(dbc.CardBody([html.Div("Diferencia con su base", className="kpi-etiqueta"),
                                               html.Div(f"{validacion.resumen()['media_d']:+.4f}".replace(".", ",").replace("-", "−"), className="kpi-valor"),
                                               html.Small("pareada por semilla")])), md=6, className="mb-2"),
            ]),
        ], className="col-lg-4 mb-3"),
'''

GLOSARIO = '''    glosario = ui.tarjeta(
        "Glosario de métricas",
        _tabla([
            ["Dice", "2·|A∩B| / (|A| + |B|) entre la máscara predicha A y la real B; 1 es coincidencia perfecta"],
            ["IoU", "|A∩B| / |A∪B|; más severo que Dice con los errores (IoU = Dice / (2 − Dice))"],
            ["Dice por grupo", "promedio por imagen, luego dentro de cada grupo de fotos casi iguales, luego sobre grupos"],
            ["IC 95 % (grupos)", "intervalo bootstrap que remuestrea los 122 grupos de prueba, no las imágenes"],
            ["DE semillas", "desviación estándar entre corridas que solo cambian la semilla aleatoria"],
            ["ECE", "error de calibración esperado: distancia entre la probabilidad predicha y la frecuencia observada"],
            ["HD95", "percentil 95 de la distancia entre los bordes predicho y real, en píxeles"],
            ["Holm", "ajuste de los p-valores por comparaciones múltiples que controla el error de familia"],
            ["δ de Cliff", "probabilidad de que un modelo supere al otro menos la inversa; |δ| ≥ 0,147 es efecto pequeño"],
            ["MDD", "diferencia mínima detectable con la potencia y el número de semillas del diseño"],
        ], ["Término", "Qué mide"]),
    )

'''

VISTAS = '''VISTAS_TABLA = {
    "desempeno": ["Red", "Familia", "Dice test", "IC 95 % (grupos)", "IoU test", "Dice val.", "Tipo"],
    "estabilidad": ["Red", "Familia", "Dice test", "DE semillas", "IC 95 % (grupos)", "Dice val.", "Tipo"],
    "eficiencia": ["Red", "Familia", "Dice test", "Parámetros", "GFLOPs", "Latencia CPU 1 hilo (ms)",
                   "Latencia CPU 6 hilos (ms)", "Latencia GPU (ms)", "Tipo"],
}


@callback(Output("tabla-modelos", "columns"), Input("vista-tabla", "value"))
def cambiar_vista(vista):
    cols = columnas_tabla()
    if vista in VISTAS_TABLA:
        orden = VISTAS_TABLA[vista]
        cols = sorted([c for c in cols if c["id"] in orden], key=lambda c: orden.index(c["id"]))
    return cols


def layout():'''

CAMBIOS = {
    "pages/contexto.py": [
        ('''        html.H1("Segmentación de rótulos de mercancías peligrosas", className="mt-3"),''',
         '''        html.Div("Deep Learning · Maestría en Estadística Aplicada · Universidad del Norte · 2026",
                 className="antetitulo mt-3"),
        html.H1("Segmentación de rótulos de mercancías peligrosas"),'''),
        ('''        dbc.Row([dbc.Col(problema, lg=6), dbc.Col(ficha, lg=6)]),
        dbc.Row([dbc.Col(preguntas, lg=12)]),''',
         '''        dbc.Row([dbc.Col(problema, lg=6), dbc.Col(ficha, lg=6)]),
        dbc.Row([dbc.Col(preguntas, lg=7), dbc.Col(glosario, lg=5)]),'''),
        ('''    limites = ui.tarjeta(''', GLOSARIO + '''    limites = ui.tarjeta('''),
        ('''                                    html.P("Autores: Daniel Carbonó y Luis Pérez.", className="mb-1"),''',
         '''                                    html.P("Autores: Daniel Carbonó y Luis Pérez.", className="mb-1"),
                                    html.P(["Código del proyecto: ",
                                            html.A("luisperez03/Deep_Learning_IMO",
                                                   href="https://github.com/luisperez03/Deep_Learning_IMO")],
                                           className="mb-1"),
                                    html.P(["Código del tablero: ",
                                            html.A("ddcarbono/hazmat13-e3", href="https://github.com/ddcarbono/hazmat13-e3")],
                                           className="mb-1"),'''),
    ],
    "pages/modelos.py": [
        ('''def layout():''', VISTAS),
        ('''        ui.seccion("Benchmark de diez redes (E2)", "Resultados de prueba con cinco semillas; el original solo tiene validación."),
        tabla,''',
         '''        ui.seccion("Benchmark de diez redes (E2)", "Resultados de prueba con cinco semillas; el original solo tiene validación."),
        ui.grafico("g-dice-ic", plots.fig_dice_ic(red, base)),
        ui.interpretacion("Los intervalos de las cuatro primeras redes se solapan ampliamente: el orden de sus medias no "
                          "establece diferencias claras. El baseline clásico queda por debajo de las diez redes."),
        html.H5("Tabla detallada", className="mt-3"),
        dbc.RadioItems(id="vista-tabla", inline=True, value="desempeno", className="mb-2",
                       options=[{"label": "Desempeño", "value": "desempeno"},
                                {"label": "Estabilidad", "value": "estabilidad"},
                                {"label": "Eficiencia", "value": "eficiencia"},
                                {"label": "Completa", "value": "completa"}]),
        tabla,'''),
        ('''        dbc.Row([
            dbc.Col([ui.grafico("g-dice-ic", plots.fig_dice_ic(red, base)),
                     ui.interpretacion("Los intervalos de las cuatro primeras redes se solapan ampliamente: el orden de sus medias no "
                                       "establece diferencias claras. El baseline clásico queda por debajo de las diez redes.")],
                    lg=12),
        ], className="mt-3"),
''', ''),
        ('''                if orig:
                    return "pendiente"''', '''                if orig:
                    return "sin evaluar"'''),
        ('''"IC 95 % (grupos)": "pendiente" if orig else''', '''"IC 95 % (grupos)": "sin evaluar" if orig else'''),
        ('''        ui.seccion("Validación estadística del original", "Diez semillas por brazo; mejor Dice de validación por corrida."),
        kpis,''',
         '''        ui.seccion("Validación estadística del original", "Diez semillas por brazo; mejor Dice de validación por corrida."),
        ui.tarjeta("Contraste en validación",
                   _tabla_simple([
                       ["Pregunta", "¿C1 + C2 cambian el mejor Dice de validación de la base DBNet con la misma receta y semillas?"],
                       ["H0", "La mediana de la diferencia UNet-AT − base, pareada por semilla, es 0"],
                       ["H1", "La mediana es distinta de 0 (bilateral)"],
                       ["Prueba", "Wilcoxon de rangos con signo, exacto (n = 10); IC 95 % bootstrap de la media"],
                       ["Evidencia", f"Δ medio {D.fmt(s['media_d'])}; IC 95 % {D.fmt(lo)} a {D.fmt(hi)}; "
                                     f"p = {D.fmt(s['p_wilcoxon'], 3)}; la base gana en {s['n'] - s['gana_at']} de {s['n']}"],
                       ["Interpretación", "Se rechaza H0: en validación UNet-AT rinde menos que su base. No decide la "
                                          "hipótesis registrada, que se evalúa en el tercil chico de prueba."],
                   ])),
        html.Div(className="mb-3"),
        kpis,'''),
        ('''def original_layout():''', '''def _tabla_simple(filas):
    return dbc.Table(html.Tbody([html.Tr([html.Th(a, style={"width": "18%"}), html.Td(b)]) for a, b in filas]),
                     bordered=False, hover=True, size="sm", className="tabla-simple mb-0")


def original_layout():'''),
    ],
    "tests/test_dashboard.py": [
        ('''assert por_red["Modelo original"]["Dice test"] == "pendiente"''',
         '''assert por_red["Modelo original"]["Dice test"] == "sin evaluar"'''),
    ],
}

CSS_EXTRA = """.antetitulo { font-size: .8rem; letter-spacing: .08em; text-transform: uppercase; color: var(--oro); font-weight: 700; }
.grupo-kpi { font-size: .75rem; letter-spacing: .06em; text-transform: uppercase; color: var(--verde); font-weight: 700;
  border-bottom: 2px solid var(--oro); margin-bottom: .5rem; padding-bottom: .15rem; }
"""


def reemplazar_kpis(s):
    ini = s.index('''        dbc.Row([
            dbc.Col(dbc.Card(dbc.CardBody([html.Div("Mejor Dice de prueba"''')
    fin = s.index('''        dbc.Row([dbc.Col(problema, lg=6)''')
    return s[:ini] + "        dbc.Row([\n" + KPIS_NUEVOS + "        ]),\n" + s[fin:]


def main():
    for rel, pares in CAMBIOS.items():
        p = RAIZ / rel
        s = p.read_bytes().decode("utf-8")
        crlf = "\r\n" in s
        s = s.replace("\r\n", "\n")
        if rel == "pages/contexto.py" and 'html.Div("Mejor Dice de prueba"' in s:
            s = reemplazar_kpis(s)
            print("cambiado: indicadores agrupados")
        for viejo, nuevo in pares:
            if s.count(viejo) == 0 and (nuevo and nuevo in s or not nuevo):
                print("ya aplicado:", rel, viejo[:50])
                continue
            assert s.count(viejo) == 1, (rel, viejo[:60])
            s = s.replace(viejo, nuevo)
            print("cambiado:", rel, viejo[:50])
        p.write_bytes((s.replace("\n", "\r\n") if crlf else s).encode("utf-8"))
    css = RAIZ / "assets" / "style.css"
    t = css.read_text(encoding="utf-8")
    if ".antetitulo" not in t:
        css.write_text(t + CSS_EXTRA, encoding="utf-8", newline="\n")
        print("cambiado: assets/style.css")


if __name__ == "__main__":
    main()
