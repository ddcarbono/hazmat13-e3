"""Resultados históricos, comparación visual de test e inferencia local verificada."""
import base64
import dash
import json
from pathlib import Path
import dash_bootstrap_components as dbc
import numpy as np
from dash import Input, Output, State, callback, dash_table, dcc, html
from dash.dash_table.Format import Format, Group, Scheme

from src import data as D
from src import inference, plots, ui, comparador_test, validacion, formulacion

dash.register_page(__name__, path="/modelos", name="Modelos", order=2, title="Modelos | HAZMAT-13")

_RUTA_EJEMPLO = Path(__file__).resolve().parents[1] / "assets" / "ejemplo_contenedor.png"
_EJEMPLO = "data:image/png;base64," + base64.b64encode(_RUTA_EJEMPLO.read_bytes()).decode("ascii")


def _num(dec, miles=False):
    f = Format(precision=dec, scheme=Scheme.fixed, decimal_delimiter=",")
    return f.group(Group.yes).groups(3).group_delimiter(".") if miles else f


def datos_tabla() -> list[dict]:
    """Filas de la DataTable, leidas de la tabla maestra. Los valores ausentes se rotulan, no se dejan en blanco."""
    filas = []
    for _, r in D.tabla_maestra().iterrows():
        orig = r.tipo == "original"
        base = r.tipo == "baseline"

        def v(x, dec=None, ausente="n/d"):
            if x != x:  # NaN
                if orig:
                    return "sin evaluar"
                return ausente
            return round(float(x), dec) if dec is not None else x

        fila = {
            "Red": r.nombre, "Familia": r.familia,
            "Dice test": v(r.dice_test, 4), "DE semillas": v(r.de_semillas, 4),
            "IC 95 % (grupos)": "sin evaluar" if orig else f"{D.fmt(r.ic95_inf)} a {D.fmt(r.ic95_sup)}",
            "Dice val.": v(r.dice_val, 4), "IoU test": v(r.iou_test, 4, "n/d (no medido)"),
            "Parámetros": v(r.parametros, 0, "n/d"), "GFLOPs": v(r.gflops, 2, "n/d"),
            "Latencia CPU 1 hilo (ms)": v(r.lat_cpu1_ms, 1, "n/d (requiere CUDA)" if r.modelo == "vmunet" else "n/d"),
            "Latencia CPU 6 hilos (ms)": v(r.lat_cpu6_ms, 1, "n/d (requiere CUDA)" if r.modelo == "vmunet" else "n/d"),
            "Latencia GPU (ms)": v(r.lat_cuda_ms, 2, "n/d"),
            "Tipo": "Original" if orig else ("Referente" if base else "Red del E2"),
        }
        filas.append(fila)
    return filas


def columnas_tabla() -> list[dict]:
    num = {"Dice test": 4, "DE semillas": 4, "Dice val.": 4, "IoU test": 4, "GFLOPs": 2, "Latencia CPU 1 hilo (ms)": 1,
           "Latencia CPU 6 hilos (ms)": 1, "Latencia GPU (ms)": 2}
    cols = []
    for c in ["Red", "Familia", "Dice test", "DE semillas", "IC 95 % (grupos)", "Dice val.", "IoU test", "Parámetros", "GFLOPs",
              "Latencia CPU 1 hilo (ms)", "Latencia CPU 6 hilos (ms)", "Latencia GPU (ms)", "Tipo"]:
        d = {"name": c, "id": c}
        if c in num:
            d.update(type="numeric", format=_num(num[c]))
        elif c == "Parámetros":
            d.update(type="numeric", format=_num(0, miles=True))
        else:
            d.update(type="text")
        cols.append(d)
    return cols


VISTAS_TABLA = {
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


def layout():
    red = D.redes()
    base = D.fila("baseline_clasico")
    cd = D.meta_tabla()["nemenyi_cd"]
    opciones = [{"label": n, "value": m} for m, n in zip(red.modelo, red.nombre)]
    if inference.metadatos("original").get("estado") == "ok":   # UNet-AT v1 (semilla 11) con su posproceso congelado
        opciones.append({"label": "Modelo original (UNet-AT v1)", "value": "original"})
    meta = D.meta_tabla()

    tabla = dash_table.DataTable(
        id="tabla-modelos", data=datos_tabla(), columns=columnas_tabla(), sort_action="native", filter_action="native",
        sort_mode="multi", page_size=12, style_table={"overflowX": "auto"},
        style_cell={"fontFamily": "inherit", "fontSize": "13px", "padding": "6px 10px", "textAlign": "left",
                    "minWidth": "90px", "maxWidth": "240px", "whiteSpace": "normal"},
        style_header={"fontWeight": "700", "backgroundColor": "#F2EFE6", "borderBottom": "2px solid #405731"},
        style_data_conditional=[
            {"if": {"filter_query": '{Tipo} = "Referente"'}, "fontStyle": "italic", "backgroundColor": "#F7F7F7"},
            {"if": {"filter_query": '{Tipo} = "Original"'}, "fontStyle": "italic", "backgroundColor": "#F6ECE6",
             "borderLeft": "4px solid #8C4A2D"},
        ],
        tooltip_header={"DE semillas": "Desviación estándar entre semillas (cinco por red en el E2; diez en el original)", "GFLOPs": "Contador de operadores de PyTorch, entrada 1×3×256×256"},
    )

    prediccion = ui.tarjeta(
        "Predicción en vivo",
        html.P("Cargue una fotografía PNG o JPG de hasta 5 MB. La imagen se procesa en memoria y no se almacena.", className="small"),
        dcc.Dropdown(id="sel-modelo-vivo", options=opciones, value="fcn", clearable=False, className="mb-2"),
        dbc.Button("Usar imagen de ejemplo", id="btn-ejemplo", color="primary", outline=True, size="sm",
                   className="mb-2", n_clicks=0),
        html.Small(" Escena sintética propia: un contenedor con un rombo de clase 3 y un panel naranja.",
                   className="text-muted"),
        dcc.Upload(id="upload", children=html.Div(["Arrastre una imagen o ", html.A("seleccione un archivo")]),
                   className="zona-carga", multiple=False, accept="image/png,image/jpeg"),
        dbc.Checklist(id="sel-atribucion", options=[{"label": " Explicar la predicción (mapa de oclusión; hasta 40 s en el servidor gratuito)",
                                                       "value": "oclusion"}], value=[], switch=True, className="mt-2 small"),
        dcc.Loading(html.Div(id="salida-prediccion", className="mt-3")),
    )

    diagnostico = ui.tarjeta(
        "Diagnóstico por caso",
        dbc.Row([
            dbc.Col([html.Label("Redes a comparar (hasta 5)", htmlFor="sel-diag"),
                     dcc.Dropdown(id="sel-diag", options=opciones, value=["transunet_2d", "fcn", "segformer_b0"], multi=True)], md=8),
            dbc.Col([html.Label("Partición", htmlFor="sel-split"),
                     dcc.Dropdown(id="sel-split", options=[{"label": "Prueba", "value": "test"}, {"label": "Validación", "value": "val"}],
                                  value="test", clearable=False)], md=4),
        ], className="mb-2"),
        dbc.Row([dbc.Col([ui.grafico("g-dice-caso"), ui.interpretacion("", "t-dice-caso")], lg=6),
                 dbc.Col([ui.grafico("g-dice-area"), ui.interpretacion("", "t-dice-area")], lg=6)]),
        html.H6("Diez imágenes con menor Dice (primera red seleccionada)", className="mt-2"),
        html.Div(id="peores"),
        html.H6("Ejemplos de máscaras", className="mt-3"),
        html.P(["Consulta la imagen, la máscara real y las predicciones en el ",
                html.A("comparador aleatorio de test", href="#comparador-test"), " de esta página."]),
    )

    benchmark = html.Div([
        ui.seccion("Benchmark de diez redes (E2)", "Resultados de prueba con cinco semillas. El test del original está en la "
                   "pestaña 3; el de los rivales con diez semillas está pendiente."),
        ui.grafico("g-dice-ic", plots.fig_dice_ic(red, base)),
        ui.interpretacion("Los intervalos de las cuatro primeras redes se solapan ampliamente: el orden de sus medias no "
                          "establece diferencias claras. El baseline clásico queda por debajo de las diez redes."),
        formulacion.formula_dice(),
        html.H5("Tabla detallada", className="mt-3"),
        dbc.RadioItems(id="vista-tabla", inline=True, value="desempeno", className="mb-2",
                       options=[{"label": "Desempeño", "value": "desempeno"},
                                {"label": "Estabilidad", "value": "estabilidad"},
                                {"label": "Eficiencia", "value": "eficiencia"},
                                {"label": "Completa", "value": "completa"}]),
        tabla,
        html.Small("Dice de etiqueta, promediado por imagen, grupo y semilla. IC95 remuestreando 122 grupos con semillas fijas. "
                   "Latencia: mediana con lote 1 y entrada 256 × 256 en CPU AMD Ryzen 5 PRO 6650U y en GPU; no es un benchmark de FPS. "
                   f"Tabla maestra generada el {meta['generado']}.", className="text-muted d-block mt-1"),
        dbc.Row([
            dbc.Col([ui.grafico("g-pareto", plots.fig_pareto(red)),
                     ui.interpretacion("Solo TransUNet y la FCN compacta no están dominadas: la FCN logra casi el mismo Dice con "
                                       "unas 1.460 veces menos parámetros. Es una estimación puntual, sin dominancia estadística.")], lg=6),
            dbc.Col([ui.grafico("g-cd", plots.fig_cd(red, cd)),
                     ui.interpretacion(f"Dos redes con rangos medios a menos de CD = {D.fmt(cd, 2)} no se distinguen según Nemenyi al 5 %, "
                                       "bajo bloques independientes. No equivale al contraste de medias contra FCN.")], lg=6),
        ], className="mt-3"),
        dbc.Row([dbc.Col([ui.grafico("g-limitacion", plots.fig_limitacion(D.limitacion_area())),
                          ui.interpretacion("El gráfico compara el Dice por tamaño en validación. La sensibilidad a los rótulos "
                                            "pequeños motiva el modelo original; su magnitud varía entre redes.")], lg=12)]),
    ])

    vivo = html.Div([
        ui.seccion("Predicción en vivo y diagnóstico"),
        dbc.Alert('FCN y U-Net en vivo usan la arquitectura a0498 seleccionada posteriormente; SegNet tiene un respaldo fuera de la aplicación. '
                  'La tabla de prueba anterior corresponde a las arquitecturas históricas. '
                  'La nueva selección se informa abajo por validación, sin atribuirle resultados de test antiguos.', color='info'),
        dash_table.DataTable(data=D.tabla_artefactos(),
                             columns=[{'name': c, 'id': c} for c in ['Modelo', 'Arquitectura', 'Semilla',
                                      'Dice val. media 5 semillas', 'Dice val. artefacto', 'Estado']],
                             style_table={'overflowX': 'auto'}, style_cell={'padding': '6px', 'textAlign': 'left'}),
        dbc.Row([dbc.Col(prediccion, lg=5), dbc.Col(diagnostico, lg=7)], className="mt-3"),
        comparador_layout(),
    ])

    return html.Div([
        html.H1("Modelos", className="mt-3"),
        html.P("Benchmark de diez redes, modelo original UNet-AT, su validación estadística y la predicción en vivo.",
               className="lead"),
        dbc.Tabs([
            dbc.Tab(benchmark, label="1. Benchmark", tab_id="tab-benchmark"),
            dbc.Tab(original_layout(), label="2. Modelo original", tab_id="tab-original"),
            dbc.Tab(validacion_layout(), label="3. Validación estadística", tab_id="tab-validacion"),
            dbc.Tab(vivo, label="4. Predicción en vivo", tab_id="tab-vivo"),
        ], id="tabs-modelos", active_tab="tab-benchmark", className="mt-2 mb-3"),
    ])


def _tabla_simple(filas):
    return dbc.Table(html.Tbody([html.Tr([html.Th(a, style={"width": "18%"}), html.Td(b)]) for a, b in filas]),
                     bordered=False, hover=True, size="sm", className="tabla-simple mb-0")


def original_layout():
    return html.Div([
        ui.seccion("Modelo original: UNet-AT", "Esqueleto de la U-Net compacta con la representación de DBNet y dos reglas propias."),
        dbc.Card(dbc.CardBody([
            html.Img(src=dash.get_asset_url("mecanismo.svg"), className="ilustracion",
                     alt="Esquema del mecanismo: la región etiquetada, el núcleo encogido con la regla de DBNet y con C1, "
                         "y la expansión C2 que recupera la región, para un rótulo grande y uno delgado"),
            html.P("Con la regla de DBNet, el núcleo de un rótulo delgado queda de un píxel y se pierde al bajar de "
                   "resolución; C1 atenúa el encogimiento según el grosor g, y C2 expande con la distancia que invierte "
                   "esa misma regla.", className="ilustracion-pie mb-0"),
        ]), className="mb-3"),
        dbc.Row([
            dbc.Col(ui.tarjeta("Qué cambia",
                html.Ul([
                    html.Li("Base: U-Net compacta del E2 (16, 32 y 64 canales), desde cero, con las cabezas de probabilidad P "
                            "y umbral T de DBNet y la binarización B = σ(k(P − T)), k = 50."),
                    html.Li(["C1, encogimiento atenuado por grosor: el núcleo de un rótulo delgado se encoge menos, para que "
                             "no quede más fino que el paso del mapa más profundo (g0 = 4 px)."]),
                    html.Li("C2, expansión consistente: en inferencia, la distancia de expansión se obtiene como punto fijo "
                            "de la misma regla que encogió el núcleo, sin cabeza adicional."),
                    html.Li("118.290 parámetros: 17 más que la U-Net compacta, para que una ventaja no venga de capacidad."),
                ], className="mb-0")), lg=6),
            dbc.Col(ui.tarjeta("Hipótesis congelada (e3-protocolo-v2)",
                html.P("C1 hace que el núcleo de los rótulos pequeños no sea más delgado que el paso del mapa más profundo, "
                       "y C2 evita que eso cueste borde. UNet-AT sube el Dice por grupo de su base en el tercil chico de "
                       "test en al menos δ = 0,02 (H1a) sin bajarlo más de δ en los 122 grupos (H1b)."),
                html.P("Se refuta si falla H1a o H1b. En test fallan las dos: la hipótesis queda refutada "
                       "(pestaña 3).", className="text-muted small mb-0")),
                lg=6),
        ]),
        html.Div(ui.tarjeta("Formulación", formulacion.tarjeta_formulacion()), className="mt-3"),
        avance_colab_layout(),
        ui.grafico("g-curvas-original", validacion.fig_curvas()),
        ui.interpretacion("Las dos curvas usan la misma receta y las mismas semillas. Casi coinciden en las primeras "
                          "épocas; la separación aparece después, cuando la base alcanza máximos más altos."),
    ])


def validacion_layout():
    s = validacion.resumen()
    lo, hi = s["ic95"]
    tarjetas = [("Δ medio (UNet-AT − base)", f"{s['media_d']:+.4f}".replace(".", ","), f"{s['n']} semillas pareadas"),
                ("IC 95 % bootstrap", f"[{lo:+.3f}; {hi:+.3f}]".replace(".", ","), "remuestreo de semillas"),
                ("Wilcoxon exacto", f"p = {s['p_wilcoxon']:.3f}".replace(".", ","), f"W+ = {s['w_mas']:.0f}; bilateral"),
                ("Semillas a favor", f"{s['gana_at']} de {s['n']}", f"dz = {s['dz']:.2f}".replace(".", ","))]
    kpis = dbc.Row([dbc.Col(dbc.Card(dbc.CardBody([html.Div(t, className="kpi-etiqueta"), html.Div(v, className="kpi-valor"),
                                                   html.Small(c)])), md=3, sm=6, className="mb-3") for t, v, c in tarjetas])
    no_inf = "cumple" if s["ic90_inf"] > -0.02 else "no cumple"
    return html.Div([
        test_original_layout(),
        ui.seccion("Validación estadística del original", "Diez semillas por brazo; mejor Dice de validación por corrida."),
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
        kpis,
        dbc.Row([dbc.Col(ui.grafico("g-pareadas", validacion.fig_pareadas()), lg=6),
                 dbc.Col(ui.grafico("g-diferencias", validacion.fig_diferencias()), lg=6)]),
        ui.interpretacion(
            f"UNet-AT queda por debajo de su base en {s['n'] - s['gana_at']} de las {s['n']} semillas: Δ medio "
            f"{D.fmt(s['media_d'])}, con IC 95 % de "
            f"{D.fmt(lo)} a {D.fmt(hi)} y Wilcoxon exacto p = {D.fmt(s['p_wilcoxon'], 3)}. El límite inferior del IC 90 % "
            f"({D.fmt(s['ic90_inf'])}) {no_inf} el margen de no inferioridad −0,02. En validación, el original rinde "
            "menos que su base en conjunto; el contraste preregistrado (tercil chico, por grupo, en test, abajo) confirma "
            "esta lectura."),
        dbc.Alert("Unidad de análisis: la semilla. La validación sirvió para elegir la época de cada corrida, así que estas "
                  "cifras son optimistas para ambos brazos por igual; no sustituyen la evaluación en test.",
                  color="light", className="py-2"),
        ui.seccion("Potencia del diseño con 10 semillas",
                   "Calculada antes de entrenar (experiments/potencia_e3.py), con las cinco semillas del E2 y la U-Net "
                   "compacta como esqueleto."),
        dash_table.DataTable(data=validacion.tabla_potencia(),
                             columns=[{"name": c, "id": c} for c in validacion.tabla_potencia()[0]],
                             sort_action="native", style_table={"overflowX": "auto"},
                             style_cell={"padding": "6px", "textAlign": "left", "fontSize": "13px"},
                             style_header={"fontWeight": "700", "backgroundColor": "#F2EFE6"}),
        ui.interpretacion("MDD: diferencia mínima detectable con α ajustado por Holm (peor caso, z = 2,807) y potencia 0,90. "
                          "Con 10 semillas, varios contrastes no alcanzan la potencia pedida: un resultado no significativo "
                          "se lee como ausencia de evidencia, no como evidencia de ausencia."),
    ])


def avance_colab_layout():
    path=D.DATA_DIR/'avance_colab.json'
    if not path.exists():return ui.pendiente('Resultados de Colab aún no integrados.')
    report=json.loads(path.read_text(encoding='utf-8'))
    names={'unetat_dbnet':'Base DBNet / U-Net','unetat_dbnet_at':'UNet-AT (original)',
           'segformer_b0':'SegFormer-B0 corregido','fcn_a0498':'FCN compacta a0498',
           'unet_a0498':'U-Net compacta a0498','segnet_a0498':'SegNet compacta a0498',
           'transunet_2d':'TransUNet','pidnet_s':'PIDNet-S','vmunet':'VM-UNet','segnext_t':'SegNeXt-T',
           'deeplabv3plus':'DeepLabv3+ R18','unetplusplus':'U-Net++ R18'}
    rows=[{'Modelo':names.get(r['modelo'],r['modelo']), 'Corridas':f"{r['n']}/{r['esperadas']}",
           'Dice validación':D.fmt(r['media'],4),'DE semillas':D.fmt(r['de'],4),
           'Estado':r['estado'], '_m':r['media']} for r in report['resumen']]
    t=_test_original()
    if t:
        rows.append({'Modelo':'t4 (exploratorio, posterior a validación)','Corridas':'10/10',
                     'Dice validación':D.fmt(t['val_t4']['media'],4),'DE semillas':D.fmt(t['val_t4']['de'],4),
                     'Estado':'exploratorio','_m':t['val_t4']['media']})
        if 'val_v3' in t:
            rows.append({'Modelo':'UNet-AT v3 (enmienda, posterior a validación)','Corridas':'10/10',
                         'Dice validación':D.fmt(t['val_v3']['media'],4),'DE semillas':D.fmt(t['val_v3']['de'],4),
                         'Estado':'exploratorio','_m':t['val_v3']['media']})
    rows=[{k:v for k,v in r.items() if k!='_m'} for r in sorted(rows, key=lambda r: -r['_m'])]
    return ui.tarjeta('Avance verificado de Colab',
        html.P(f"Corte de la campaña: {report['corridas']} corridas verificadas (huella de la configuración y SHA-256 "
               'del mejor checkpoint, verificadas por el arnés de la campaña). Campaña completa: doce modelos con diez semillas '
               'cada uno; en los rivales del E2, las semillas 11 a 71 son las del benchmark y las 89 a 107 se '
               'entrenaron en el E3 con la misma receta. Valores de mejor validación por corrida, no resultados de test; '
               'el test del original está en la pestaña 3. t4 (50 épocas y reducción de la tasa de aprendizaje) se '
               'eligió después de ver validación y se declaró antes de abrir test.'),
        html.Small('Compactas a0498: las semillas 11 a 71 sirvieron para elegir la arquitectura y las 89 a 107 se '
                   'entrenaron después con la misma receta. Las nuevas rinden menos (sesgo de selección esperado): '
                   'la media de diez semillas es la cifra que se usa.', className='text-muted d-block mb-2'),
        dash_table.DataTable(data=rows,columns=[{'name':k,'id':k} for k in rows[0]],
                             style_table={'overflowX':'auto'},style_cell={'padding':'9px','textAlign':'left'}),
        dbc.Alert(f"UNet-AT − base: {'−' if report['diferencia_val_at_menos_base'] < 0 else '+'}{D.fmt(abs(report['diferencia_val_at_menos_base']))} de Dice medio en validación. "
                  'Validación no respalda una mejora global del original, y el test lo confirma (pestaña 3).',
                  color='info',className='mt-3'),
        html.A('Ficha de modelos y limitaciones',href=D.MODEL_CARD_URL))


def _test_original():
    path = D.DATA_DIR / 'test_original.json'
    return json.loads(path.read_text(encoding='utf-8')) if path.exists() else None


def _ic(par):
    return f"[{D.fmt(par[0])}; {D.fmt(par[1])}]".replace("-", "−")


def _d(x):
    return D.fmt(x).replace("-", "−") if x < 0 else "+" + D.fmt(x)


def test_original_layout():
    t = _test_original()
    if not t:
        return ui.pendiente('Test del original aún no evaluado.')
    estilo = dict(style_table={'overflowX': 'auto'}, style_cell={'padding': '7px', 'textAlign': 'left', 'fontSize': '13px'},
                  style_header={'fontWeight': '700', 'backgroundColor': '#F2EFE6'})
    modelos = [{'Modelo': m['nombre'], 'Dice por grupo (122)': D.fmt(m['dice']),
                f"Tercil chico ({t['n_tercil_chico']})": D.fmt(m['dice_chico'])} for m in t['modelos']]
    h1a, h1b = t['H1a'], t['H1b']
    nombres = {'C1': 'C1 (cabeza auxiliar)', 'C2a': 'C2a (expansión consistente)', 'C2b': 'C2b (inglete)',
               'C1xC2a': 'C1 × C2a', 'C1xC2b': 'C1 × C2b', 'C2axC2b': 'C2a × C2b', 'C1xC2axC2b': 'C1 × C2a × C2b'}
    efectos = [{'Efecto': nombres[k], 'Estimación': _d(e['efecto']), 'IC 95 %': _ic(e['ic95'])}
               for k, e in t['efectos'].items()]
    okr, t4 = t['okr'], t['t4_menos_v1']
    sec = t.get('secundarias_v1')
    return html.Div([
        ui.seccion("Test del original: evaluación única",
                   "Protocolo congelado §5, §6 y §8. Cada corrida se evaluó una sola vez y cada checkpoint del "
                   "original reprodujo antes su Dice de validación; las cien de los rivales se evaluaron en Colab "
                   "con el arnés de la campaña."),
        dash_table.DataTable(data=modelos, columns=[{'name': k, 'id': k} for k in modelos[0]], **estilo),
        html.Div(className="mb-3"),
        ui.tarjeta("Hipótesis preregistrada: refutada" if t['refutada'] else "Hipótesis preregistrada: se sostiene",
            _tabla_simple([
                ["H1a", f"Tercil chico, UNet-AT − base: d = {_d(h1a['media_d'])}, IC 95 % {_ic(h1a['ic95'])}; "
                        f"p Wilcoxon {D.fmt(h1a['p_wilcoxon'], 3)}, bootstrap {D.fmt(h1a['p_bootstrap'], 3)}, "
                        f"t {D.fmt(h1a['p_t'], 3)}. Pedía d ≥ 0,02 con IC > 0: "
                        f"{'cumple' if h1a['cumple'] else 'no cumple'}."],
                ["H1b", f"Los 122 grupos: d = {_d(h1b['media_d'])}, IC 90 % {_ic(h1b['ic90'])}. Pedía límite "
                        f"inferior > −0,02: {'cumple' if h1b['cumple'] else 'no cumple'}."],
                ["Lectura", "La combinación completa no mejora a su base en los rótulos pequeños y queda algo por "
                            "debajo en el conjunto."],
            ] + ([["HD95", f"Tercil chico, UNet-AT − base: {_d(sec['prediccion_hd95']['media_d'])} px, IC 95 % "
                           f"{_ic(sec['prediccion_hd95']['ic95'])}. La predicción «el HD95 del tercil chico baja» "
                           f"{'se cumple' if sec['prediccion_hd95']['cumplida'] else 'falla'}."]] if sec else []))),
        html.Div(className="mb-3"),
        dbc.Row([
            dbc.Col(ui.tarjeta("Ablación 2³: efectos sobre el Dice por grupo",
                dash_table.DataTable(data=efectos, columns=[{'name': k, 'id': k} for k in efectos[0]], **estilo),
                html.Small("Efecto principal: media de las celdas con la pieza menos media sin ella. IC 95 % "
                           "bootstrap por grupos (10.000 réplicas, semilla 20261130).", className="text-muted")), lg=7),
            dbc.Col(ui.tarjeta("Qué pieza funciona",
                html.P(f"C2 frente a OKR (la expansión estándar de DBNet): {_d(okr['todos']['media_d'])} en los 122 grupos "
                       f"(IC 95 % {_ic(okr['todos']['ic95'])}) y {_d(okr['tercil_chico']['media_d'])} en el tercil chico "
                       f"(IC 95 % {_ic(okr['tercil_chico']['ic95'])})."),
                html.P(f"C2a ayuda ({_d(t['efectos']['C2a']['efecto'])}); C1 ({_d(t['efectos']['C1']['efecto'])}) y el "
                       f"inglete C2b ({_d(t['efectos']['C2b']['efecto'])}) restan."),
                html.P(f"t4 − v1 (exploratorio): {_d(t4['media_d'])}, IC 95 % {_ic(t4['ic95'])}. Más épocas y la "
                       "reducción de la tasa mejoran a UNet-AT, pero también a su base:"),
                html.P(f"t4 − base_t4, misma receta: {_d(t['t4_menos_base']['todos']['media_d'])} en los 122 grupos "
                       f"(IC 95 % {_ic(t['t4_menos_base']['todos']['ic95'])}) y "
                       f"{_d(t['t4_menos_base']['tercil_chico']['media_d'])} en el tercil chico "
                       f"(IC 95 % {_ic(t['t4_menos_base']['tercil_chico']['ic95'])}). La conclusión no cambia con la "
                       "receta.", className="mb-0")) if 't4_menos_base' in t else html.Span(), lg=5),
        ]),
        _tarjeta_rivales(t) if 'rivales' in t else html.Span(),
        _tarjeta_v3(t) if 'v3' in t else html.Span(),
        _tarjeta_localizacion(),
    ])


def _tarjeta_localizacion():
    path = D.DATA_DIR / 'localizacion_test.json'
    if not path.exists():
        return html.Span()
    L = json.loads(path.read_text(encoding='utf-8'))
    estilo = dict(style_table={'overflowX': 'auto'}, style_cell={'padding': '7px', 'textAlign': 'left', 'fontSize': '13px'},
                  style_header={'fontWeight': '700', 'backgroundColor': '#F2EFE6'})
    Dt = L['descriptivo']['todos']
    filas = [{'Modelo': L['nombres'][k], 'RLR@90 (P1)': D.fmt(d['P1_rlr90'], 3), 'Recall por objeto (P2)': D.fmt(d['P2_recall_m025'], 3),
              'Precisión': D.fmt(d['precision_m025'], 3), 'FP por imagen': D.fmt(d['fp_por_imagen'], 2)}
             for k, d in sorted(Dt.items(), key=lambda x: -x[1]['P1_rlr90'])]
    C = L['contrastes']['todos']
    gana = lambda fam: ', '.join(L['nombres'][k] for k, c in C[fam].items() if c['ventaja_operacional']) or 'ninguno'
    return html.Div([html.Div(className="mb-3"), ui.tarjeta(
        "Localización por objeto (exploratorio)",
        html.P("¿Encuentra cada rótulo y entrega un recorte que lo contenga? RLR@90: fracción de rótulos de los que algún "
               f"recorte del modelo (margen m* = {D.fmt(L['m_estrella'], 1)}, elegido en validación) cubre al menos el "
               "90 %. Declarado antes de calcular y posterior a ver test en Dice: no cambia ningún veredicto.",
               className="small text-muted"),
        dash_table.DataTable(data=filas, columns=[{'name': k, 'id': k} for k in filas[0]], **estilo),
        html.P(f"Ventaja operacional (más recall sin perder precisión ni sumar falsos positivos), 122 grupos: v1 sobre "
               f"{gana('v1_vs_rivales')}; v3 sobre {gana('v3_vs_rivales')}. Ningún rival la tiene sobre v1 o v3, y "
               "ninguna versión se distingue de su base: el perfil conservador (pocos falsos positivos) viene de la "
               "representación de DBNet, no de C1 ni de C2.", className="mt-2 mb-0"))])


def _tarjeta_rivales(t):
    estilo = dict(style_table={'overflowX': 'auto'}, style_cell={'padding': '7px', 'textAlign': 'left', 'fontSize': '13px'},
                  style_header={'fontWeight': '700', 'backgroundColor': '#F2EFE6'})

    def lectura(c):
        if c['supera']:
            return 'lo supera'
        if c['p_max_holm'] < 0.05 and c['ic95'][1] < 0:
            return 'el rival es mejor'
        return 'sin diferencia decisiva'
    filas = [{'Rival': r['nombre'], 'Dice (122)': D.fmt(r['dice']), f"Tercil chico ({t['n_tercil_chico']})": D.fmt(r['dice_chico']),
              'v1 − rival [IC 95 %]': f"{_d(r['v1']['media_d'])} {_ic(r['v1']['ic95'])}",
              'p máx. Holm': D.fmt(r['v1']['p_max_holm'], 3), 'v1': lectura(r['v1']),
              'v3 − rival [IC 95 %]': f"{_d(r['v3']['media_d'])} {_ic(r['v3']['ic95'])}", 'v3': lectura(r['v3'])}
             for r in sorted(t['rivales'], key=lambda r: -r['dice'])]
    v1_peor = sum(lectura(r['v1']) == 'el rival es mejor' for r in t['rivales'])
    v3_gana = sum(r['v3']['supera'] for r in t['rivales'])
    return html.Div([html.Div(className="mb-3"), ui.tarjeta(
        "Contra los diez rivales (§5, familia confirmatoria)",
        html.P("Contraste pareado por grupo con tres pruebas (Wilcoxon, bootstrap por grupos y t), Holm m = 10. "
               "«Lo supera» exige p máx. < 0,05, d ≥ 0,02, |δ de Cliff| ≥ 0,147 e IC 95 % > 0. La familia "
               "confirmatoria es la de v1; la de v3 es exploratoria (también se informa con Holm sobre 20).",
               className="small text-muted"),
        dash_table.DataTable(data=filas, columns=[{'name': k, 'id': k} for k in filas[0]], **estilo),
        html.P(f"v1 no supera a ningún rival (R3: {'cumple' if t['R3_supera_a_los_10'] else 'no cumple'}); "
               f"{v1_peor} rivales son significativamente mejores. v3 supera a {v3_gana} de 10.",
               className="mt-2 mb-0"))])


def _tarjeta_v3(t):
    v = t['v3']
    pr = v['principal']
    filas = [[f"v3 − base_v3, {nom}",
              f"d = {_d(pr[amb]['media_d'])}, IC 95 % {_ic(pr[amb]['ic95'])}; p máx. (Holm sobre 2) "
              f"{D.fmt(pr[amb]['p_max_holm'], 3)}: {'a favor' if pr[amb]['a_favor'] else 'no a favor'}."]
             for amb, nom in (('todos', 'los 122 grupos'), ('tercil_chico', 'tercil chico'))]
    filas += [[f"{nom}, tercil chico",
               f"{_d(v[k]['tercil_chico']['media_d'])}, IC 95 % {_ic(v[k]['tercil_chico']['ic95'])} "
               f"(122 grupos: {_d(v[k]['todos']['media_d'])})"]
              for k, nom in (('c1_mascara_menos_base', 'C1 en la máscara (máscara v3 − base_v3)'),
                             ('c2_en_inferencia', 'C2 en inferencia (v3 − máscara v3)'))]
    filas.append(["v3 − v1", f"{_d(v['contra_v1']['media_d'])}, IC 95 % {_ic(v['contra_v1']['ic95'])}"])
    return html.Div([html.Div(className="mb-3"), ui.tarjeta(
        "Enmienda v3 (exploratoria, declarada antes de abrir test)",
        html.P("Red de la U-Net a0593 con cabeza de máscara y C1 como pérdida auxiliar; la salida une la máscara con "
               "los componentes chicos de C2. Control: la misma red sin C1. Regla de protocolo_v3.md: a favor si el "
               "p más alto con Holm es < 0,05, d ≥ 0,02 e IC 95 % > 0.", className="small text-muted"),
        _tabla_simple(filas))])


def comparador_layout():
    ref=comparador_test.referencia()
    names=D.nombres()
    choices=[{'label':n,'value':m} for m,n in names.items() if m not in [ref['modelo'],'baseline_clasico']]
    return ui.tarjeta('Comparar redes con una imagen de test',
        html.P('Una misma fotografía, su máscara real y las predicciones de cada red. '
               'El caso se elige al azar, sin filtrar por el resultado de los modelos.'),
        dbc.Row([
            dbc.Col(dbc.Button('Elegir imagen aleatoria de test',id='test-aleatoria',color='primary',n_clicks=0,
                               disabled=not comparador_test.conectado()),md=5),
            dbc.Col(dcc.Dropdown(id='test-modelos',options=choices,
                       value=[c['value'] for c in choices],multi=True,placeholder='Otras redes para comparar'),md=7),
        ],className='g-2 mb-3'),
        html.Small(f"Referencia: {ref['nombre']}. {ref['criterio']}",className='text-muted'),
        html.Div() if comparador_test.conectado() else dbc.Alert(
            'Esta instancia no tiene el paquete de test (datos_test/), así que la comparación imagen por imagen no '
            'está disponible. Los resultados de test de todas las redes están en la pestaña 3.', color='light', className='mt-2 mb-0 py-2'),
        dcc.Store(id='test-caso-id',storage_type='memory'),
        html.Div(id='test-seleccion-estado',className='mt-2'),
        dcc.Loading(html.Div(id='test-comparacion',className='mt-3')),
        html.Small('Verde: máscara real. Naranja: predicción. Dice e IoU corresponden a esta imagen, '
                   'calculados a 256 × 256 sin relleno. Esta exploración no sustituye la evaluación final del E3.',
                   className='text-muted d-block mt-3'),
        html.Small(['Fotografías: HAZMAT-13, © 2021 MRL Advanced Mobile Robotics Laboratory, licencia MIT ',
                    html.A('(texto de la licencia)', href='https://github.com/mrl-amrl/HAZMAT13/blob/main/LICENSE'),
                    '; Sharifi, Zibaei y Rezaei (2021), Machine Learning with Applications, doi 10.1016/j.mlwa.2021.100104.'],
                   className='text-muted d-block'), id='comparador-test')


@callback(Output('test-caso-id','data'),Output('test-seleccion-estado','children'),
          Input('test-aleatoria','n_clicks'),State('test-caso-id','data'),prevent_initial_call=True)
def elegir_test(clicks,anterior):
    try:
        return comparador_test.elegir(anterior),''
    except (OSError,ValueError,KeyError):
        return dash.no_update,dbc.Alert('No se pudo abrir el paquete de test en esta instancia.',color='warning')


def _tarjeta_prediccion(entry,reference=False):
    title=[entry['nombre']]
    if reference:title.append(dbc.Badge('Ganador de referencia E2',color='primary',className='ms-2'))
    if entry['estado']=='ok':
        body=[html.Img(src=entry['superposicion'],alt=f"Predicción de {entry['nombre']}",className='comparacion-imagen'),
              html.Div([html.Strong(f"Dice {D.fmt(entry['dice'], 3)}"),html.Span(f" · IoU {D.fmt(entry['iou'], 3)}")],className='mt-2'),
              html.Small(f"{entry['arquitectura']} · semilla {entry['semilla']} · precalculada",className='text-muted')]
    else:
        body=[dbc.Alert(entry['mensaje'],color='light' if entry['estado']=='pendiente' else 'warning')]
    return dbc.Card([dbc.CardHeader(title),dbc.CardBody(body)],
                    className='mb-3 comparacion-referencia' if reference else 'mb-3')


@callback(Output('test-comparacion','children'),Input('test-caso-id','data'),Input('test-modelos','value'))
def comparar_test(ident,models):
    if not ident:return dbc.Alert('Pulsa el botón para cargar un caso y comparar las redes.',color='light')
    winner=comparador_test.referencia()['modelo']
    selected=[m for m in (models or []) if m in D.nombres() and m not in [winner,'baseline_clasico']]
    try:
        result=comparador_test.caso(ident,[winner]+selected)
    except (OSError,ValueError,KeyError):
        return dbc.Alert('No se pudo verificar este caso del paquete de test. Selecciona otra imagen o revisa el paquete.',color='warning')
    reference=result['modelos'][0]
    return [html.P([html.Strong(f"Caso {result['id']}"),f" · grupo {result['group_id']} · partición test"]),
        dbc.Row([
            dbc.Col([html.H6('Imagen original'),html.Img(src=result['imagen'],alt='Fotografía original de test',className='comparacion-imagen')],md=6),
            dbc.Col([html.H6('Máscara real'),html.Img(src=result['real'],alt='Máscara real superpuesta en verde',className='comparacion-imagen')],md=6),
        ],className='g-3 mb-4'),
        dbc.Row([
            dbc.Col(html.Div(_tarjeta_prediccion(reference,True),className='comparacion-fija'),lg=5),
            dbc.Col(dbc.Row([dbc.Col(_tarjeta_prediccion(e),md=6) for e in result['modelos'][1:]],className='g-2'),lg=7),
        ],className='g-3')]


@callback(Output("upload", "contents"), Output("upload", "filename"), Input("btn-ejemplo", "n_clicks"),
          prevent_initial_call=True)
def cargar_ejemplo(_):
    return _EJEMPLO, "ejemplo_contenedor.png"


@callback(Output("salida-prediccion", "children"), Input("upload", "contents"), Input("sel-modelo-vivo", "value"),
          Input("sel-atribucion", "value"), State("upload", "filename"))
def predecir(contents, modelo, atribucion, filename):
    if not contents:
        return dbc.Alert("Aún no se ha cargado ninguna imagen.", color="light", className="py-2")
    ok, msg, raw = inference.validar_archivo(contents, filename)
    if not ok:
        return dbc.Alert(msg, color="danger", className="py-2")
    out = [html.Img(src=contents, alt="Imagen cargada para la predicción", className="img-fluid rounded mb-2",
                    style={"maxHeight": "260px"})]
    try:
        for a in inference.avisos_fuera_de_dominio(raw):
            out.append(dbc.Alert(["Posible entrada fuera de dominio. ", a], color="warning", className="py-2 mb-1"))
    except Exception:  # noqa: BLE001
        out.append(dbc.Alert("No se pudo evaluar si la imagen está dentro del dominio.", color="warning", className="py-2 mb-1"))
    try:
        res = inference.predecir(modelo, raw)
    except Exception:
        out.append(dbc.Alert('No se pudo ejecutar el artefacto verificado. Revisa su disponibilidad.', color='danger'))
        return out
    color = "info" if res["estado"] == "pendiente" else "success"
    out.append(dbc.Alert(f"{D.nombres().get(modelo, modelo)}: {res['mensaje']}.", color=color, className="py-2 mb-0"))
    if res['estado'] == 'ok':
        out.append(html.Img(src=res['superposicion'], alt='Máscara predicha superpuesta a la imagen',
                            className='img-fluid rounded mt-2', style={'maxHeight': '360px'}))
        out.append(html.Small('Esta predicción usa el artefacto indicado arriba. Las cifras de test de esta arquitectura en el E3 '
                              'están en la pestaña 3.',
                              className='text-muted d-block mt-2'))
        if atribucion and 'oclusion' in atribucion:
            out.append(_explicacion(modelo, raw))
    return out


def _explicacion(modelo, raw):
    try:
        ex = inference.atribucion_oclusion(modelo, raw)
    except Exception:  # noqa: BLE001
        return dbc.Alert('No se pudo calcular el mapa de atribución.', color='warning', className='py-2 mt-2')
    if ex['estado'] != 'ok':
        return dbc.Alert(ex['mensaje'], color='light', className='py-2 mt-2')
    return html.Div([
        html.H6('Explicación local: mapa de oclusión', className='mt-3'),
        html.Img(src=ex['mapa'], alt='Mapa de atribución por oclusión superpuesto a la imagen', className='img-fluid rounded',
                 style={'maxHeight': '360px'}),
        html.Small(f"Rojo intenso: zonas que, al taparse con gris, más bajan la probabilidad media dentro de la máscara "
                   f"predicha (caída máxima {D.fmt(ex['max_caida'], 3)} sobre {D.fmt(ex['evidencia'], 3)}). {ex['parches']} parches de "
                   f"{ex['lado']} × {ex['lado']} px del lienzo de 256; {ex['parches_negativos']} subieron la evidencia al taparse. "
                   f"{D.fmt(ex['latencia_ms'] / 1000, 1)} s en CPU. Muestra en qué se apoya el modelo, no si acierta.",
                   className='text-muted d-block mt-1'),
    ])


@callback(Output("g-dice-caso", "figure"), Output("t-dice-caso", "children"), Output("g-dice-area", "figure"),
          Output("t-dice-area", "children"), Output("peores", "children"),
          Input("sel-diag", "value"), Input("sel-split", "value"))
def diagnostico(modelos, split):
    modelos = (modelos or [])[:5]
    dc = D.dice_por_caso()
    dc = dc[dc.particion == split]
    est = D.dice_por_area()
    cortes = D.calidad_resumen()["cortes_area_train_frac"]
    f1 = plots.fig_dice_caso(dc, modelos)
    f2 = plots.fig_dice_area(est, modelos, cortes)
    if not modelos:
        return f1, "Seleccione al menos una red.", f2, "", html.Div()
    nom = D.nombres()
    med = {m: float(dc[m].median()) for m in modelos}
    t1 = ("Medianas por imagen: " + "; ".join(f"{nom[m]} {D.fmt(v, 3)}" for m, v in med.items())
          + ". La cola izquierda son imágenes con rótulo casi no detectado.")
    q = est[est.modelo.isin(modelos)]
    t2 = ("Los cuartiles de área provienen de la prueba (E2); la barra es el IC95 por grupos. "
          "En todas las redes seleccionadas el cuartil de menor área tiene el Dice más bajo." if
          all(q[q.modelo == m].sort_values("Dice").iloc[0].cuartil == 1 for m in modelos if (q.modelo == m).any()) else
          "Los cuartiles de área provienen de la prueba (E2); la barra es el IC95 por grupos.")
    m0 = modelos[0]
    p = dc.nsmallest(10, m0)[["id", "clase", "area_pct", m0]].copy()
    p["clase"] = p.clase.map(D.CLASES_ES).fillna(p.clase)
    p = p.rename(columns={"id": "Imagen", "clase": "Categoría", "area_pct": "Área (%)", m0: f"Dice {nom[m0]}"})
    tabla = dash_table.DataTable(data=p.round(3).to_dict("records"), columns=[{"name": c, "id": c} for c in p.columns],
                                 style_cell={"fontSize": "12px", "padding": "4px 8px", "textAlign": "left"},
                                 style_header={"fontWeight": "700"}, style_table={"overflowX": "auto"})
    if split == "val":
        t2 += " El gráfico de área solo existe para prueba."
    return f1, t1, f2, t2, tabla
