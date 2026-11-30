"""Pagina Contexto: problema, preguntas e hipotesis, Data Card, pipeline, limitaciones, autores y version."""
import dash
import dash_bootstrap_components as dbc
from dash import html

from src import data as D
from src import plots, ui, validacion

dash.register_page(__name__, path="/", name="Contexto", order=0, title="Contexto | HAZMAT-13")


def _dice_test_original():
    """Dice por grupo de UNet-AT v1 en test (data/test_original.json), o None si no está."""
    import json
    p = D.DATA_DIR / "test_original.json"
    if not p.exists():
        return None
    return next(m["dice"] for m in json.loads(p.read_text(encoding="utf-8"))["modelos"] if m["clave"].startswith("v1_dbnet_at"))


def _tabla(filas, cabecera=None, cls="tabla-simple"):
    head = html.Thead(html.Tr([html.Th(c) for c in cabecera])) if cabecera else None
    cuerpo = html.Tbody([html.Tr([html.Td(c) for c in f]) for f in filas])
    return dbc.Table([head, cuerpo] if head else [cuerpo], bordered=False, hover=True, responsive=True, size="sm", className=cls)


def layout():
    best = D.redes().sort_values("dice_test", ascending=False).iloc[0]
    base = D.fila("baseline_clasico")
    q = D.calidad_resumen()
    pi = q["particiones_imagenes"]

    problema = ui.tarjeta(
        "Problema y relevancia",
        html.P("En una inspección portuaria interesa localizar el rótulo de mercancías peligrosas en la fotografía de un "
               "contenedor antes de leer su símbolo o asignarle una clase. La tarea de este proyecto es la segmentación "
               "binaria: para cada píxel, decidir si pertenece a un rótulo de peligro."),
        html.P(["Relevancia: el accidente del puerto de Tianjin (12 de agosto de 2015), originado en un contenedor con "
                "nitrocelulosa seca sobrecalentada, dejó 165 fallecidos, 8 desaparecidos y 798 heridos según el informe "
                "de investigación del Consejo de Estado de China (febrero de 2016), tal como lo recogió ",
                html.Em("China Daily"), " el 8 de febrero de 2016."], className="mb-2"),
        html.P("La segmentación no sustituye la inspección humana; es un paso previo de apoyo y no está validada como "
               "herramienta de seguridad.", className="text-muted mb-0"),
    )

    preguntas = ui.tarjeta(
        "Preguntas de investigación e hipótesis",
        html.H6("Entregable 2 (benchmark de diez redes)"),
        _tabla([
            ["RQ1", "¿TransUNet mejora el Dice frente a la FCN de referencia?", "H0: Δ = 0; α = 0,05; mejora práctica si supera δ = 0,02"],
            ["RQ2", "¿Hay diferencias entre las diez redes bajo la misma receta?", "H0 global de rangos intercambiables (Friedman); nueve contrastes contra FCN con Holm"],
            ["RQ3", "¿Una red menor queda dentro de ±0,02 de TransUNet?", "TOST de equivalencia por grupos; Pareto como descripción"],
            ["RQ4", "¿El área anotada se asocia con dificultad compartida?", "Descriptiva: Dice por cuartil de área, IC por grupos"],
        ], ["Id.", "Pregunta", "Hipótesis o criterio"]),
        html.Small(f"Respuesta del E2: la mejor media es {best.nombre} ({D.fmt(best.dice_test)}), pero su ventaja sobre FCN "
                   "tiene un IC pareado que incluye cero; solo U-Net resulta equivalente a FCN. Los contrastes posteriores "
                   "al test son exploratorios.", className="text-muted"),
        html.Hr(),
        html.H6("Modelo original (Entregable 3)"),
        _tabla([
            ["RQ5", "¿UNet-AT supera a cada una de las diez redes en Dice por grupo de test?",
             "Wilcoxon, bootstrap pareado y t, con Holm sobre 10 contrastes; supera si el mayor p ajustado < 0,05, "
             "Δ ≥ 0,02, |δ de Cliff| ≥ 0,147 e IC 95 % > 0"],
            ["H1a", "¿C1 + C2 suben el Dice de la base DBNet en el tercil de rótulos chicos?",
             "Superioridad de al menos δ = 0,02 en el tercil chico (mismas tres pruebas)"],
            ["H1b", "¿Sin perder en el resto?", "No inferioridad: límite inferior del IC 90 % bootstrap > −0,02 en los 122 grupos"],
        ], ["Id.", "Pregunta", "Hipótesis o criterio"]),
        html.Small("Protocolo congelado con la etiqueta e3-protocolo-v2 antes de entrenar. Validación (10 semillas por "
                   "brazo): UNet-AT 0,786 ± 0,019 frente a su base DBNet 0,808 ± 0,011 (Δ = −0,021). En validación no hay "
                   "evidencia de mejora, y en test fallan H1a y H1b: la hipótesis queda refutada (detalle en Modelos, pestaña 3).", className="text-muted"),
    )

    ficha = ui.tarjeta(
        "Data Card: HAZMAT-13",
        _tabla([
            ["Fuente", "Laboratorio MRL-AMRL, Universidad Azad de Qazvin (Irán), con la Universidad de Leeds; "
                       "Sharifi, Zibaei y Rezaei (2021), Machine Learning with Applications, 100104"],
            ["Licencia", "MIT, Copyright (c) 2021 MRL Advanced Mobile Robotics Laboratory "
                         "(github.com/mrl-amrl/HAZMAT13). Las 218 fotografías de test se muestran en el comparador "
                         "de la página Modelos con esa licencia."],
            ["Tamaño (n)", f"1.685 fotografías; 1.451 pares elegibles: {D.fmt_miles(pi['train'])} entrenamiento, "
                           f"{pi['val']} validación, {pi['test']} prueba (122 grupos de similitud en validación y prueba)"],
            ["Variable objetivo", "Máscara binaria: unión de las máscaras de las 13 categorías de peligro (1 = rótulo, 0 = fondo); "
                                  f"media de {D.fmt(D.eda_imagenes().area_pct.mean(), 2)} % de píxeles positivos por imagen"],
            ["Tarea", "Segmentación semántica binaria a 256 × 256 px (letterbox)"],
            ["Métrica primaria", "Dice de etiqueta, promediado por imagen, por grupo y por semilla"],
        ]),
    )

    glosario = ui.tarjeta(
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

    limites = ui.tarjeta(
        "Limitaciones, ética y alcance",
        html.Ul([
            html.Li("El conjunto de prueba ya se observó en el Entregable 1: no es un holdout nunca visto."),
            html.Li("Una sola partición y cinco semillas por red; los IC remuestrean grupos de similitud, que no equivalen "
                    "a escenas independientes."),
            html.Li("Sin imágenes negativas en prueba: no se estima la tasa de falsas alarmas en escenas sin rótulos."),
            html.Li(f"Ruido de etiqueta: {q['ruido_etiqueta']['con_error']} de {q['ruido_etiqueta']['muestra']} imágenes "
                    "revisadas tenían un rótulo sin máscara."),
            html.Li("Fotografías de rótulos, no de personas; no se hizo una revisión sistemática de rostros o matrículas."),
            html.Li("La galería del EDA necesita las 1.685 imágenes y solo funciona si la carpeta se configura "
                    "localmente; no se incluye en el sitio por tamaño."),
            html.Li("Las redes se entrenaron desde cero con una receta común; las diferencias no se atribuyen solo a la arquitectura."),
        ], className="mb-0"),
    )

    return html.Div([
        dbc.Row([
            dbc.Col([
                html.Div("Deep Learning · Maestría en Estadística Aplicada · Universidad del Norte · 2026",
                         className="antetitulo mt-3"),
                html.H1("Segmentación de rótulos de mercancías peligrosas"),
                html.P("Benchmark de diez redes sobre HAZMAT-13 y modelo original. Entregable 3, Deep Learning.",
                       className="lead"),
            ], lg=7, className="align-self-center"),
            dbc.Col([
                html.Img(src=dash.get_asset_url("contexto_contenedor.webp"), className="ilustracion portada-foto mt-3",
                         alt="Contenedor en un puerto con un rótulo de líquido inflamable, clase 3, número ONU 1203"),
                html.Div("Imagen sintética de contexto, no pertenece al conjunto de datos.",
                         className="ilustracion-pie text-end"),
            ], lg=5, className="mb-3"),
        ]),
        dbc.Card(dbc.CardBody([
            html.H5("El problema no es clasificar: es segmentar", className="mb-1"),
            html.P("Identificar cada píxel del rótulo frente al fondo; no se clasifica la clase IMO. "
                   "Aplicación experimental, no certificación operativa.", className="small text-muted"),
            dbc.Row([
                dbc.Col([html.Img(src=dash.get_asset_url(archivo), className="ilustracion panel-contexto", alt=alt),
                         html.Div(pie, className="ilustracion-pie text-center")], md=4, className="mb-2")
                for archivo, pie, alt in [
                    ("contexto_rgb.webp", "01 · Imagen RGB",
                     "Puerta de un contenedor con un rótulo rojo en rombo, clase 3, número 1203"),
                    ("contexto_mascara.png", "02 · Máscara binaria",
                     "Máscara en blanco sobre negro: solo el rombo del rótulo"),
                    ("contexto_superposicion.webp", "03 · Superposición",
                     "La misma foto con la máscara del rótulo superpuesta en verde"),
                ]
            ]),
            html.P("Ilustración sintética, no pertenece a HAZMAT-13; la máscara está trazada a mano y no es una salida del "
                   "modelo.",
                   className="ilustracion-pie text-center mb-0"),
        ]), className="mb-3"),
        dbc.Row([
        html.Div([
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
                                               html.Small(f"10 semillas; test {D.fmt(_dice_test_original())}" if _dice_test_original() else "10 semillas; test sin evaluar")])), md=6, className="mb-2"),
                dbc.Col(dbc.Card(dbc.CardBody([html.Div("Diferencia con su base", className="kpi-etiqueta"),
                                               html.Div(f"{validacion.resumen()['media_d']:+.4f}".replace(".", ",")
                                                        .replace("-", "−"), className="kpi-valor"),
                                               html.Small("pareada por semilla")])), md=6, className="mb-2"),
            ]),
        ], className="col-lg-4 mb-3"),
        ]),
        dbc.Row([dbc.Col(problema, lg=6), dbc.Col(ficha, lg=6)]),
        dbc.Row([dbc.Col(preguntas, lg=7), dbc.Col(glosario, lg=5)]),
        ui.seccion("Pipeline", "De la fotografía a esta aplicación."),
        ui.grafico("g-pipeline", plots.fig_pipeline()),
        ui.interpretacion("Los pasos 1 a 6 vienen del Entregable 2, con UNet-AT entrenado en el Entregable 3; la exportación a ONNX habilita la "
                          "predicción en vivo de la página Modelos."),
        dbc.Row([dbc.Col(limites, lg=8),
                 dbc.Col(ui.tarjeta("Autores, versión y fecha",
                                    html.P(f"Versión {D.VERSION}", className="mb-1"),
                                    html.P(f"Fecha: {D.FECHA}", className="mb-1"),
                                    html.P("Autores: Daniel Carbonó y Luis Pérez.", className="mb-1"),
                                    html.P(["Código del proyecto: ",
                                            html.A("luisperez03/Deep_Learning_IMO",
                                                   href="https://github.com/luisperez03/Deep_Learning_IMO")],
                                           className="mb-1"),
                                    html.P(["Código del tablero: ",
                                            html.A("ddcarbono/hazmat13-e3", href="https://github.com/ddcarbono/hazmat13-e3")],
                                           className="mb-1"),
                                    html.P("Trazabilidad: las cifras provienen de data/tabla_maestra.csv, generada por "
                                           "experiments/generar_tabla_maestra.py a partir de los resultados del E2.",
                                           className="text-muted small mb-0")), lg=4)]),
    ])

