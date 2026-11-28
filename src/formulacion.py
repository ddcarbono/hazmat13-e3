"""Formulación matemática del E3 en texto Unicode (sin MathJax: la CSP no admite scripts externos).

Fuente de cada fórmula: libro del E3, capítulo 3 (método) y capítulo 7 (resultados), y experiments/protocolo.md §1, §4 y
§5 del repositorio del proyecto. Aquí no se calcula nada; solo se muestran las definiciones con su lectura en una frase.
"""
from __future__ import annotations

from dash import html

# (título, fórmula, lectura). La fórmula va en un bloque de ancho fijo; la lectura, en prosa.
METRICAS = [
    ("Coeficiente de Dice",
     "Dice = 2·|A ∩ B| / (|A| + |B|) = 2·VP / (2·VP + FP + FN)",
     "A son los píxeles que el modelo marca como rótulo y B los que de verdad lo son. Mide la superposición de las dos "
     "manchas, de 0 (no se tocan) a 1 (coinciden). Es el F1 por píxel: no cuenta el fondo bien clasificado, así que un "
     "modelo que no marca nada obtiene 0 aunque acierte el 95 % de los píxeles."),
    ("F1 por píxel (comparación con el Dice)",
     "Precisión = VP / (VP + FP)        Exhaustividad = VP / (VP + FN)\n"
     "F1 = 2·Precisión·Exhaustividad / (Precisión + Exhaustividad) = 2·VP / (2·VP + FP + FN) = Dice",
     "VP: píxeles de rótulo bien marcados; FP: fondo marcado como rótulo; FN: rótulo sin marcar. La precisión dice qué "
     "fracción de lo marcado es rótulo y la exhaustividad qué fracción del rótulo se marcó; el F1 es su media armónica. "
     "Calculado sobre los píxeles de una imagen, el F1 es exactamente el Dice."),
    ("IoU (Intersection over Union: intersección sobre unión, o índice de Jaccard)",
     "IoU = |A ∩ B| / |A ∪ B| = VP / (VP + FP + FN) = Dice / (2 − Dice)\n"
     "ejemplo: rótulo real 100 px, predicción 80 px, coinciden 70 px\n"
     "         unión = 100 + 80 − 70 = 110   →   IoU = 70 / 110 = 0,64   (Dice = 140 / 180 = 0,78)",
     "Fracción de la unión de las dos manchas que es acierto. Cuenta cada error una vez y los aciertos una vez; el Dice "
     "cuenta los aciertos dos veces, por eso IoU ≤ Dice (Dice 0,90 equivale a IoU 0,82; Dice 0,50, a IoU 0,33). Como "
     "una es función creciente de la otra, en una imagen ordenan igual; promediadas sobre muchas imágenes pueden "
     "diferir algo, porque el IoU castiga más los fallos grandes."),
    ("Métrica primaria: Dice por grupo",
     "Dice_g = media de las semillas de [ media de las imágenes del grupo g ]\n"
     "Dice del modelo = media de Dice_g sobre los 122 grupos de prueba",
     "Un grupo reúne las fotografías casi duplicadas (dHash y aHash ≤ 6 bits). Promediar por grupo evita contar varias "
     "veces la misma escena. El relleno del letterbox no entra en el cálculo."),
]

MODELO = [
    ("Binarización diferenciable (DBNet)",
     "B = σ(k·(P − T)),   k = 50",
     "P es la probabilidad del núcleo, T el mapa de umbral y σ la sigmoide. Es un escalón suave que permite entrenar con "
     "gradiente."),
    ("Pérdida",
     "L = 5·Ls + 10·Lt + Lb",
     "Ls: entropía cruzada binaria sobre P con minería de negativos difíciles 1:3. Lt: error L1 de T dentro de la banda. "
     "Lb: pérdida Dice sobre B."),
    ("C1, encogimiento atenuado por grosor",
     "D = φ(g) · A·(1 − r²) / L\n"
     "φ(g) = g² / (g² + g0²),   r = 0,4,   g0 = 4 px\n"
     "regla de DBNet: φ ≡ 1",
     "A es el área de la región, L su perímetro y g su radio inscrito (el círculo más grande que cabe dentro). Las regiones "
     "gruesas se encogen casi como en DBNet (φ ≈ 1); las delgadas se encogen menos (con g = 4 px, φ = 0,5), para que el "
     "núcleo no quede más fino que el paso de 4 px del mapa más profundo."),
    ("C2, expansión consistente",
     "d = ρ( M(K′, d) )",
     "K′ es el núcleo predicho, M(K′, d) su expansión en inglete (límite 2) y ρ la regla de C1. La distancia d se busca "
     "por bisección (16 pasos) y refinamiento en píxeles, con un ajuste de 0,75 px calibrado en train. En polígonos "
     "convexos con ángulos de al menos 60°, la solución es única y recupera la región original (teorema del capítulo 3 "
     "del libro); en píxeles, solo hasta ±1 px."),
]

CONTRASTE = [
    ("Contraste contra cada rival j",
     "dⱼ = Dice(UNet-AT) − Dice(rival j),   por grupo, en los 122 grupos de prueba",
     "Tres pruebas pareadas por contraste (Wilcoxon de rangos con signo, bootstrap pareado por grupos con 10.000 réplicas "
     "y t pareado), con Holm sobre los m = 10 rivales."),
    ("Condición de superioridad (las cuatro a la vez)",
     "máx(p ajustados) < 0,05\n"
     "media(dⱼ) ≥ δ = 0,02\n"
     "|δ de Cliff| ≥ 0,147\n"
     "límite inferior del IC 95 % bootstrap > 0",
     "El δ de Cliff es la probabilidad de que UNet-AT gane un grupo menos la de que lo pierda; 0,147 es el umbral "
     "convencional de un efecto pequeño."),
]


def _bloque(titulo: str, formula: str, lectura: str) -> html.Div:
    return html.Div([
        html.H6(titulo, className="mb-1"),
        html.Pre(formula, className="formula"),
        html.P(lectura, className="small text-muted"),
    ], className="mb-2")


def tarjeta_formulacion() -> html.Div:
    """Tarjeta con las definiciones, agrupadas en métricas, modelo y contraste."""
    partes = [("Métricas", METRICAS), ("Modelo original", MODELO), ("Contraste confirmatorio", CONTRASTE)]
    hijos = []
    for nombre, filas in partes:
        hijos.append(html.H5(nombre, className="mt-2"))
        hijos.extend(_bloque(*f) for f in filas)
    hijos.append(html.P("Formulación completa, supuestos y demostración: capítulo 3 del libro del E3 y "
                        "experiments/protocolo.md del repositorio del proyecto.", className="small mb-0"))
    return html.Div(hijos, id="formulacion")


def formula_dice() -> html.Div:
    """Versión corta para la pestaña del benchmark."""
    return _bloque(*METRICAS[0])
