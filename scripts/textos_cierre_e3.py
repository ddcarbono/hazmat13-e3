"""Reemplaza en el tablero los textos que seguían en "pendiente" y ya tienen respuesta (2026-11-27).

  python scripts/textos_cierre_e3.py

Cada reemplazo exige encontrar el texto viejo exactamente una vez; si ya se aplicó, lo informa y sigue.
Decisiones: la licencia de las imágenes no se consulta a los autores (se declara sin confirmar y no se redistribuyen);
autores Daniel Carbonó y Luis Pérez; el original muestra su validación de 10 semillas y el test sigue sin evaluarse.
"""
from pathlib import Path

RAIZ = Path(__file__).resolve().parents[1]

CAMBIOS = {
    "src/plots.py": [
        ('("Entrenamiento", "10 redes\\nsemillas fijas\\nBCE + Dice")',
         '("Entrenamiento", "10 redes + UNet-AT\\nsemillas fijas")'),
        ('("Exportación", "ONNX\\n(pendiente)")', '("Exportación", "ONNX FCN y U-Net\\nida y vuelta verificada")'),
    ],
    "src/data.py": [('VERSION = "0.2.0 (comparación local)"', 'VERSION = "0.3.0 (publicada en Render)"')],
    "pages/contexto.py": [
        ('''        ui.pendiente("Pregunta, hipótesis y criterio de decisión del modelo original: se completan al congelar el protocolo "
                     "(bloque C del plan)."),''',
         '''        _tabla([
            ["RQ5", "¿UNet-AT supera a cada una de las diez redes en Dice por grupo de test?",
             "Wilcoxon, bootstrap pareado y t, con Holm sobre 10 contrastes; supera si el mayor p ajustado < 0,05, "
             "Δ ≥ 0,02, |δ de Cliff| ≥ 0,147 e IC 95 % > 0"],
            ["H1a", "¿C1 + C2 suben el Dice de la base DBNet en el tercil de rótulos chicos?",
             "Superioridad de al menos δ = 0,02 en el tercil chico (mismas tres pruebas)"],
            ["H1b", "¿Sin perder en el resto?", "No inferioridad: límite inferior del IC 90 % bootstrap > −0,02 en los 122 grupos"],
        ], ["Id.", "Pregunta", "Hipótesis o criterio"]),
        html.Small("Protocolo congelado con la etiqueta e3-protocolo-v2 antes de entrenar. Validación (10 semillas por "
                   "brazo): UNet-AT 0,786 ± 0,019 frente a su base DBNet 0,808 ± 0,011 (Δ = −0,021). En validación no hay "
                   "evidencia de mejora; el contraste confirmatorio en test sigue sin evaluarse.", className="text-muted"),'''),
        ("Por eso este sitio no redistribuye imágenes. Consulta a los autores: pendiente de respuesta.",
         "Por eso este sitio no redistribuye imágenes."),
        ('''html.Div("pendiente", className="kpi-valor"),
                                           html.Small("sin cifras hasta congelar el protocolo")''',
         '''html.Div(D.fmt(D.fila("original").dice_val), className="kpi-valor"),
                                           html.Small("Dice de validación, 10 semillas; test sin evaluar")'''),
        ('"Autores: por completar antes de la entrega."', '"Autores: Daniel Carbonó y Luis Pérez."'),
        ("Los pasos 1 a 6 corresponden a resultados del Entregable 2; la exportación",
         "Los pasos 1 a 6 vienen del Entregable 2, con UNet-AT entrenado en el Entregable 3; la exportación"),
        ('"De la fotografía a esta aplicación. El recuadro punteado indica un paso pendiente."',
         '"De la fotografía a esta aplicación."'),
    ],
    "data/DATA_STATEMENT.md": [
        ("- **Licencia sin confirmar.** Pendiente: correo a los autores pidiendo aclarar la licencia de los datos, la titularidad\n"
         "  y las condiciones de redistribución. No se ha enviado.",
         "- **Licencia sin confirmar.** El repositorio de origen es MIT, pero no declara la licencia de las imágenes ni de las\n"
         "  anotaciones. No se consultó a los autores; se trata como no redistribuible."),
    ],
}


def main():
    for rel, pares in CAMBIOS.items():
        p = RAIZ / rel
        s = p.read_bytes().decode("utf-8")
        crlf = "\r\n" in s
        s = s.replace("\r\n", "\n")
        for viejo, nuevo in pares:
            n = s.count(viejo)
            if n == 0 and nuevo in s:
                print("ya aplicado:", rel, viejo[:50])
                continue
            assert n == 1, (rel, n, viejo[:60])
            s = s.replace(viejo, nuevo)
            print("cambiado:", rel, viejo[:50])
        p.write_bytes((s.replace("\n", "\r\n") if crlf else s).encode("utf-8"))


if __name__ == "__main__":
    main()
