"""Aplica al tablero la paleta del tablero de OTIF (otif-compras-ml/assets/estilos.css y src/plots.py).

  python scripts/paleta_otif.py

Cinco colores: verde #405731, oro #B08A2D, azul #3F6F8F, gris #6B6B6B y teja #8C4A2D (el aviso de la plantilla
Uninorte, en lugar del marrón, porque aquí marca al modelo original y los avisos). Se conservan los nombres de las
constantes de src/plots.py para no tocar cada gráfico: AZUL pasa al azul de OTIF, NARANJA al oro, VERDE al verde,
GRIS al gris y VINO al teja. Idempotente: si un reemplazo ya se aplicó, lo informa y sigue.
"""
from pathlib import Path

RAIZ = Path(__file__).resolve().parents[1]

CAMBIOS = {
    "src/plots.py": [
        ('AZUL, NARANJA, VERDE, GRIS, VINO = "#1F4E79", "#D9822B", "#2A9D8F", "#6C757D", "#A4343A"',
         '# Paleta del tablero de OTIF: azul, oro, verde, gris y teja.\n'
         'AZUL, NARANJA, VERDE, GRIS, VINO = "#3F6F8F", "#B08A2D", "#405731", "#6B6B6B", "#8C4A2D"'),
        ('PALETA = [AZUL, NARANJA, VERDE, VINO, GRIS]', 'PALETA = [VERDE, NARANJA, AZUL, VINO, GRIS]'),
        ('font=dict(family="Lato, \'Segoe UI\', Arial, sans-serif", size=13, color="#2C3E50")',
         'font=dict(family="Lato, \'Segoe UI\', Arial, sans-serif", size=13, color="#333333")'),
        ('xaxis=dict(gridcolor="#E5E8EB", zerolinecolor="#C9CED3", linecolor="#9AA3AB", ticks="outside")',
         'xaxis=dict(gridcolor="#EEEEEE", zerolinecolor="#BBBBBB", linecolor="#BBBBBB", ticks="outside")'),
        ('yaxis=dict(gridcolor="#E5E8EB", zerolinecolor="#C9CED3", linecolor="#9AA3AB", ticks="outside")',
         'yaxis=dict(gridcolor="#EEEEEE", zerolinecolor="#BBBBBB", linecolor="#BBBBBB", ticks="outside")'),
        ('fillcolor="#F3F6F9", layer="below")', 'fillcolor="#F6F3EA", layer="below")'),
    ],
    "pages/modelos.py": [
        ('style_header={"fontWeight": "700", "backgroundColor": "#EEF2F6", "borderBottom": "2px solid #1F4E79"},',
         'style_header={"fontWeight": "700", "backgroundColor": "#F2EFE6", "borderBottom": "2px solid #405731"},'),
        ('"backgroundColor": "#FBEFEF",\n             "borderLeft": "4px solid #A4343A"},',
         '"backgroundColor": "#F6ECE6",\n             "borderLeft": "4px solid #8C4A2D"},'),
        ('style_header={"fontWeight": "700", "backgroundColor": "#EEF2F6"}),',
         'style_header={"fontWeight": "700", "backgroundColor": "#F2EFE6"}),'),
    ],
    "src/ui.py": [
        ('color="primary", dark=True, fixed="top", className="shadow-sm", id="navbar",',
         'color="#405731", dark=True, fixed="top", className="shadow-sm navbar-otif", id="navbar",'),
    ],
}

CSS = """body { padding-top: 64px; background: #FAFAF8; color: #333333; }
/* Paleta del tablero de OTIF: verde #405731, oro #B08A2D, azul #3F6F8F, gris #6B6B6B y teja #8C4A2D */
:root { --verde: #405731; --oro: #B08A2D; --azul: #3F6F8F; --gris: #6B6B6B; --teja: #8C4A2D; }
:root, [data-bs-theme=light] {
  --bs-primary: #405731; --bs-primary-rgb: 64, 87, 49;
  --bs-success: #B08A2D; --bs-success-rgb: 176, 138, 45;
  --bs-link-color: #B08A2D; --bs-link-color-rgb: 176, 138, 45; --bs-link-hover-color: #7A5F1F;
  --bs-link-hover-color-rgb: 122, 95, 31;
  --bs-warning: #8C4A2D; --bs-warning-rgb: 140, 74, 45;
}
a { color: var(--oro); } a:hover { color: #7A5F1F; }
h1, h2, h3, h4 { color: var(--verde); }
h1 { font-weight: 700; }
.navbar-otif { background-color: var(--verde) !important; }
.navbar-otif .nav-link { color: #FFFFFF; }
.navbar-otif .nav-link:hover { color: var(--oro) !important; }
.navbar-otif .nav-link.active { background: #FFFFFF; color: var(--verde) !important; border-radius: 4px 4px 0 0;
  padding-left: .7rem !important; padding-right: .7rem !important; }
.btn-primary { --bs-btn-bg: var(--verde); --bs-btn-border-color: var(--verde); --bs-btn-hover-bg: #2F4124;
  --bs-btn-hover-border-color: #2F4124; --bs-btn-active-bg: #2F4124; }
.alert-success { --bs-alert-bg: var(--oro); --bs-alert-color: #FFFFFF; --bs-alert-border-color: var(--oro); }
.alert-warning { --bs-alert-bg: var(--teja); --bs-alert-color: #FFFFFF; --bs-alert-border-color: var(--teja); }
.alert-info { --bs-alert-bg: #E8EFF3; --bs-alert-color: #24435A; --bs-alert-border-color: #BCD0DC; }
.nav-tabs .nav-link { color: var(--oro); } .nav-tabs .nav-link:hover { color: #7A5F1F; }
.nav-tabs .nav-link.active { color: var(--verde); font-weight: 600; border-top: 3px solid var(--oro); }
.form-check-input:checked { background-color: var(--verde); border-color: var(--verde); }
.card { border-color: #E3E0D8; }
.card-header { background: #F2EFE6; color: var(--verde); }
.pie { border-top: 1px solid #E3E0D8; font-size: 0.85rem; color: #555555; }
.interpretacion { font-size: 0.9rem; color: #333333; border-left: 3px solid var(--azul); padding-left: 10px; margin: 2px 0 18px 4px; min-height: 1.2em; }
.kpi-etiqueta { font-size: 0.8rem; text-transform: uppercase; letter-spacing: .04em; color: var(--gris); }
.kpi-valor { font-size: 1.9rem; font-weight: 700; color: var(--oro); line-height: 1.2; }
.sticky-filtros { position: sticky; top: 60px; z-index: 900; }
.filtros-globales { box-shadow: 0 2px 6px rgba(0,0,0,.08); }
.zona-carga { border: 2px dashed var(--verde); border-radius: 8px; padding: 22px; text-align: center; cursor: pointer; background: #F6F3EA; }
.zona-carga:hover, .zona-carga:focus-within { background: #EEE8D8; }
.zona-carga a { color: var(--verde); text-decoration: underline; }
.marcador-pendiente { border-left: 4px solid var(--teja); font-size: 0.9rem; }
.tabla-simple td, .tabla-simple th { font-size: 0.9rem; vertical-align: top; }
a:focus-visible, button:focus-visible, .nav-link:focus-visible { outline: 3px solid var(--oro); outline-offset: 2px; }
.comparacion-imagen { width: 100%; height: 270px; object-fit: contain; background: #EFEDE6; border-radius: 8px; }
.comparacion-referencia { border: 2px solid var(--verde); }
.comparacion-referencia .comparacion-imagen { height: 350px; }
.comparacion-fija { position: sticky; top: 80px; }
.portada { width: 100%; max-width: 760px; height: auto; display: block; margin: 0 auto; }
.ilustracion { width: 100%; height: auto; display: block; }
.ilustracion-pie { font-size: .82rem; color: var(--gris); margin-top: .3rem; }
@media (max-width: 991px) { .comparacion-fija { position: static; } .comparacion-referencia .comparacion-imagen { height: 270px; } }
@media (max-width: 767px) { .sticky-filtros { position: static; } h1 { font-size: 1.6rem; } }
"""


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
    (RAIZ / "assets" / "style.css").write_text(CSS, encoding="utf-8", newline="\n")
    print("escrito: assets/style.css")


if __name__ == "__main__":
    main()
