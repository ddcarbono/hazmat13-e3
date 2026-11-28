"""Validación estadística del modelo original con las corridas de Colab ya integradas (sin test).

Unidad de análisis: la semilla. Cada semilla entrena los dos brazos (base DBNet y UNet-AT) con la misma inicialización
y el mismo orden de datos, así que las diferencias se toman pareadas por semilla. Es un análisis de validación, de
desarrollo: el contraste confirmatorio del protocolo (por grupo, en test, con Holm) no se calcula aquí.
"""
from __future__ import annotations

import itertools
import json
from functools import lru_cache

import numpy as np
import pandas as pd
import plotly.graph_objects as go

from . import data as D
from .plots import AZUL, GRIS, NARANJA, VINO

BRAZOS = {"unetat_dbnet": "Base DBNet", "unetat_dbnet_at": "UNet-AT"}
SEMILLA_BOOT = 20261127


@lru_cache(maxsize=1)
def corridas() -> pd.DataFrame:
    return pd.read_csv(D.DATA_DIR / "avance_colab_corridas.csv")


@lru_cache(maxsize=1)
def curvas() -> pd.DataFrame:
    return pd.read_csv(D.DATA_DIR / "avance_colab_curvas.csv")


@lru_cache(maxsize=1)
def potencia() -> dict:
    return json.loads((D.DATA_DIR / "potencia_e3.json").read_text(encoding="utf-8"))


def pares() -> pd.DataFrame:
    """Una fila por semilla con el mejor Dice de validación de cada brazo y la diferencia UNet-AT − base."""
    c = corridas()
    t = c[c.modelo.isin(BRAZOS)].pivot_table(index="semilla", columns="modelo", values="dice_val")
    t = t.dropna().rename(columns={"unetat_dbnet": "base", "unetat_dbnet_at": "orig"}).reset_index()
    t["d"] = t["orig"] - t["base"]
    return t.sort_values("semilla").reset_index(drop=True)


def wilcoxon_exacto(d: np.ndarray) -> tuple[float, float]:
    """Wilcoxon de rangos con signo, bilateral, exacto por enumeración de los 2^n signos (n <= 16). Devuelve (W+, p).
    Los ceros se descartan; los empates de |d| reciben rango medio."""
    d = np.asarray(d, float)
    d = d[d != 0]
    n = len(d)
    if n == 0:
        return 0.0, 1.0
    rangos = pd.Series(np.abs(d)).rank().to_numpy()
    w = float(rangos[d > 0].sum())
    total = rangos.sum()
    dist = np.array([sum(r for r, s in zip(rangos, signos) if s) for signos in itertools.product((0, 1), repeat=n)])
    centro = total / 2
    p = float(np.mean(np.abs(dist - centro) >= abs(w - centro) - 1e-12))
    return w, min(1.0, p)


def bootstrap_ic(d: np.ndarray, nivel: float = 0.95, b: int = 10000) -> tuple[float, float]:
    """IC percentil de la media remuestreando semillas (semilla fija)."""
    rng = np.random.default_rng(SEMILLA_BOOT)
    d = np.asarray(d, float)
    medias = d[rng.integers(0, len(d), size=(b, len(d)))].mean(axis=1)
    a = (1 - nivel) / 2
    return float(np.quantile(medias, a)), float(np.quantile(medias, 1 - a))


def resumen() -> dict:
    p = pares()
    d = p.d.to_numpy()
    w, pw = wilcoxon_exacto(d)
    lo, hi = bootstrap_ic(d)
    lo90, _ = bootstrap_ic(d, 0.90)
    de = float(d.std(ddof=1))
    return {"n": len(d), "media_base": float(p.base.mean()), "media_at": float(p.orig.mean()), "media_d": float(d.mean()),
            "de_d": de, "ic95": (lo, hi), "ic90_inf": lo90, "w_mas": w, "p_wilcoxon": pw,
            "gana_at": int((d > 0).sum()), "dz": float(d.mean() / de) if de > 0 else float("nan")}


def fig_pareadas() -> go.Figure:
    p = pares()
    f = go.Figure()
    for _, r in p.iterrows():
        f.add_trace(go.Scatter(x=["Base DBNet", "UNet-AT"], y=[r.base, r.orig], mode="lines+markers",
                               line=dict(color=VINO if r.d < 0 else AZUL, width=1.4), marker=dict(size=7),
                               name=f"semilla {int(r.semilla)}", hovertemplate="semilla " + str(int(r.semilla)) +
                               "<br>%{x}: %{y:.4f}<extra></extra>", showlegend=False))
    f.update_layout(title="Mejor Dice de validación por semilla, pareado entre brazos", height=380,
                    yaxis_title="Dice de validación", margin=dict(l=60, r=20, t=60, b=40))
    return f


def fig_diferencias() -> go.Figure:
    p = pares()
    s = resumen()
    lo, hi = s["ic95"]
    f = go.Figure()
    f.add_trace(go.Bar(x=p.semilla.astype(int).astype(str), y=p.d, marker_color=[VINO if v < 0 else AZUL for v in p.d],
                       hovertemplate="semilla %{x}<br>UNet-AT − base: %{y:+.4f}<extra></extra>", showlegend=False))
    f.add_hrect(y0=lo, y1=hi, fillcolor=GRIS, opacity=0.15, line_width=0)
    f.add_hline(y=s["media_d"], line=dict(color=GRIS, dash="dash"),
                annotation_text=f"media {s['media_d']:+.4f}; IC 95 % [{lo:+.4f}; {hi:+.4f}]".replace(".", ","), annotation_position="top left")
    for v, txt in ((0.02, "+δ"), (-0.02, "−δ")):
        f.add_hline(y=v, line=dict(color=NARANJA, dash="dot", width=1), annotation_text=txt, annotation_position="right")
    f.update_layout(title="Diferencia UNet-AT − base por semilla", height=380, xaxis_title="Semilla",
                    yaxis_title="Δ Dice de validación", margin=dict(l=60, r=40, t=60, b=40))
    return f


def fig_curvas() -> go.Figure:
    c = curvas()
    f = go.Figure()
    for m, color in (("unetat_dbnet", AZUL), ("unetat_dbnet_at", VINO)):
        x = c[c.modelo == m]
        if x.empty:
            continue
        g = x.groupby("epoca").dice_val.agg(["mean", "min", "max", "count"]).reset_index()
        f.add_trace(go.Scatter(x=pd.concat([g.epoca, g.epoca[::-1]]), y=pd.concat([g["max"], g["min"][::-1]]),
                               fill="toself", fillcolor=color, opacity=0.12, line=dict(width=0), hoverinfo="skip",
                               showlegend=False))
        f.add_trace(go.Scatter(x=g.epoca, y=g["mean"], mode="lines", line=dict(color=color, width=2), name=BRAZOS[m],
                               customdata=g["count"],
                               hovertemplate="época %{x}<br>media %{y:.4f}<br>semillas activas %{customdata}<extra></extra>"))
    f.update_layout(title="Dice de validación por época (media y rango entre semillas)", height=380,
                    xaxis_title="Época", yaxis_title="Dice de validación", legend=dict(orientation="h", y=-0.2),
                    margin=dict(l=60, r=20, t=60, b=40))
    return f


def tabla_potencia() -> list[dict]:
    nombres = D.nombres()
    filas = []
    for r in potencia()["validacion"]["filas"]:
        filas.append({"Rival": nombres.get(r["rival"], r["rival"]), "σ de la diferencia": round(r["sigma_d"], 4),
                      "Semillas necesarias (δ = 0,02, potencia 0,90)": r["R_necesario"],
                      "MDD con 10 semillas": round(r["MDD_R10"], 4), "Potencia con 10 semillas": round(r["potencia_R10"], 2)})
    return sorted(filas, key=lambda f: f["MDD con 10 semillas"])
