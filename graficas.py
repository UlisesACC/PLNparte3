"""
graficas.py — Figuras de la Etapa 3 (se guardan en resultados/figuras/).

Colores fijos en todas las figuras:
  azul    = método de la etapa anterior (Etapa I o Etapa II)
  naranja = método de la Etapa III (Transformers)
"""

import matplotlib

matplotlib.use("Agg")  # sin ventana: solo guarda PNG
import matplotlib.pyplot as plt
import numpy as np

AZUL = "#257de0"     # etapa anterior
NARANJA = "#f47230"  # Etapa III
ROJO = "#ec4647"     # empeora
GRIS = "#efefef"
TEXTO = "#191919"
TEXTO_2 = "#666666"


def _estilo(ax):
    for lado in ("top", "right"):
        ax.spines[lado].set_visible(False)
    ax.spines["left"].set_color("#cccccc")
    ax.spines["bottom"].set_color("#cccccc")
    ax.tick_params(colors=TEXTO_2, labelsize=10)
    ax.yaxis.grid(True, color="#e6e6e6", linewidth=0.8)
    ax.set_axisbelow(True)


def barras_agrupadas(categorias, valores_a, valores_b, nombre_a, nombre_b, titulo, ruta,
                     ylabel="valor", ylim=(0, 1)):
    """Dos barras por categoría (anterior vs Etapa III) con su valor encima."""
    x = np.arange(len(categorias))
    ancho = 0.38
    fig, ax = plt.subplots(figsize=(8, 4.2), dpi=160)
    b1 = ax.bar(x - ancho / 2 - 0.01, valores_a, ancho, color=AZUL, label=nombre_a)
    b2 = ax.bar(x + ancho / 2 + 0.01, valores_b, ancho, color=NARANJA, label=nombre_b)
    for barras in (b1, b2):
        for barra in barras:
            ax.annotate(f"{barra.get_height():.3f}",
                        (barra.get_x() + barra.get_width() / 2, barra.get_height()),
                        xytext=(0, 3), textcoords="offset points", ha="center",
                        fontsize=8.5, color=TEXTO)
    ax.set_xticks(x, categorias)
    ax.set_ylim(*ylim)
    ax.set_ylabel(ylabel, color=TEXTO_2)
    ax.set_title(titulo, color=TEXTO, fontsize=12, loc="left", pad=28)
    ax.legend(frameon=False, fontsize=9, loc="lower left", bbox_to_anchor=(0, 1.0), ncol=2)
    _estilo(ax)
    fig.tight_layout()
    fig.savefig(ruta)
    plt.close(fig)


def barras_diferencia(etiquetas, diferencias, titulo, ruta, ylabel):
    """Una barra por consulta: naranja si Etapa III mejora, rojo si empeora."""
    fig, ax = plt.subplots(figsize=(9, 4), dpi=160)
    colores = [NARANJA if d > 0 else (ROJO if d < 0 else "#999999") for d in diferencias]
    ax.bar(etiquetas, diferencias, color=colores, width=0.65)
    ax.axhline(0, color="#999999", linewidth=1)
    for i, d in enumerate(diferencias):
        ax.annotate(f"{d:+.2f}", (i, d), xytext=(0, 3 if d >= 0 else -11),
                    textcoords="offset points", ha="center", fontsize=8, color=TEXTO)
    ax.set_ylabel(ylabel, color=TEXTO_2)
    ax.set_title(titulo, color=TEXTO, fontsize=12, loc="left", pad=28)
    from matplotlib.patches import Patch
    ax.legend(handles=[Patch(color=NARANJA, label="Etapa III mejor"),
                       Patch(color=ROJO, label="Etapa III peor")],
              frameon=False, fontsize=9, loc="lower left", bbox_to_anchor=(0, 1.0), ncol=2)
    _estilo(ax)
    fig.tight_layout()
    fig.savefig(ruta)
    plt.close(fig)


def matriz_confusion(matriz, etiquetas, titulo, ruta):
    """Matriz de confusión con conteos (filas = real, columnas = predicho)."""
    matriz = np.asarray(matriz)
    fig, ax = plt.subplots(figsize=(4.4, 3.9), dpi=160)
    ax.imshow(matriz, cmap="Blues")
    limite = matriz.max() / 2
    for i in range(matriz.shape[0]):
        for j in range(matriz.shape[1]):
            ax.text(j, i, str(matriz[i, j]), ha="center", va="center", fontsize=13,
                    color="white" if matriz[i, j] > limite else TEXTO)
    ax.set_xticks(range(len(etiquetas)), etiquetas)
    ax.set_yticks(range(len(etiquetas)), etiquetas)
    ax.set_xlabel("Predicho", color=TEXTO_2)
    ax.set_ylabel("Real", color=TEXTO_2)
    ax.set_title(titulo, color=TEXTO, fontsize=11, loc="left")
    fig.tight_layout()
    fig.savefig(ruta)
    plt.close(fig)
