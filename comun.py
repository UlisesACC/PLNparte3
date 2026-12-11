"""
comun.py — Rutas, semilla y funciones compartidas de la Etapa 3.

Todos los scripts de esta carpeta importan este archivo para usar las MISMAS
rutas, la MISMA semilla y los MISMOS modelos. Así nadie tiene que acordarse de
dónde está cada archivo de las Etapas 1 y 2.
"""

import os
import platform
import random
import sys
from pathlib import Path

import numpy as np
import pandas as pd

# Descargas de Hugging Face más estables (igual que en los notebooks de la clase)
os.environ.setdefault("HF_HUB_DISABLE_XET", "1")
os.environ.setdefault("HF_HUB_DOWNLOAD_TIMEOUT", "120")
# Acentos sin errores en la consola de Windows / Git Bash
try:
    sys.stdout.reconfigure(encoding="utf-8")
except (AttributeError, ValueError):
    pass

# ---------------------------------------------------------------------------
# Rutas
# ---------------------------------------------------------------------------
CARPETA = Path(__file__).resolve().parent          # .../ETAPA 3/codigo_etapa3
RAIZ = CARPETA.parents[1]                           # carpeta principal del proyecto
ETAPA2 = RAIZ / "ETAPA 2" / "codigo_etapa2"

RESULTADOS = CARPETA / "resultados"
FIGURAS = RESULTADOS / "figuras"
EMBEDDINGS = CARPETA / "embeddings"
MODELOS = CARPETA / "modelos"

# Archivos congelados de la Etapa 1 (no se modifican)
CORPUS_NORMALIZADO = RAIZ / "opinions_normalized_corpus.tsv"
QUERIES = RAIZ / "queries.tsv"
QRELS = RAIZ / "qrels.tsv"
BENCHMARK_ETAPA1 = RAIZ / "benchmark"

# Archivos congelados de la Etapa 2 (no se modifican)
DOCS_ETIQUETADOS = ETAPA2 / "resultados" / "labeled_documents.tsv"
PREDICCIONES_ETAPA2 = ETAPA2 / "resultados" / "classification_predictions.tsv"
METRICAS_ETAPA2 = ETAPA2 / "resultados" / "classification_metrics.tsv"
CONFIG_ETAPA2 = ETAPA2 / "modelos" / "config_final.json"

# ---------------------------------------------------------------------------
# Decisiones de la Etapa 3 (se fijaron ANTES de ver resultados)
# ---------------------------------------------------------------------------
SEMILLA = 0  # la misma semilla que la Etapa 2

# Tarea A: modelo de embeddings (inglés, ligero, funciona en CPU).
# Se puede cambiar por una carpeta local con la variable de entorno MODELO_EMBEDDINGS.
MODELO_EMBEDDINGS = os.environ.get("MODELO_EMBEDDINGS", "sentence-transformers/all-MiniLM-L6-v2")

# Mejor configuración léxica de la Etapa 1 (mayor nDCG@10 y MRR en
# benchmark/comparativa_configuraciones.tsv): nombre del juego + reseña, TF-IDF, unigramas.
MEJOR_ETAPA1 = "item_review_tfidf_unigram"
# Control adicional: la configuración que se entregó en la Etapa 1 (solo reseña).
CONTROL_ETAPA1 = "review_tfidf_unigram"

# Tarea B: encoder Transformer para clasificación (inglés, ligero).
# Se puede cambiar por una carpeta local con la variable de entorno MODELO_CLASIFICACION.
MODELO_CLASIFICACION = os.environ.get("MODELO_CLASIFICACION", "distilbert/distilbert-base-uncased")
MAX_LENGTH = 256
ETIQUETAS = ["negative", "positive"]           # mismas clases de la Etapa 2
ETIQUETA_A_ID = {e: i for i, e in enumerate(ETIQUETAS)}

# Las dos configuraciones de fine-tuning (punto de partida de la especificación;
# el batch de 8 en vez de 16 da más pasos de entrenamiento con solo 420 reseñas).
EXPERIMENTOS_FT = [
    {"experiment_id": "FT01", "learning_rate": 2e-5, "epochs": 2, "batch_size": 8},
    {"experiment_id": "FT02", "learning_rate": 3e-5, "epochs": 3, "batch_size": 8},
]
CARPETA_MODELO_FINAL = MODELOS / "distilbert_sentimiento_final"


def preparar_carpetas():
    for carpeta in (RESULTADOS, FIGURAS, EMBEDDINGS, MODELOS):
        carpeta.mkdir(parents=True, exist_ok=True)


def fijar_semilla(semilla=SEMILLA):
    random.seed(semilla)
    np.random.seed(semilla)
    try:
        import torch
        torch.manual_seed(semilla)
    except ImportError:
        pass


def leer_tsv(ruta):
    return pd.read_csv(ruta, sep="\t", dtype=str, keep_default_na=False)


def guardar_tsv(df, nombre):
    ruta = RESULTADOS / nombre
    df.to_csv(ruta, sep="\t", index=False)
    print(f"  guardado: {ruta.relative_to(CARPETA)}")
    return ruta


def importar_recuperacion_etapa1():
    """Importa recuperacion.py de la Etapa 1 para reutilizar EXACTAMENTE sus
    métricas (compute_metrics) y su buscador léxico. Ese archivo usa rutas
    relativas, por eso se trabaja desde la carpeta principal."""
    os.chdir(RAIZ)
    if str(RAIZ) not in sys.path:
        sys.path.insert(0, str(RAIZ))
    import recuperacion
    return recuperacion


def describir_entorno():
    """Versiones de librerías y hardware, para la reproducibilidad."""
    lineas = [f"python={platform.python_version()}",
              f"sistema={platform.system()} {platform.release()}",
              f"procesador={platform.processor() or platform.machine()}",
              f"nucleos_cpu={os.cpu_count()}"]
    for paquete in ("torch", "transformers", "sentence_transformers", "accelerate",
                    "sklearn", "pandas", "numpy"):
        try:
            modulo = __import__(paquete)
            lineas.append(f"{paquete}={modulo.__version__}")
        except ImportError:
            lineas.append(f"{paquete}=no instalado")
    try:
        import torch
        if torch.cuda.is_available():
            lineas.append(f"gpu={torch.cuda.get_device_name(0)}")
        else:
            lineas.append("gpu=ninguna (CPU)")
    except ImportError:
        pass
    return lineas
