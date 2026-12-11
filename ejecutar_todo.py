"""
ejecutar_todo.py — Corre TODA la Etapa 3 con un solo comando.

    python ejecutar_todo.py

1. Tarea A: recuperación semántica con embeddings y comparación con la Etapa 1.
2. Tarea B: fine-tuning de DistilBERT (FT01 y FT02) y comparación con la Etapa 2.
3. Guarda resultados/entorno_etapa3.txt (versiones, hardware, semilla, tiempos).

La primera vez descarga los modelos de Hugging Face (~90 MB + ~270 MB); necesita internet.
"""

import time

import comun
import tarea_a_embeddings
import tarea_b_finetuning


def main():
    inicio = time.time()
    print("=" * 70 + "\nETAPA 3 · Tarea A · Recuperación semántica\n" + "=" * 70)
    t = time.time()
    tarea_a_embeddings.main()
    minutos_a = (time.time() - t) / 60

    print("\n" + "=" * 70 + "\nETAPA 3 · Tarea B · Fine-tuning de DistilBERT\n" + "=" * 70)
    t = time.time()
    tarea_b_finetuning.main()
    minutos_b = (time.time() - t) / 60

    lineas = comun.describir_entorno() + [
        f"semilla={comun.SEMILLA}",
        f"modelo_embeddings={comun.MODELO_EMBEDDINGS}",
        f"modelo_clasificacion={comun.MODELO_CLASIFICACION}",
        f"max_length_clasificacion={comun.MAX_LENGTH}",
        f"experimentos_ft={comun.EXPERIMENTOS_FT}",
        f"minutos_tarea_a={minutos_a:.2f}",
        f"minutos_tarea_b={minutos_b:.2f}",
        f"minutos_total={(time.time() - inicio) / 60:.2f}",
    ]
    (comun.RESULTADOS / "entorno_etapa3.txt").write_text("\n".join(lineas) + "\n", encoding="utf-8")
    print("\n" + "\n".join(lineas))
    print("\nListo. Revisa la carpeta resultados/ y prueba: python interfaz.py")


if __name__ == "__main__":
    main()
