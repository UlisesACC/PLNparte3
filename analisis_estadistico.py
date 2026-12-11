"""
analisis_estadistico.py — ¿Las diferencias de la Etapa 3 podrían ser casualidad?

Complemento (no lo pide la especificación). Solo LEE resultados que ya existen;
no entrena ni cambia nada. Se corre después de ejecutar_todo.py:

    python analisis_estadistico.py

Pruebas:
  Tarea A (15 consultas, emparejadas):
    - conteo de consultas que mejoran / empeoran y prueba de signos exacta
    - prueba de Wilcoxon de rangos con signo sobre la diferencia de nDCG@10
    - intervalo bootstrap del 95 % para la diferencia media de nDCG@10
  Tarea B (90 reseñas de test, emparejadas):
    - prueba de McNemar exacta (reseñas donde solo uno de los dos modelos acierta)
    - intervalo bootstrap del 95 % para la diferencia de macro-F1

Interpretación: si el intervalo incluye el 0 o p > 0.05, la mejora observada
no se puede distinguir del azar con tan pocos datos (15 consultas, 14 negativas).
"""

import numpy as np
import pandas as pd
from scipy.stats import binomtest, wilcoxon
from sklearn.metrics import f1_score

import comun

REPETICIONES = 10_000


def intervalo_bootstrap(valores_fn, n, semilla=comun.SEMILLA):
    rng = np.random.default_rng(semilla)
    estadisticos = [valores_fn(rng.integers(0, n, n)) for _ in range(REPETICIONES)]
    return np.percentile(estadisticos, [2.5, 97.5])


def tarea_a():
    tabla = pd.read_csv(comun.RESULTADOS / "retrieval_comparison.tsv", sep="\t")
    base = tabla[tabla["model"].str.startswith("Etapa I")].set_index("query_id")["nDCG_at_10"]
    nuevo = tabla[tabla["model"].str.startswith("Embeddings")].set_index("query_id")["nDCG_at_10"]
    diferencia = (nuevo - base.loc[nuevo.index]).values
    mejoran, empeoran = int((diferencia > 0).sum()), int((diferencia < 0).sum())
    p_signos = binomtest(mejoran, mejoran + empeoran, 0.5).pvalue
    p_wilcoxon = wilcoxon(diferencia).pvalue
    bajo, alto = intervalo_bootstrap(lambda i: diferencia[i].mean(), len(diferencia))
    return [
        {"tarea": "A", "comparacion": "nDCG@10 embeddings - Etapa I (15 consultas)",
         "diferencia_observada": round(diferencia.mean(), 4),
         "detalle": f"mejoran {mejoran}, empeoran {empeoran}, iguales {len(diferencia) - mejoran - empeoran}",
         "prueba": "signos exacta", "p_valor": round(p_signos, 4),
         "ic95_bajo": round(bajo, 4), "ic95_alto": round(alto, 4)},
        {"tarea": "A", "comparacion": "nDCG@10 embeddings - Etapa I (15 consultas)",
         "diferencia_observada": round(diferencia.mean(), 4), "detalle": "rangos con signo",
         "prueba": "Wilcoxon", "p_valor": round(p_wilcoxon, 4),
         "ic95_bajo": round(bajo, 4), "ic95_alto": round(alto, 4)},
    ]


def tarea_b():
    etapa3 = comun.leer_tsv(comun.RESULTADOS / "classification_predictions.tsv")
    etapa2 = comun.leer_tsv(comun.PREDICCIONES_ETAPA2)
    etapa2 = etapa2[etapa2["split"] == "test"][["document_id", "predicted_label"]]
    union = etapa3.merge(etapa2, on="document_id", suffixes=("_e3", "_e2"))
    real = union["gold_label"].values
    p3, p2 = union["predicted_label_e3"].values, union["predicted_label_e2"].values
    solo_e3 = int(((p3 == real) & (p2 != real)).sum())
    solo_e2 = int(((p3 != real) & (p2 == real)).sum())
    p_mcnemar = binomtest(solo_e3, solo_e3 + solo_e2, 0.5).pvalue

    def dif_macro_f1(i):
        return (f1_score(real[i], p3[i], average="macro", labels=comun.ETIQUETAS, zero_division=0)
                - f1_score(real[i], p2[i], average="macro", labels=comun.ETIQUETAS, zero_division=0))

    observada = dif_macro_f1(np.arange(len(real)))
    bajo, alto = intervalo_bootstrap(dif_macro_f1, len(real))
    return [{"tarea": "B", "comparacion": "macro-F1 test DistilBERT - Etapa II (90 reseñas)",
             "diferencia_observada": round(observada, 4),
             "detalle": f"solo acierta Etapa III {solo_e3}, solo acierta Etapa II {solo_e2}",
             "prueba": "McNemar exacta", "p_valor": round(p_mcnemar, 4),
             "ic95_bajo": round(bajo, 4), "ic95_alto": round(alto, 4)}]


def main():
    filas = tarea_a() + tarea_b()
    tabla = pd.DataFrame(filas)
    comun.guardar_tsv(tabla, "pruebas_estadisticas.tsv")
    print(tabla.to_string(index=False))


if __name__ == "__main__":
    main()
