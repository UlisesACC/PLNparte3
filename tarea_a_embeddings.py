"""
tarea_a_embeddings.py — Tarea A de la Etapa 3: recuperación semántica con embeddings.

Qué hace, en orden:
  1. Lee las 600 reseñas de la Etapa 1 (mismos doc_id) y arma el texto de cada una
     SIN stemming, SIN stopwords y SIN lematizar (el modelo espera texto legible).
  2. Convierte cada reseña en UN vector (embedding) con un modelo preentrenado
     (all-MiniLM-L6-v2) y guarda los vectores en embeddings/.
     Si una reseña pasa el límite del modelo (256 tokens), se parte en trozos,
     se calcula un vector por trozo y se promedian (se explica en el reporte).
  3. Convierte las 15 consultas de queries.tsv en vectores con el MISMO modelo.
  4. Ordena los documentos por similitud coseno y guarda el Top-10 de cada consulta
     (embeddings_rankings.tsv).
  5. Calcula P@10, R@10, F1@10, RR/MRR y nDCG@10 con la MISMA función de la
     Etapa 1 (recuperacion.compute_metrics) y el MISMO qrels.tsv congelado.
  6. Compara contra la mejor configuración léxica de la Etapa 1 y guarda tablas,
     casos para el análisis y figuras.

Configuración principal (decidida antes de ver resultados): mismo campo que la
mejor configuración de la Etapa 1 -> nombre del juego + reseña ("item_review").
Control adicional: solo la reseña ("review") contra review_tfidf_unigram.

Uso (desde esta carpeta):
    python tarea_a_embeddings.py
"""

import json
import time

import numpy as np
import pandas as pd

import comun
import graficas

METRICAS = ["precision@10", "recall@10", "f1@10", "rr", "ndcg@10"]
NOMBRES_SALIDA = {"precision@10": "P_at_10", "recall@10": "R_at_10", "f1@10": "F1_at_10",
                  "rr": "RR", "ndcg@10": "nDCG_at_10"}
DIFICULTAD = {"1": "fácil", "2": "media", "3": "difícil"}


# ---------------------------------------------------------------------------
# 1. Textos de los documentos
# ---------------------------------------------------------------------------
def textos_documentos(corpus, campo):
    """Texto legible: solo se juntan espacios repetidos; nada de stemming ni stopwords."""
    reseñas = corpus["review"].map(lambda t: " ".join(str(t).split()))
    if campo == "item_review":
        return (corpus["item_name"] + ". " + reseñas).tolist()
    return reseñas.tolist()


def prefijos(nombre_modelo):
    """Algunos modelos (familia E5) piden prefijos; all-MiniLM no usa ninguno."""
    if "e5" in nombre_modelo.lower():
        return "query: ", "passage: "
    return "", ""


# ---------------------------------------------------------------------------
# 2. Embeddings con división en trozos para textos largos
# ---------------------------------------------------------------------------
def contar_tokens(modelo, texto):
    return len(modelo.tokenizer(texto, add_special_tokens=True, truncation=False)["input_ids"])


def partir_en_trozos(modelo, texto, limite):
    """Divide el texto por palabras en trozos que quepan en el límite de tokens."""
    palabras = texto.split()
    trozos, actual = [], []
    for palabra in palabras:
        candidato = actual + [palabra]
        if actual and contar_tokens(modelo, " ".join(candidato)) > limite:
            trozos.append(" ".join(actual))
            actual = [palabra]
        else:
            actual = candidato
    if actual:
        trozos.append(" ".join(actual))
    return trozos


def codificar_documentos(modelo, textos, prefijo_doc=""):
    """Un vector normalizado por documento. Los largos: promedio de sus trozos."""
    limite = modelo.max_seq_length
    vectores, info_trozos = [], []
    for texto in textos:
        texto = prefijo_doc + texto
        n_tokens = contar_tokens(modelo, texto)
        if n_tokens <= limite:
            trozos = [texto]
        else:
            trozos = partir_en_trozos(modelo, texto, limite)
        emb = modelo.encode(trozos, normalize_embeddings=True, show_progress_bar=False)
        vector = emb.mean(axis=0)
        vector = vector / np.linalg.norm(vector)   # se vuelve a normalizar el promedio
        vectores.append(vector)
        info_trozos.append({"tokens": n_tokens, "trozos": len(trozos)})
    return np.vstack(vectores).astype(np.float32), pd.DataFrame(info_trozos)


# ---------------------------------------------------------------------------
# 3-4. Ranking Top-10 por similitud coseno
# ---------------------------------------------------------------------------
def rankear(consultas, vectores_consultas, vectores_docs, doc_ids, top=10):
    # Con vectores normalizados, el producto punto ES la similitud coseno
    similitudes = vectores_consultas @ vectores_docs.T
    filas = []
    for i, (_, consulta) in enumerate(consultas.iterrows()):
        orden = np.argsort(-similitudes[i], kind="stable")[:top]   # 10 IDs distintos
        for rango, j in enumerate(orden, 1):
            filas.append({"query_id": consulta["query_id"], "document_id": doc_ids[j],
                          "rank": rango, "score": round(float(similitudes[i, j]), 6)})
    return pd.DataFrame(filas, columns=["query_id", "document_id", "rank", "score"])


# ---------------------------------------------------------------------------
# 5-6. Métricas y comparación
# ---------------------------------------------------------------------------
def metricas(recuperacion, consultas, qrels, rankings):
    return recuperacion.compute_metrics(consultas, qrels, rankings.astype(str))


def tabla_comparacion(por_modelo):
    """retrieval_comparison.tsv: query_id, model, P_at_10, R_at_10, F1_at_10, RR, nDCG_at_10."""
    filas = []
    for modelo, reporte in por_modelo.items():
        r = reporte.rename(columns=NOMBRES_SALIDA)
        r.insert(1, "model", modelo)
        filas.append(r)
    tabla = pd.concat(filas).sort_values(["query_id", "model"], kind="stable")
    columnas = ["query_id", "model"] + list(NOMBRES_SALIDA.values())
    return tabla[columnas + ["difficulty_level"]]


def tabla_promedios(tabla, base, nuevo):
    """Promedios generales y por dificultad, con la diferencia (Etapa III - Etapa I)."""
    filas = []
    grupos = [("general", tabla)] + [
        (f"{DIFICULTAD[n]} ({n})", tabla[tabla["difficulty_level"] == n]) for n in ("1", "2", "3")]
    for nombre, datos in grupos:
        for modelo in (base, nuevo):
            sub = datos[datos["model"] == modelo]
            fila = {"grupo": nombre, "model": modelo, "consultas": len(sub)}
            fila.update({c: round(sub[c].astype(float).mean(), 4) for c in NOMBRES_SALIDA.values()})
            filas.append(fila)
        fila = {"grupo": nombre, "model": "diferencia (Etapa III - Etapa I)",
                "consultas": len(datos) // 2}
        for c in NOMBRES_SALIDA.values():
            fila[c] = round(filas[-1][c] - filas[-2][c], 4)
        filas.append(fila)
    return pd.DataFrame(filas).rename(columns={"RR": "MRR"})


def casos(consultas, qrels, rank_base, rank_nuevo, reporte_base, reporte_nuevo, corpus):
    """Por consulta: qué relevantes encontró solo cada método y cómo cambió el top-3.
    Sirve para escribir el análisis de casos (mejora / sin mejora / empeora)."""
    rank_base = rank_base.assign(rank=rank_base["rank"].astype(int))
    rank_nuevo = rank_nuevo.assign(rank=rank_nuevo["rank"].astype(int))
    texto = dict(zip(corpus["doc_id"], corpus["review"]))
    juego = dict(zip(corpus["doc_id"], corpus["item_name"]))
    filas, detalle = [], []
    for _, q in consultas.iterrows():
        qid = q["query_id"]
        rel = dict(zip(qrels.loc[qrels["query_id"] == qid, "document_id"],
                       qrels.loc[qrels["query_id"] == qid, "relevance"].astype(int)))
        top_b = rank_base[rank_base["query_id"] == qid].sort_values("rank")["document_id"].astype(str).tolist()
        top_n = rank_nuevo[rank_nuevo["query_id"] == qid].sort_values("rank")["document_id"].astype(str).tolist()
        rb = reporte_base[reporte_base["query_id"] == qid].iloc[0]
        rn = reporte_nuevo[reporte_nuevo["query_id"] == qid].iloc[0]
        delta = rn["ndcg@10"] - rb["ndcg@10"]
        resultado = "mejora" if delta > 0.005 else ("empeora" if delta < -0.005 else "sin cambio")
        solo_n = [d for d in top_n if d in rel and d not in top_b]
        solo_b = [d for d in top_b if d in rel and d not in top_n]
        filas.append({
            "query_id": qid, "dificultad": DIFICULTAD[q["difficulty_level"]], "consulta": q["query"],
            "resultado": resultado,
            "nDCG_etapa1": round(rb["ndcg@10"], 4), "nDCG_embeddings": round(rn["ndcg@10"], 4),
            "dif_nDCG": round(delta, 4),
            "P10_etapa1": rb["precision@10"], "P10_embeddings": rn["precision@10"],
            "RR_etapa1": round(rb["rr"], 4), "RR_embeddings": round(rn["rr"], 4),
            "relevantes_solo_embeddings": ", ".join(f"{d}(rel={rel[d]})" for d in solo_n),
            "relevantes_solo_etapa1": ", ".join(f"{d}(rel={rel[d]})" for d in solo_b),
            "top3_etapa1": " | ".join(f"{d}(rel={rel.get(d, 0)})" for d in top_b[:3]),
            "top3_embeddings": " | ".join(f"{d}(rel={rel.get(d, 0)})" for d in top_n[:3]),
        })
        for modelo, top, ranking in (("Etapa I", top_b, rank_base), ("Embeddings", top_n, rank_nuevo)):
            puntajes = ranking[ranking["query_id"] == qid].sort_values("rank")["score"].tolist()
            for posicion, (doc, puntaje) in enumerate(zip(top, puntajes), 1):
                detalle.append({"query_id": qid, "consulta": q["query"], "metodo": modelo,
                                "rank": posicion, "document_id": doc, "score": round(float(puntaje), 4),
                                "relevance": rel.get(doc, 0), "item_name": juego[doc],
                                "review": " ".join(texto[doc].split())[:300]})
    return pd.DataFrame(filas), pd.DataFrame(detalle)


def comparar(recuperacion, consultas, qrels, corpus, rank_nuevo, config_base, etiqueta_nueva, sufijo=""):
    rank_base = comun.leer_tsv(comun.BENCHMARK_ETAPA1 / f"rankings_{config_base}.tsv")
    rep_base = metricas(recuperacion, consultas, qrels, rank_base)
    rep_nuevo = metricas(recuperacion, consultas, qrels, rank_nuevo)

    # Comprobación: las métricas recalculadas de la Etapa 1 deben coincidir con las guardadas
    guardadas = pd.read_csv(comun.BENCHMARK_ETAPA1 / "metricas_por_consulta_y_configuracion.tsv", sep="\t")
    guardadas = guardadas[guardadas["configuracion"] == config_base].reset_index(drop=True)
    if not np.allclose(guardadas["ndcg@10"].values, rep_base["ndcg@10"].values, atol=1e-9):
        raise ValueError(f"Las métricas recalculadas de {config_base} no coinciden con la Etapa 1.")

    etiqueta_base = f"Etapa I mejor ({config_base})" if not sufijo else f"Etapa I ({config_base})"
    tabla = tabla_comparacion({etiqueta_base: rep_base, etiqueta_nueva: rep_nuevo})
    promedios = tabla_promedios(tabla, etiqueta_base, etiqueta_nueva)
    casos_df, detalle = casos(consultas, qrels, rank_base, rank_nuevo, rep_base, rep_nuevo, corpus)
    return tabla, promedios, casos_df, detalle, etiqueta_base


def main():
    inicio = time.time()
    comun.preparar_carpetas()
    comun.fijar_semilla()
    recuperacion = comun.importar_recuperacion_etapa1()
    from sentence_transformers import SentenceTransformer

    corpus = comun.leer_tsv(comun.CORPUS_NORMALIZADO)
    consultas = recuperacion.get_queries()
    qrels = comun.leer_tsv(comun.QRELS)
    doc_ids = corpus["doc_id"].tolist()

    print(f"[Tarea A] Cargando el modelo de embeddings: {comun.MODELO_EMBEDDINGS}")
    modelo = SentenceTransformer(comun.MODELO_EMBEDDINGS, device="cpu")
    prefijo_q, prefijo_d = prefijos(comun.MODELO_EMBEDDINGS)
    vectores_q = modelo.encode([prefijo_q + c for c in consultas["query"]],
                               normalize_embeddings=True, show_progress_bar=False).astype(np.float32)

    resumen = {"modelo": comun.MODELO_EMBEDDINGS, "dimension": int(vectores_q.shape[1]),
               "limite_tokens": int(modelo.max_seq_length), "similitud": "coseno",
               "campo_principal": "item_review (nombre del juego + reseña)",
               "configuracion_etapa1": comun.MEJOR_ETAPA1}

    for campo, config_base, archivo, sufijo in (
            ("item_review", comun.MEJOR_ETAPA1, "embeddings_rankings.tsv", ""),
            ("review", comun.CONTROL_ETAPA1, "embeddings_rankings_control_review.tsv", "_control_review")):
        print(f"\n[Tarea A] Campo '{campo}': generando un vector por documento...")
        vectores_d, info = codificar_documentos(modelo, textos_documentos(corpus, campo), prefijo_d)
        np.save(comun.EMBEDDINGS / f"doc_embeddings_{campo}.npy", vectores_d)
        pd.DataFrame({"fila": range(len(doc_ids)), "doc_id": doc_ids}).to_csv(
            comun.EMBEDDINGS / "doc_ids.tsv", sep="\t", index=False)
        largos = int((info["trozos"] > 1).sum())
        print(f"  {vectores_d.shape[0]} vectores de dimensión {vectores_d.shape[1]}; "
              f"{largos} documentos pasaron {modelo.max_seq_length} tokens y se dividieron en trozos")
        resumen[f"documentos_divididos_{campo}"] = largos
        resumen[f"max_tokens_{campo}"] = int(info["tokens"].max())

        rankings = rankear(consultas, vectores_q, vectores_d, doc_ids)
        comun.guardar_tsv(rankings, archivo)

        etiqueta_nueva = f"Embeddings ({comun.MODELO_EMBEDDINGS.split('/')[-1]})"
        tabla, promedios, casos_df, detalle, etiqueta_base = comparar(
            recuperacion, consultas, qrels, corpus, rankings, config_base, etiqueta_nueva, sufijo)
        comun.guardar_tsv(tabla, f"retrieval_comparison{sufijo}.tsv")
        comun.guardar_tsv(promedios, f"retrieval_comparison{sufijo}_promedios.tsv")
        comun.guardar_tsv(casos_df, f"casos_recuperacion{sufijo}.tsv")
        comun.guardar_tsv(detalle, f"detalle_top10{sufijo}.tsv")

        print(promedios.to_string(index=False))
        if not sufijo:
            general = promedios[promedios["grupo"] == "general"].set_index("model")
            metricas_fig = ["P_at_10", "R_at_10", "F1_at_10", "MRR", "nDCG_at_10"]
            graficas.barras_agrupadas(
                ["P@10", "R@10", "F1@10", "MRR", "nDCG@10"],
                general.loc[etiqueta_base, metricas_fig].tolist(),
                general.loc[etiqueta_nueva, metricas_fig].tolist(),
                "Etapa I: TF-IDF (mejor léxico)", "Etapa III: embeddings MiniLM",
                "Recuperación Top-10: promedio de las 15 consultas",
                comun.FIGURAS / "A_promedios_etapa1_vs_embeddings.png")
            por_dif = promedios[promedios["grupo"] != "general"]
            graficas.barras_agrupadas(
                ["fácil", "media", "difícil"],
                por_dif[por_dif["model"] == etiqueta_base]["nDCG_at_10"].tolist(),
                por_dif[por_dif["model"] == etiqueta_nueva]["nDCG_at_10"].tolist(),
                "Etapa I: TF-IDF (mejor léxico)", "Etapa III: embeddings MiniLM",
                "nDCG@10 por dificultad de la consulta",
                comun.FIGURAS / "A_ndcg_por_dificultad.png", ylabel="nDCG@10")
            graficas.barras_diferencia(
                casos_df["query_id"].tolist(), casos_df["dif_nDCG"].tolist(),
                "Cambio de nDCG@10 por consulta (embeddings − Etapa I)",
                comun.FIGURAS / "A_diferencia_ndcg_por_consulta.png", "diferencia de nDCG@10")
            resumen["promedios"] = {m: general.loc[m].drop(["grupo", "consultas"], errors="ignore").to_dict()
                                    for m in general.index}
            resumen["consultas_mejoran"] = casos_df[casos_df["resultado"] == "mejora"]["query_id"].tolist()
            resumen["consultas_empeoran"] = casos_df[casos_df["resultado"] == "empeora"]["query_id"].tolist()
            resumen["consultas_sin_cambio"] = casos_df[casos_df["resultado"] == "sin cambio"]["query_id"].tolist()

    resumen["segundos"] = round(time.time() - inicio, 1)
    (comun.RESULTADOS / "resumen_tarea_a.json").write_text(
        json.dumps(resumen, indent=2, ensure_ascii=False, default=float), encoding="utf-8")
    print(f"\n[Tarea A] Lista en {resumen['segundos']} s. Resultados en resultados/.")


if __name__ == "__main__":
    main()
