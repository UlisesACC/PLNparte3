"""
interfaz.py — Interfaz de consola de la Etapa 3.

Reutiliza lo de las etapas anteriores y agrega lo nuevo:
  1. Buscar reseñas cambiando entre el buscador LÉXICO de la Etapa 1
     (TF-IDF, mejor configuración) y el buscador SEMÁNTICO de la Etapa 3 (embeddings).
     Muestra el Top-10 con ID, puntuación y el sentimiento que predice el modelo afinado.
  2. Clasificar una reseña nueva (texto) o una del corpus (por su ID) con el
     DistilBERT afinado (fine-tuned).
  3. Ver la comparación de recuperación (Etapa I vs III) y las métricas de clasificación
     (Etapa II vs III).

Uso con menú:
    python interfaz.py

Uso directo:
    python interfaz.py buscar "game crashes and freezes" --modo semantico
    python interfaz.py buscar "game crashes and freezes" --modo lexico
    python interfaz.py clasificar "not worth the money"
    python interfaz.py clasificar --id 238220295
    python interfaz.py comparar
"""

import argparse

import numpy as np
import pandas as pd

import comun

_cache = {}


def recortar(texto, n=100):
    texto = " ".join(str(texto).split())
    return texto if len(texto) <= n else texto[: n - 3] + "..."


# ---------------------------------------------------------------------------
# Clasificador afinado (Tarea B)
# ---------------------------------------------------------------------------
def cargar_clasificador():
    if "clasificador" not in _cache:
        if not comun.CARPETA_MODELO_FINAL.exists():
            raise SystemExit("No existe el modelo afinado. Ejecuta primero: python ejecutar_todo.py")
        from transformers import AutoModelForSequenceClassification, AutoTokenizer
        tokenizer = AutoTokenizer.from_pretrained(str(comun.CARPETA_MODELO_FINAL))
        modelo = AutoModelForSequenceClassification.from_pretrained(str(comun.CARPETA_MODELO_FINAL))
        modelo.eval()
        _cache["clasificador"] = (tokenizer, modelo)
    return _cache["clasificador"]


def predecir_sentimiento(textos):
    import torch
    tokenizer, modelo = cargar_clasificador()
    entradas = tokenizer(list(textos), truncation=True, max_length=comun.MAX_LENGTH,
                         padding=True, return_tensors="pt")
    with torch.no_grad():
        probabilidades = torch.softmax(modelo(**entradas).logits, dim=-1).numpy()
    etiquetas = [comun.ETIQUETAS[i] for i in probabilidades.argmax(-1)]
    return etiquetas, probabilidades.max(-1)


# ---------------------------------------------------------------------------
# Buscadores
# ---------------------------------------------------------------------------
def buscar_lexico(consulta, top=10):
    """Mejor configuración de la Etapa 1: nombre del juego + reseña, TF-IDF, unigramas."""
    recuperacion = comun.importar_recuperacion_etapa1()
    corpus = recuperacion.read_corpus()
    try:
        modelo = recuperacion.load_model(corpus, "item_review", "tfidf", "unigram")
    except Exception as error:
        # Mismo vectorizador que recuperacion.build(), construido en memoria
        print(f"Aviso: no se pudo abrir el modelo de la Etapa 1 ({error}); se reconstruye igual en memoria.")
        from sklearn.feature_extraction.text import TfidfVectorizer
        vectorizador = TfidfVectorizer(ngram_range=(1, 1), token_pattern=r"(?u)\b\w+\b", lowercase=False)
        modelo = {"vectorizer": vectorizador,
                  "matrix": vectorizador.fit_transform(corpus["item_review_norm"])}
    hits = recuperacion.retrieve(corpus, modelo, consulta, top=top)
    return hits[["document_id", "rank", "score", "item_name", "review"]]


def buscar_semantico(consulta, top=10):
    """Etapa 3: embeddings all-MiniLM-L6-v2 del nombre del juego + reseña, similitud coseno."""
    archivo = comun.EMBEDDINGS / "doc_embeddings_item_review.npy"
    if not archivo.exists():
        raise SystemExit("Faltan los embeddings. Ejecuta primero: python ejecutar_todo.py")
    if "embeddings" not in _cache:
        from sentence_transformers import SentenceTransformer
        _cache["embeddings"] = (SentenceTransformer(comun.MODELO_EMBEDDINGS, device="cpu"),
                                np.load(archivo),
                                comun.leer_tsv(comun.CORPUS_NORMALIZADO))
    modelo, vectores, corpus = _cache["embeddings"]
    q = modelo.encode([consulta], normalize_embeddings=True, show_progress_bar=False)[0]
    puntajes = vectores @ q
    orden = np.argsort(-puntajes, kind="stable")[:top]
    sel = corpus.iloc[orden]
    return pd.DataFrame({"document_id": sel["doc_id"].tolist(), "rank": range(1, len(orden) + 1),
                         "score": puntajes[orden], "item_name": sel["item_name"].tolist(),
                         "review": sel["review"].tolist()})


def buscar(consulta, modo="semantico", top=10, sentimiento=True):
    hits = buscar_semantico(consulta, top) if modo == "semantico" else buscar_lexico(consulta, top)
    nombre = ("SEMÁNTICO (Etapa 3: embeddings all-MiniLM-L6-v2)" if modo == "semantico"
              else "LÉXICO (Etapa 1: TF-IDF item_review unigramas)")
    print(f"\nConsulta: {consulta!r}\nBuscador: {nombre}")
    hits["score"] = hits["score"].astype(float).round(4)
    if sentimiento:
        hits["sentimiento"], _ = predecir_sentimiento(hits["review"])
    hits["review"] = hits["review"].map(recortar)
    columnas = ["rank", "document_id", "score", "item_name"] + (["sentimiento"] if sentimiento else []) + ["review"]
    print(hits[columnas].to_string(index=False))


# ---------------------------------------------------------------------------
# Clasificación
# ---------------------------------------------------------------------------
def clasificar(texto=None, documento=None):
    real = None
    if documento is not None:
        datos = comun.leer_tsv(comun.DOCS_ETIQUETADOS)
        fila = datos[(datos["document_id"] == str(documento)) | (datos["doc_id_etapa1"] == str(documento))]
        if fila.empty:
            raise SystemExit(f"No existe el documento {documento} (usa el review_id o el doc_id de la Etapa 1).")
        fila = fila.iloc[0]
        texto, real = fila["text"], fila["label"]
        print(f"\nDocumento {fila['document_id']} (doc_id Etapa 1 = {fila['doc_id_etapa1']}, "
              f"partición = {fila['split']}, juego = {fila['item_name']})")
        print(f"Reseña: {recortar(texto, 300)}")
    etiqueta, prob = predecir_sentimiento([texto])
    print(f"Sentimiento predicho (DistilBERT afinado): {etiqueta[0]}  (confianza {prob[0]:.2f})")
    if real is not None:
        print(f"Etiqueta real: {real}  ->  {'ACIERTO' if real == etiqueta[0] else 'ERROR'}")


# ---------------------------------------------------------------------------
# Comparaciones
# ---------------------------------------------------------------------------
def comparar():
    archivo = comun.RESULTADOS / "retrieval_comparison_promedios.tsv"
    if not archivo.exists():
        raise SystemExit("Faltan resultados. Ejecuta primero: python ejecutar_todo.py")
    pd.set_option("display.width", 200)
    print("\n=== Tarea A · Recuperación Top-10 (15 consultas, mismos qrels) ===")
    print(pd.read_csv(archivo, sep="\t").to_string(index=False))
    print("\n=== Tarea B · Experimentos de fine-tuning (selección por macro-F1 en dev) ===")
    print(pd.read_csv(comun.RESULTADOS / "fine_tuning_experiments.tsv", sep="\t").to_string(index=False))
    print("\n=== Tarea B · Etapa II vs Etapa III (mismas particiones) ===")
    print(pd.read_csv(comun.RESULTADOS / "comparacion_etapa2_vs_etapa3.tsv", sep="\t").to_string(index=False))


def menu():
    while True:
        print("\n===== Opiniones de Steam · Etapa 3 =====")
        print("1. Buscar con el buscador SEMÁNTICO (embeddings)")
        print("2. Buscar con el buscador LÉXICO (mejor de la Etapa 1)")
        print("3. Clasificar un texto nuevo")
        print("4. Clasificar una reseña del corpus por su ID")
        print("5. Ver comparaciones y métricas")
        print("6. Salir")
        opcion = input("Elige una opción: ").strip()
        try:
            if opcion in ("1", "2"):
                buscar(input("Consulta: ").strip(), "semantico" if opcion == "1" else "lexico")
            elif opcion == "3":
                clasificar(texto=input("Escribe una reseña en inglés: "))
            elif opcion == "4":
                clasificar(documento=input("ID (review_id o doc_id de la Etapa 1): ").strip())
            elif opcion == "5":
                comparar()
            elif opcion == "6":
                break
            else:
                print("Opción no válida.")
        except SystemExit as aviso:
            print(aviso)


def main():
    parser = argparse.ArgumentParser(description="Interfaz de la Etapa 3")
    sub = parser.add_subparsers(dest="comando")
    b = sub.add_parser("buscar")
    b.add_argument("consulta")
    b.add_argument("--modo", choices=["semantico", "lexico"], default="semantico")
    b.add_argument("--top", type=int, default=10)
    b.add_argument("--sin-sentimiento", action="store_true")
    c = sub.add_parser("clasificar")
    c.add_argument("texto", nargs="?")
    c.add_argument("--id", dest="documento")
    sub.add_parser("comparar")
    args = parser.parse_args()
    if args.comando == "buscar":
        buscar(args.consulta, args.modo, args.top, not args.sin_sentimiento)
    elif args.comando == "clasificar":
        if not args.texto and not args.documento:
            parser.error("escribe un texto o usa --id")
        clasificar(args.texto, args.documento)
    elif args.comando == "comparar":
        comparar()
    else:
        menu()


if __name__ == "__main__":
    main()
