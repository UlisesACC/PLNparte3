# Etapa 3 — Métodos con Transformers (Opiniones de Steam)

Dos tareas obligatorias, cada una comparada con la mejor versión de su etapa anterior:

| Tarea | Qué se hace | Se compara contra |
|---|---|---|
| A · Recuperación semántica | Cada reseña se vuelve un vector con `sentence-transformers/all-MiniLM-L6-v2`; las 15 consultas también; se ordena por similitud coseno y se toma el Top-10 | Mejor configuración léxica de la Etapa 1: `item_review_tfidf_unigram` (nDCG@10 = 0.3121) |
| B · Fine-tuning supervisado | `distilbert/distilbert-base-uncased` con cabeza de clasificación, afinado para negative / positive con las particiones de la Etapa 2; dos configuraciones (FT01, FT02) | Mejor clasificador de la Etapa 2: C080 LogisticRegression (macro-F1 test = 0.7411) |

No se usan LLMs generativos. No se modifica ningún archivo de las Etapas 1 y 2: solo se leen.

## Requisitos

Python 3.10 o posterior. Desde la carpeta principal del proyecto (Git Bash en Windows):

```bash
cd "ETAPA 3/codigo_etapa3"
python -m pip install -r requirements.txt
```

La primera ejecución descarga los modelos desde Hugging Face (necesita internet): unos 90 MB
para MiniLM y unos 270 MB para DistilBERT. Se guardan en la caché de Hugging Face del usuario.
No hace falta cuenta ni token.

## Cómo ejecutar (desde `ETAPA 3/codigo_etapa3`)

```bash
python ejecutar_todo.py      # Tarea A + Tarea B + entorno (en CPU, unos 10-20 min)
python interfaz.py           # menú interactivo
python interfaz.py buscar "game crashes and freezes" --modo semantico
python interfaz.py buscar "game crashes and freezes" --modo lexico
python interfaz.py clasificar "not worth the money"
python interfaz.py clasificar --id 238220295
python interfaz.py comparar
```

También se puede correr cada tarea sola: `python tarea_a_embeddings.py` y `python tarea_b_finetuning.py`.

Complemento opcional (solo lee resultados, no entrena): `python analisis_estadistico.py` → prueba de signos,
Wilcoxon, McNemar e intervalos bootstrap para saber si las diferencias podrían deberse al azar.

## Decisiones (fijadas antes de ver resultados)

- **Benchmark congelado:** mismo corpus (600 reseñas, mismos `doc_id`), mismas 15 consultas
  (`queries.tsv`) y mismos juicios (`qrels.tsv`). Las métricas se calculan con la función
  `compute_metrics` de `recuperacion.py` de la Etapa 1 (mismas definiciones).
- **Campo de texto (Tarea A):** el mismo de la mejor configuración de la Etapa 1, nombre del juego +
  reseña (`"Counter-Strike 2. i personally havent found any cheaters yet"`). Como control se repite
  solo con la reseña y se compara con `review_tfidf_unigram`.
- **Sin preprocesamiento agresivo:** el modelo recibe el texto original (sin stemming, stopwords ni
  lematización).
- **Textos largos (Tarea A):** el límite de MiniLM es 256 tokens. Si una reseña lo pasa, se divide por
  palabras en trozos que quepan, se calcula un vector por trozo, se promedian y se normaliza.
- **Particiones (Tarea B):** exactamente las de la Etapa 2 (420 train / 90 dev / 90 test, semilla 0).
  Entrada = texto de la reseña; etiqueta = recomendación de Steam (`rating`), que nunca se usa como entrada.
- **Configuraciones:** FT01 (lr 2e-5, 2 épocas) y FT02 (lr 3e-5, 3 épocas); ambas con batch 8,
  `max_length` 256 (truncado, relleno dinámico por lote), weight decay 0.01, 10 % de calentamiento, semilla 0.
- **Selección:** la de mayor macro-F1 en dev. Test se evalúa **una sola vez** con el checkpoint elegido
  (entrenado solo con train; no se reentrena con train+dev).

## Archivos que genera (`resultados/`)

| Archivo | Contenido |
|---|---|
| `embeddings_rankings.tsv` | query_id, document_id, rank, score (Top-10 de las 15 consultas) |
| `retrieval_comparison.tsv` | Métricas por consulta: Etapa I mejor vs embeddings |
| `retrieval_comparison_promedios.tsv` | Promedios generales y por dificultad, con diferencias |
| `casos_recuperacion.tsv`, `detalle_top10.tsv` | Consultas que mejoran / empeoran y sus Top-10 con relevancias |
| `*_control_review*` | Lo mismo con solo la reseña (control) |
| `fine_tuning_experiments.tsv` | experiment_id, checkpoint, max_length, learning_rate, epochs, batch_size, seed, dev_macro_f1, selected |
| `fine_tuning_detalle.tsv` | Métricas de dev completas, macro-F1 por época y minutos de entrenamiento |
| `classification_metrics.tsv` | Dev de FT01 y FT02 y test del elegido |
| `classification_predictions.tsv` | Predicciones finales en test del modelo elegido |
| `classification_report_test.txt` | F1 por clase y matriz de confusión en test |
| `comparacion_etapa2_vs_etapa3.tsv` | Etapa II mejor vs DistilBERT en dev y test, con diferencias en puntos porcentuales |
| `casos_clasificacion_vs_etapa2.tsv`, `errores_test_finetuning.tsv`, `errores_dev_finetuning.tsv` | Errores y casos que mejoran o empeoran |
| `entorno_etapa3.txt` | Versiones, hardware, semilla y tiempos |
| `pruebas_estadisticas.tsv` | Pruebas pareadas e intervalos bootstrap (complemento) |
| `figuras/` | Gráficas para el reporte y la presentación |

Otras carpetas: `embeddings/` (un vector por documento, `.npy`) y `modelos/distilbert_sentimiento_final/`
(checkpoint afinado elegido, ~270 MB).
