"""
tarea_b_finetuning.py — Tarea B de la Etapa 3: fine-tuning de un Transformer
(DistilBERT) para clasificar el sentimiento de las reseñas (negative / positive).

Qué hace, en orden:
  1. Lee las MISMAS particiones train / dev / test de la Etapa 2
     (ETAPA 2/codigo_etapa2/resultados/labeled_documents.tsv).
     Entrada X = texto de la reseña. Salida y = label (negative / positive), que
     viene de la recomendación de Steam (rating). El rating NO se usa como entrada.
  2. Entrena DOS configuraciones (FT01 y FT02) solo con train y las califica en dev.
  3. Elige la de mayor macro-F1 en dev (en empate se queda FT01, la más barata).
  4. Evalúa la elegida UNA sola vez en test y la compara con el mejor modelo de la
     Etapa 2 sobre las mismas 90 reseñas de test.
  5. Guarda el modelo elegido, las tablas que pide la especificación, los errores
     para el análisis y las figuras.

Protocolo final: se CONSERVA el checkpoint elegido (entrenado solo con train).
No se reentrena con train+dev. Nota: el modelo final de la Etapa 2 sí se reentrenó
con train+dev (510 reseñas); el Transformer usó 420. Si hay ventaja, es para la Etapa 2.

Uso (desde esta carpeta):
    python tarea_b_finetuning.py
"""

import json
import shutil
import tempfile
import time

import numpy as np
import pandas as pd
from sklearn.metrics import (accuracy_score, classification_report, confusion_matrix,
                             precision_recall_fscore_support)

import comun
import graficas


# ---------------------------------------------------------------------------
# Datos
# ---------------------------------------------------------------------------
def cargar_particiones():
    datos = comun.leer_tsv(comun.DOCS_ETIQUETADOS)
    columnas = {"document_id", "text", "label", "split", "rating"}
    if columnas - set(datos.columns):
        raise ValueError(f"Faltan columnas en labeled_documents.tsv: {columnas - set(datos.columns)}")
    if not set(datos["label"]) <= set(comun.ETIQUETAS):
        raise ValueError("Hay etiquetas distintas de negative / positive.")
    return {s: datos[datos["split"] == s].reset_index(drop=True) for s in ("train", "dev", "test")}


class DatasetResenas:
    """Convierte las reseñas en números (input_ids) para el modelo.
    Solo se trunca: el relleno (padding) lo hace el DataCollator por lote."""

    def __init__(self, tokenizer, textos, etiquetas=None):
        self.codificado = tokenizer(list(textos), truncation=True, max_length=comun.MAX_LENGTH)
        self.etiquetas = None if etiquetas is None else [comun.ETIQUETA_A_ID[e] for e in etiquetas]

    def __len__(self):
        return len(self.codificado["input_ids"])

    def __getitem__(self, i):
        item = {k: v[i] for k, v in self.codificado.items()}
        if self.etiquetas is not None:
            item["labels"] = self.etiquetas[i]
        return item


# ---------------------------------------------------------------------------
# Métricas
# ---------------------------------------------------------------------------
def calcular_metricas(reales, predichos):
    p, r, f, s = precision_recall_fscore_support(reales, predichos, labels=comun.ETIQUETAS,
                                                 zero_division=0)
    mp, mr, mf, _ = precision_recall_fscore_support(reales, predichos, labels=comun.ETIQUETAS,
                                                    average="macro", zero_division=0)
    m = {"accuracy": accuracy_score(reales, predichos), "macro_precision": mp,
         "macro_recall": mr, "macro_f1": mf}
    for i, e in enumerate(comun.ETIQUETAS):
        m[f"precision_{e}"], m[f"recall_{e}"], m[f"f1_{e}"], m[f"support_{e}"] = p[i], r[i], f[i], int(s[i])
    m["confusion_matrix"] = confusion_matrix(reales, predichos, labels=comun.ETIQUETAS).tolist()
    return m


def metricas_para_trainer(pred):
    predichos = [comun.ETIQUETAS[i] for i in pred.predictions.argmax(-1)]
    reales = [comun.ETIQUETAS[i] for i in pred.label_ids]
    m = calcular_metricas(reales, predichos)
    return {"accuracy": m["accuracy"], "macro_f1": m["macro_f1"]}


def predecir(trainer, dataset):
    salida = trainer.predict(dataset)
    return [comun.ETIQUETAS[i] for i in salida.predictions.argmax(-1)]


# ---------------------------------------------------------------------------
# Entrenamiento de una configuración
# ---------------------------------------------------------------------------
def entrenar(config, tokenizer, ds_train, ds_dev):
    from transformers import (AutoModelForSequenceClassification, DataCollatorWithPadding,
                              Trainer, TrainingArguments, set_seed)
    set_seed(comun.SEMILLA)
    modelo = AutoModelForSequenceClassification.from_pretrained(
        comun.MODELO_CLASIFICACION, num_labels=len(comun.ETIQUETAS),
        id2label=dict(enumerate(comun.ETIQUETAS)), label2id=comun.ETIQUETA_A_ID)
    carpeta_temporal = tempfile.mkdtemp(prefix=f"etapa3_{config['experiment_id']}_")
    argumentos = TrainingArguments(
        output_dir=carpeta_temporal,
        learning_rate=config["learning_rate"],
        num_train_epochs=config["epochs"],
        per_device_train_batch_size=config["batch_size"],
        per_device_eval_batch_size=32,
        weight_decay=0.01,
        warmup_steps=0.1,           # 10 % de los pasos con calentamiento
        eval_strategy="epoch",      # mide dev al final de cada época (solo para registro)
        save_strategy="no",         # no guarda checkpoints intermedios
        logging_strategy="epoch",
        seed=comun.SEMILLA,
        data_seed=comun.SEMILLA,
        report_to="none",
        disable_tqdm=False,
        dataloader_pin_memory=False,
    )
    trainer = Trainer(model=modelo, args=argumentos, train_dataset=ds_train, eval_dataset=ds_dev,
                      data_collator=DataCollatorWithPadding(tokenizer),
                      processing_class=tokenizer, compute_metrics=metricas_para_trainer)
    inicio = time.time()
    trainer.train()
    minutos = (time.time() - inicio) / 60
    por_epoca = [round(r["eval_macro_f1"], 4) for r in trainer.state.log_history if "eval_macro_f1" in r]
    shutil.rmtree(carpeta_temporal, ignore_errors=True)
    return trainer, minutos, por_epoca


# ---------------------------------------------------------------------------
# Etapa 2 (línea base congelada)
# ---------------------------------------------------------------------------
def leer_etapa2():
    config = json.loads(comun.CONFIG_ETAPA2.read_text(encoding="utf-8"))
    metricas = pd.read_csv(comun.METRICAS_ETAPA2, sep="\t")
    dev = metricas[(metricas["experiment_id"] == config["experiment_id"]) & (metricas["split"] == "dev")].iloc[0]
    test = metricas[(metricas["experiment_id"] == "test") & (metricas["split"] == "test")].iloc[0]
    preds = comun.leer_tsv(comun.PREDICCIONES_ETAPA2)
    preds_test = preds[preds["split"] == "test"][["document_id", "predicted_label"]]
    nombre = f"Etapa II mejor ({config['experiment_id']} {config['config']['modelo']})"
    return config, dev, test, preds_test, nombre


def fila_comparacion(modelo, split, m):
    fila = {"model": modelo, "split": split}
    for c in ("accuracy", "macro_precision", "macro_recall", "macro_f1", "f1_negative", "f1_positive"):
        fila[c] = round(float(m[c]), 4)
    cm = m["confusion_matrix"]
    fila["confusion_matrix"] = cm if isinstance(cm, str) else json.dumps(cm)
    return fila


# ---------------------------------------------------------------------------
# Principal
# ---------------------------------------------------------------------------
def main():
    from transformers import AutoTokenizer
    comun.preparar_carpetas()
    comun.fijar_semilla()
    particiones = cargar_particiones()
    print("[Tarea B] Particiones de la Etapa 2:",
          {s: len(d) for s, d in particiones.items()})

    print(f"[Tarea B] Modelo preentrenado: {comun.MODELO_CLASIFICACION}")
    tokenizer = AutoTokenizer.from_pretrained(comun.MODELO_CLASIFICACION)
    ds = {s: DatasetResenas(tokenizer, d["text"], d["label"]) for s, d in particiones.items()}

    # Cuántas reseñas se cortan por pasar de MAX_LENGTH tokens
    truncadas = {}
    for s, d in particiones.items():
        largos = [len(x) for x in tokenizer(list(d["text"]), truncation=False)["input_ids"]]
        truncadas[s] = int(sum(n > comun.MAX_LENGTH for n in largos))
        particiones[s]["tokens"] = largos
    print(f"[Tarea B] Reseñas con más de {comun.MAX_LENGTH} tokens (se truncan): {truncadas}")

    # --- 1) Entrenar FT01 y FT02 con train; calificar en dev -----------------
    resultados = []
    for config in comun.EXPERIMENTOS_FT:
        print(f"\n[Tarea B] Entrenando {config['experiment_id']}: lr={config['learning_rate']}, "
              f"épocas={config['epochs']}, batch={config['batch_size']}")
        trainer, minutos, por_epoca = entrenar(config, tokenizer, ds["train"], ds["dev"])
        pred_dev = predecir(trainer, ds["dev"])
        m_dev = calcular_metricas(particiones["dev"]["label"], pred_dev)
        print(f"  dev macro-F1 = {m_dev['macro_f1']:.4f} | accuracy = {m_dev['accuracy']:.4f} | "
              f"{minutos:.1f} min")
        resultados.append({"config": config, "trainer": trainer, "minutos": minutos,
                           "por_epoca": por_epoca, "dev": m_dev, "pred_dev": pred_dev})

    # --- 2) Selección por macro-F1 en dev (empate -> la primera) -------------
    elegido = resultados[0]
    for r in resultados[1:]:
        if round(r["dev"]["macro_f1"], 6) > round(elegido["dev"]["macro_f1"], 6):
            elegido = r
    eid = elegido["config"]["experiment_id"]
    print(f"\n[Tarea B] Configuración elegida por macro-F1 en dev: {eid}")

    filas_exp, filas_detalle = [], []
    for r in resultados:
        c = r["config"]
        filas_exp.append({"experiment_id": c["experiment_id"], "checkpoint": comun.MODELO_CLASIFICACION,
                          "max_length": comun.MAX_LENGTH, "learning_rate": c["learning_rate"],
                          "epochs": c["epochs"], "batch_size": c["batch_size"], "seed": comun.SEMILLA,
                          "dev_macro_f1": round(r["dev"]["macro_f1"], 4),
                          "selected": "yes" if r is elegido else "no"})
        filas_detalle.append({"experiment_id": c["experiment_id"],
                              "dev_accuracy": round(r["dev"]["accuracy"], 4),
                              "dev_macro_precision": round(r["dev"]["macro_precision"], 4),
                              "dev_macro_recall": round(r["dev"]["macro_recall"], 4),
                              "dev_macro_f1": round(r["dev"]["macro_f1"], 4),
                              "dev_f1_negative": round(r["dev"]["f1_negative"], 4),
                              "dev_f1_positive": round(r["dev"]["f1_positive"], 4),
                              "dev_confusion_matrix": json.dumps(r["dev"]["confusion_matrix"]),
                              "dev_macro_f1_por_epoca": json.dumps(r["por_epoca"]),
                              "minutos_entrenamiento": round(r["minutos"], 2),
                              "weight_decay": 0.01, "warmup": "10 % de los pasos",
                              "optimizador": "AdamW (por defecto de Trainer)"})
    comun.guardar_tsv(pd.DataFrame(filas_exp), "fine_tuning_experiments.tsv")
    comun.guardar_tsv(pd.DataFrame(filas_detalle), "fine_tuning_detalle.tsv")

    # --- 3) Test UNA sola vez con el modelo elegido --------------------------
    pred_test = predecir(elegido["trainer"], ds["test"])
    m_test = calcular_metricas(particiones["test"]["label"], pred_test)
    print(f"[Tarea B] TEST ({eid}): macro-F1 = {m_test['macro_f1']:.4f} | accuracy = {m_test['accuracy']:.4f}")

    nombre_ft = f"DistilBERT fine-tuned ({eid})"
    filas_met = []
    for r in resultados:
        filas_met.append({"experiment_id": r["config"]["experiment_id"], "model": "DistilBERT fine-tuned",
                          "split": "dev", **{k: round(r["dev"][k], 4) for k in
                                             ("accuracy", "macro_precision", "macro_recall", "macro_f1",
                                              "f1_negative", "f1_positive")},
                          "confusion_matrix": json.dumps(r["dev"]["confusion_matrix"])})
    filas_met.append({"experiment_id": eid, "model": "DistilBERT fine-tuned", "split": "test",
                      **{k: round(m_test[k], 4) for k in ("accuracy", "macro_precision", "macro_recall",
                                                          "macro_f1", "f1_negative", "f1_positive")},
                      "confusion_matrix": json.dumps(m_test["confusion_matrix"])})
    comun.guardar_tsv(pd.DataFrame(filas_met), "classification_metrics.tsv")

    test = particiones["test"]
    predicciones = pd.DataFrame({"document_id": test["document_id"], "gold_label": test["label"],
                                 "predicted_label": pred_test, "split": "test",
                                 "model": "DistilBERT fine-tuned", "experiment_id": eid})
    comun.guardar_tsv(predicciones, "classification_predictions.tsv")

    reporte = classification_report(test["label"], pred_test, labels=comun.ETIQUETAS, digits=4,
                                    zero_division=0)
    (comun.RESULTADOS / "classification_report_test.txt").write_text(
        f"TEST | {nombre_ft} | checkpoint {comun.MODELO_CLASIFICACION}\n\n{reporte}\n"
        f"Matriz de confusión (filas = real, columnas = predicho; orden {comun.ETIQUETAS}):\n"
        f"{m_test['confusion_matrix']}\n", encoding="utf-8")

    # --- 4) Comparación con la Etapa 2 (mismas 90 reseñas de test) -----------
    cfg2, dev2, test2, preds2, nombre2 = leer_etapa2()
    comparacion = pd.DataFrame([
        fila_comparacion(nombre2, "dev", dev2),
        fila_comparacion(nombre_ft, "dev", elegido["dev"]),
        fila_comparacion(nombre2, "test", test2),
        fila_comparacion(nombre_ft, "test", m_test),
    ])
    diferencias = {"model": "diferencia en test (Etapa III - Etapa II), puntos porcentuales", "split": "test"}
    for c in ("accuracy", "macro_precision", "macro_recall", "macro_f1", "f1_negative", "f1_positive"):
        diferencias[c] = round((m_test[c] - float(test2[c])) * 100, 2)
    comparacion = pd.concat([comparacion, pd.DataFrame([diferencias])], ignore_index=True)
    comun.guardar_tsv(comparacion, "comparacion_etapa2_vs_etapa3.tsv")
    print(comparacion.drop(columns=["confusion_matrix"]).to_string(index=False))

    # Documento por documento: dónde mejora, dónde empeora y errores compartidos
    union = test.merge(preds2.rename(columns={"predicted_label": "pred_etapa2"}), on="document_id")
    union["pred_etapa3"] = union["document_id"].map(dict(zip(test["document_id"], pred_test)))
    if len(union) != len(test):
        raise ValueError("Las reseñas de test de la Etapa 2 y la Etapa 3 no coinciden.")
    union["acierta_etapa2"] = union["pred_etapa2"] == union["label"]
    union["acierta_etapa3"] = union["pred_etapa3"] == union["label"]
    union["caso"] = np.select(
        [union["acierta_etapa3"] & ~union["acierta_etapa2"], ~union["acierta_etapa3"] & union["acierta_etapa2"],
         ~union["acierta_etapa3"] & ~union["acierta_etapa2"]],
        ["Etapa III corrige el error", "Etapa III introduce un error", "ambas fallan"], "ambas aciertan")
    union["palabras"] = union["text"].str.split().str.len()
    union["truncada"] = union["tokens"] > comun.MAX_LENGTH
    columnas = ["document_id", "label", "pred_etapa2", "pred_etapa3", "caso", "palabras", "tokens",
                "truncada", "item_name", "text"]
    union = union.rename(columns={"label": "gold_label"})
    columnas[1] = "gold_label"
    comun.guardar_tsv(union[union["caso"] != "ambas aciertan"][columnas].sort_values("caso"),
                      "casos_clasificacion_vs_etapa2.tsv")
    comun.guardar_tsv(union[~union["acierta_etapa3"]][columnas], "errores_test_finetuning.tsv")
    conteo = union["caso"].value_counts().to_dict()
    print("[Tarea B] Comparación por documento en test:", conteo)

    # Errores en dev del modelo elegido (por si hacen falta más ejemplos)
    dev = particiones["dev"].assign(pred_etapa3=elegido["pred_dev"])
    dev = dev[dev["pred_etapa3"] != dev["label"]]
    comun.guardar_tsv(dev[["document_id", "label", "pred_etapa3", "tokens", "item_name", "text"]]
                      .rename(columns={"label": "gold_label"}), "errores_dev_finetuning.tsv")

    # --- 5) Guardar el modelo elegido y figuras -------------------------------
    if comun.CARPETA_MODELO_FINAL.exists():
        shutil.rmtree(comun.CARPETA_MODELO_FINAL)
    elegido["trainer"].save_model(str(comun.CARPETA_MODELO_FINAL))
    tokenizer.save_pretrained(str(comun.CARPETA_MODELO_FINAL))
    (comun.CARPETA_MODELO_FINAL / "info_etapa3.json").write_text(json.dumps({
        "experiment_id": eid, "checkpoint_base": comun.MODELO_CLASIFICACION,
        "max_length": comun.MAX_LENGTH, "etiquetas": comun.ETIQUETAS, "semilla": comun.SEMILLA,
        "entrenado_con": "train (420 reseñas)", **elegido["config"]}, indent=2), encoding="utf-8")
    print(f"  modelo guardado en: {comun.CARPETA_MODELO_FINAL.relative_to(comun.CARPETA)}")

    graficas.matriz_confusion(m_test["confusion_matrix"], comun.ETIQUETAS,
                              f"Etapa III ({eid}) · test", comun.FIGURAS / "B_matriz_test_etapa3.png")
    graficas.matriz_confusion(json.loads(test2["confusion_matrix"]), comun.ETIQUETAS,
                              f"Etapa II ({cfg2['experiment_id']}) · test",
                              comun.FIGURAS / "B_matriz_test_etapa2.png")
    nombres = ["accuracy", "macro_precision", "macro_recall", "macro_f1", "f1_negative"]
    graficas.barras_agrupadas(["accuracy", "macro-P", "macro-R", "macro-F1", "F1 negative"],
                              [float(test2[c]) for c in nombres], [m_test[c] for c in nombres],
                              f"Etapa II: {cfg2['config']['modelo']} ({cfg2['experiment_id']})",
                              f"Etapa III: DistilBERT ({eid})",
                              "Clasificación en test (mismas 90 reseñas)",
                              comun.FIGURAS / "B_test_etapa2_vs_etapa3.png")

    resumen = {"checkpoint": comun.MODELO_CLASIFICACION, "max_length": comun.MAX_LENGTH,
               "elegido": eid, "truncadas_por_split": truncadas,
               "dev": {r["config"]["experiment_id"]: round(r["dev"]["macro_f1"], 4) for r in resultados},
               "test": {k: (round(v, 4) if isinstance(v, float) else v) for k, v in m_test.items()},
               "casos_vs_etapa2": conteo,
               "minutos": {r["config"]["experiment_id"]: round(r["minutos"], 2) for r in resultados}}
    (comun.RESULTADOS / "resumen_tarea_b.json").write_text(
        json.dumps(resumen, indent=2, ensure_ascii=False, default=float), encoding="utf-8")
    print("\n[Tarea B] Lista. Resultados en resultados/.")


if __name__ == "__main__":
    main()
