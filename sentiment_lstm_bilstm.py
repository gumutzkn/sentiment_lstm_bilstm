# -*- coding: utf-8 -*-
"""
Sentiment Analysis (Turkish) with LSTM and BiLSTM
Dataset: "Duygu_analizi_2.xlsx" with columns: "Cümle", "Duygu"
Labels expected: Pozitif / Negatif / Nötr

Outputs:
- class distribution (console)
- training curves (PNG)
- confusion matrices (PNG)
- classification reports (console + txt)
- metrics summary (csv)

Run:
    python sentiment_lstm_bilstm.py

Notes:
- If TensorFlow is not installed, run: pip install tensorflow
- For reproducibility, this script sets random seeds.
"""
import os
import random
import numpy as np
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import classification_report, confusion_matrix, f1_score, accuracy_score

import matplotlib.pyplot as plt

# --- TensorFlow / Keras ---
import tensorflow as tf
from tensorflow.keras.preprocessing.text import Tokenizer
from tensorflow.keras.preprocessing.sequence import pad_sequences
from tensorflow.keras import layers, models, callbacks

SEED = 42
random.seed(SEED)
np.random.seed(SEED)
tf.random.set_seed(SEED)

DATA_PATH = "Duygu_analizi_2.xlsx"
TEXT_COL = "Cümle"
LABEL_COL = "Duygu"

# Hyperparams (tune with EDA)
VOCAB_SIZE = 20000
MAX_LEN = 50
EMBED_DIM = 200
BATCH_SIZE = 32
EPOCHS = 15

OUTDIR = "outputs"
os.makedirs(OUTDIR, exist_ok=True)

def plot_history(hist, title_prefix, outdir=OUTDIR):
    # loss
    plt.figure()
    plt.plot(hist.history.get("loss", []))
    plt.plot(hist.history.get("val_loss", []))
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.title(f"{title_prefix} - Loss")
    plt.legend(["train", "val"])
    plt.tight_layout()
    plt.savefig(os.path.join(outdir, f"{title_prefix}_loss.png"), dpi=200)
    plt.close()

    # accuracy (may be sparse_categorical_accuracy)
    acc_key = "accuracy" if "accuracy" in hist.history else "sparse_categorical_accuracy"
    val_acc_key = "val_accuracy" if "val_accuracy" in hist.history else "val_sparse_categorical_accuracy"
    if acc_key in hist.history and val_acc_key in hist.history:
        plt.figure()
        plt.plot(hist.history.get(acc_key, []))
        plt.plot(hist.history.get(val_acc_key, []))
        plt.xlabel("Epoch")
        plt.ylabel("Accuracy")
        plt.title(f"{title_prefix} - Accuracy")
        plt.legend(["train", "val"])
        plt.tight_layout()
        plt.savefig(os.path.join(outdir, f"{title_prefix}_acc.png"), dpi=200)
        plt.close()

def plot_confusion(cm, classes, title, outpath):
    plt.figure()
    plt.imshow(cm, interpolation="nearest")
    plt.title(title)
    plt.colorbar()
    tick_marks = np.arange(len(classes))
    plt.xticks(tick_marks, classes, rotation=45, ha="right")
    plt.yticks(tick_marks, classes)

    thresh = cm.max() / 2.0 if cm.max() > 0 else 0.5
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            plt.text(j, i, format(cm[i, j], "d"),
                     ha="center", va="center",
                     color="white" if cm[i, j] > thresh else "black")
    plt.ylabel("True label")
    plt.xlabel("Predicted label")
    plt.tight_layout()
    plt.savefig(outpath, dpi=200)
    plt.close()

def build_lstm_model(vocab_size, max_len, embed_dim, n_classes):
    inp = layers.Input(shape=(max_len,))
    x = layers.Embedding(vocab_size, embed_dim, input_length=max_len)(inp)
    x = layers.SpatialDropout1D(0.2)(x)
    x = layers.LSTM(128)(x)
    x = layers.Dropout(0.3)(x)
    x = layers.Dense(64, activation="relu")(x)
    out = layers.Dense(n_classes, activation="softmax")(x)
    model = models.Model(inp, out, name="LSTM")
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=1e-3),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"]
    )
    return model

def build_bilstm_model(vocab_size, max_len, embed_dim, n_classes):
    inp = layers.Input(shape=(max_len,))
    x = layers.Embedding(vocab_size, embed_dim, input_length=max_len)(inp)
    x = layers.SpatialDropout1D(0.2)(x)
    x = layers.Bidirectional(layers.LSTM(128))(x)
    x = layers.Dropout(0.3)(x)
    x = layers.Dense(64, activation="relu")(x)
    out = layers.Dense(n_classes, activation="softmax")(x)
    model = models.Model(inp, out, name="BiLSTM")
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=1e-3),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"]
    )
    return model

def main():
    if not os.path.exists(DATA_PATH):
        raise FileNotFoundError(f"Dataset not found: {DATA_PATH}. Put the Excel file next to this script.")

    df = pd.read_excel(DATA_PATH)
    if TEXT_COL not in df.columns or LABEL_COL not in df.columns:
        raise ValueError(f"Expected columns '{TEXT_COL}' and '{LABEL_COL}'. Found: {list(df.columns)}")

    # basic cleaning
    df = df[[TEXT_COL, LABEL_COL]].dropna()
    df[TEXT_COL] = df[TEXT_COL].astype(str).str.strip()
    df[LABEL_COL] = df[LABEL_COL].astype(str).str.strip()

    # distribution
    dist = df[LABEL_COL].value_counts().rename_axis("label").reset_index(name="count")
    dist["pct"] = (dist["count"] / len(df) * 100).round(2)
    print("\nClass distribution:")
    print(dist.to_string(index=False))

    # label encode
    le = LabelEncoder()
    y = le.fit_transform(df[LABEL_COL].values)
    classes = list(le.classes_)
    n_classes = len(classes)
    print("\nLabel mapping:", dict(zip(classes, range(n_classes))))

    # stratified splits: train/val/test = 70/15/15
    X_train, X_temp, y_train, y_temp = train_test_split(
        df[TEXT_COL].values, y, test_size=0.30, random_state=SEED, stratify=y
    )
    X_val, X_test, y_val, y_test = train_test_split(
        X_temp, y_temp, test_size=0.50, random_state=SEED, stratify=y_temp
    )

    # tokenize on train only
    tok = Tokenizer(num_words=VOCAB_SIZE, oov_token="<OOV>")
    tok.fit_on_texts(X_train)

    def encode(texts):
        seq = tok.texts_to_sequences(texts)
        return pad_sequences(seq, maxlen=MAX_LEN, padding="post", truncating="post")

    Xtr = encode(X_train)
    Xva = encode(X_val)
    Xte = encode(X_test)

    cbs = [
        callbacks.EarlyStopping(monitor="val_loss", patience=3, restore_best_weights=True),
        callbacks.ModelCheckpoint(os.path.join(OUTDIR, "best_{model}.keras"), monitor="val_loss",
                                 save_best_only=True, save_weights_only=False),
    ]

    results = []

    # --- LSTM ---
    print("\nTraining LSTM...")
    lstm = build_lstm_model(VOCAB_SIZE, MAX_LEN, EMBED_DIM, n_classes)
    hist = lstm.fit(
        Xtr, y_train,
        validation_data=(Xva, y_val),
        epochs=EPOCHS,
        batch_size=BATCH_SIZE,
        verbose=1,
        callbacks=[callbacks.EarlyStopping(monitor="val_loss", patience=3, restore_best_weights=True)]
    )
    plot_history(hist, "LSTM")
    y_pred = np.argmax(lstm.predict(Xte, verbose=0), axis=1)
    acc = accuracy_score(y_test, y_pred)
    mf1 = f1_score(y_test, y_pred, average="macro")
    print("\nLSTM Test Accuracy:", round(acc, 4))
    print("LSTM Test Macro-F1:", round(mf1, 4))
    rep = classification_report(y_test, y_pred, target_names=classes, digits=4)
    print("\nClassification report (LSTM):\n", rep)
    with open(os.path.join(OUTDIR, "classification_report_LSTM.txt"), "w", encoding="utf-8") as f:
        f.write(rep)

    cm = confusion_matrix(y_test, y_pred)
    plot_confusion(cm, classes, "Confusion Matrix - LSTM", os.path.join(OUTDIR, "cm_LSTM.png"))
    results.append({"model": "LSTM", "test_accuracy": acc, "test_macro_f1": mf1})

    # --- BiLSTM ---
    print("\nTraining BiLSTM...")
    bilstm = build_bilstm_model(VOCAB_SIZE, MAX_LEN, EMBED_DIM, n_classes)
    hist2 = bilstm.fit(
        Xtr, y_train,
        validation_data=(Xva, y_val),
        epochs=EPOCHS,
        batch_size=BATCH_SIZE,
        verbose=1,
        callbacks=[callbacks.EarlyStopping(monitor="val_loss", patience=3, restore_best_weights=True)]
    )
    plot_history(hist2, "BiLSTM")
    y_pred2 = np.argmax(bilstm.predict(Xte, verbose=0), axis=1)
    acc2 = accuracy_score(y_test, y_pred2)
    mf12 = f1_score(y_test, y_pred2, average="macro")
    print("\nBiLSTM Test Accuracy:", round(acc2, 4))
    print("BiLSTM Test Macro-F1:", round(mf12, 4))
    rep2 = classification_report(y_test, y_pred2, target_names=classes, digits=4)
    print("\nClassification report (BiLSTM):\n", rep2)
    with open(os.path.join(OUTDIR, "classification_report_BiLSTM.txt"), "w", encoding="utf-8") as f:
        f.write(rep2)

    cm2 = confusion_matrix(y_test, y_pred2)
    plot_confusion(cm2, classes, "Confusion Matrix - BiLSTM", os.path.join(OUTDIR, "cm_BiLSTM.png"))
    results.append({"model": "BiLSTM", "test_accuracy": acc2, "test_macro_f1": mf12})

    # save summary
    res_df = pd.DataFrame(results)
    res_df.to_csv(os.path.join(OUTDIR, "metrics_summary.csv"), index=False, encoding="utf-8")
    print("\nSaved outputs to:", os.path.abspath(OUTDIR))
    print(res_df)

if __name__ == "__main__":
    main()
