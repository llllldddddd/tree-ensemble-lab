"""Общие функции: загрузка данных, разбиение, оценка моделей, сохранение рисунков."""
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score, roc_auc_score
from sklearn.model_selection import train_test_split

ROOT = Path(__file__).resolve().parents[1]
DATA_PATH = ROOT / "data" / "spambase.csv"
FIG_DIR = ROOT / "figures"
RESULTS_DIR = ROOT / "results"

SEED = 42                               # random_state по заданию
TARGET = "is_spam"
CLASS_NAMES = ["Не спам", "Спам"]       # 0 — обычное письмо, 1 — спам


def load_data(path=DATA_PATH, drop_duplicates=True):
    """Читает CSV; по умолчанию удаляет полные дубликаты строк (иначе копии попадут и в train, и в test)."""
    df = pd.read_csv(path)
    if drop_duplicates:
        df = df.drop_duplicates().reset_index(drop=True)
    return df


def split_data(df, test_size=0.2, val_size=0.25, seed=SEED):
    """train/test (стратифицированно), затем train делится на train_sub и validation для подбора параметров."""
    X = df.drop(columns=TARGET)
    y = df[TARGET]
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, stratify=y, random_state=seed)
    X_tr, X_val, y_tr, y_val = train_test_split(
        X_train, y_train, test_size=val_size, stratify=y_train, random_state=seed)
    return X_train, X_test, y_train, y_test, X_tr, X_val, y_tr, y_val


def evaluate(model, X_part, y_part):
    """Метрики качества на выборке: accuracy, precision, recall, F1, ROC-AUC, G-mean."""
    y_pred = model.predict(X_part)
    proba = model.predict_proba(X_part)[:, 1]            # вероятность класса «спам»
    rec_pos = recall_score(y_part, y_pred, pos_label=1)  # recall для спама (меньшинство)
    rec_neg = recall_score(y_part, y_pred, pos_label=0)  # recall для обычных писем (большинство)
    return {
        "Accuracy": accuracy_score(y_part, y_pred),
        "Precision": precision_score(y_part, y_pred),
        "Recall": rec_pos,
        "F1": f1_score(y_part, y_pred),
        "ROC-AUC": roc_auc_score(y_part, proba),
        "G-mean": np.sqrt(rec_pos * rec_neg),
    }


def save_and_show(name):
    """Сохраняет текущий рисунок в figures/ и показывает его."""
    FIG_DIR.mkdir(exist_ok=True)
    plt.savefig(FIG_DIR / f"{name}.png", dpi=150, bbox_inches="tight")
    plt.show()
    plt.close("all")
