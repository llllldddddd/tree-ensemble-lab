"""Юнит-тесты общих функций (работают без скачивания данных — на синтетической выборке)."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.common import TARGET, evaluate, split_data
from src.metrics import entropy, gini, information_gain
from src.models import make_tree


@pytest.fixture
def toy_df():
    rng = np.random.default_rng(0)
    X = rng.random((500, 4))
    y = (X[:, 0] + 0.1 * rng.random(500) > 0.6).astype(int)    # 1 зависит от первого признака
    df = pd.DataFrame(X, columns=[f"f{i}" for i in range(4)])
    df[TARGET] = y
    return df


def test_split_sizes_and_stratify(toy_df):
    X_train, X_test, y_train, y_test, X_tr, X_val, y_tr, y_val = split_data(toy_df)
    assert len(X_train) + len(X_test) == len(toy_df)
    assert len(X_test) == pytest.approx(0.2 * len(toy_df), abs=1)
    assert len(X_tr) + len(X_val) == len(X_train)
    assert y_test.mean() == pytest.approx(toy_df[TARGET].mean(), abs=0.02)   # доли классов сохранены


def test_gini_and_entropy_known_values():
    assert gini(np.array([0, 0, 1, 1])) == pytest.approx(0.5)
    assert entropy(np.array([0, 0, 1, 1])) == pytest.approx(1.0)
    assert gini(np.array([1, 1, 1])) == pytest.approx(0.0)                   # чистый узел
    assert entropy(np.array([1, 1, 1])) == pytest.approx(0.0)


def test_information_gain_perfect_split():
    y = np.array([0, 0, 0, 1, 1, 1])
    mask = y == 0                                                             # идеальное разбиение
    assert information_gain(y, mask, entropy) == pytest.approx(1.0)
    assert information_gain(y, mask, gini) == pytest.approx(0.5)


def test_evaluate_returns_metrics_in_range(toy_df):
    X_train, X_test, y_train, y_test, *_ = split_data(toy_df)
    model = make_tree(max_depth=3).fit(X_train, y_train)
    m = evaluate(model, X_test, y_test)
    assert set(m) == {"Accuracy", "Precision", "Recall", "F1", "ROC-AUC", "G-mean"}
    assert all(0 <= v <= 1 for v in m.values())
    assert m["Accuracy"] > 0.8                                                # простая зависимость находится
