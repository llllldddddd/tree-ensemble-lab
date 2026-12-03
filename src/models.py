"""Модели проекта: дерево, логистическая регрессия, Random Forest, Gradient Boosting, Voting.

Параметры RF и GB выбраны по validation-выборке в notebooks/03_ensembles_comparison.ipynb.
"""
import numpy as np
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier, VotingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, StandardScaler
from sklearn.tree import DecisionTreeClassifier

from src.common import SEED


def make_tree(**params):
    return DecisionTreeClassifier(random_state=SEED, **params)


def make_logreg():
    """Логистическая регрессия с предобработкой внутри Pipeline."""
    return Pipeline(steps=[
        ("log", FunctionTransformer(np.log1p)),          # log(1 + x): сжимаем длинные хвосты
        ("scaler", StandardScaler()),                    # среднее 0, СКО 1 (считается только на train)
        ("clf", LogisticRegression(max_iter=2000, random_state=SEED)),
    ])


def make_rf(n_estimators=300, max_features="log2"):
    return RandomForestClassifier(n_estimators=n_estimators, max_features=max_features, oob_score=True,
                                  n_jobs=-1, random_state=SEED)


def make_gb(n_estimators=440, learning_rate=0.1, max_depth=3):
    return GradientBoostingClassifier(n_estimators=n_estimators, learning_rate=learning_rate,
                                      max_depth=max_depth, random_state=SEED)


def make_voting(rf_params=None, gb_params=None):
    """Мягкое голосование трёх разных моделей: бэггинг, бустинг и линейная модель."""
    return VotingClassifier(
        estimators=[("rf", make_rf(**(rf_params or {}))),
                    ("gb", make_gb(**(gb_params or {}))),
                    ("lr", make_logreg())],
        voting="soft", n_jobs=-1)
