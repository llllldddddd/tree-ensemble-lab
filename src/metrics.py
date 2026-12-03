"""Меры неопределённости узла дерева и информационный выигрыш."""
import numpy as np


def gini(y_part):
    """Критерий Джини: 1 - сумма p_k^2."""
    p = np.bincount(y_part, minlength=2) / len(y_part)
    return 1 - np.sum(p ** 2)


def entropy(y_part):
    """Энтропия Шеннона в битах: -сумма p_k * log2(p_k)."""
    p = np.bincount(y_part, minlength=2) / len(y_part)
    p = p[p > 0]                                         # 0 · log 0 считаем равным 0
    return -np.sum(p * np.log2(p))


def information_gain(y_part, mask, impurity):
    """Уменьшение неопределённости после разбиения выборки маской mask (True — левая ветка)."""
    n, n_l = len(y_part), mask.sum()
    return impurity(y_part) - n_l / n * impurity(y_part[mask]) - (n - n_l) / n * impurity(y_part[~mask])
