"""Скачивает набор данных Spambase с UCI и сохраняет его в data/spambase.csv.

Запуск из корня репозитория:
    python src/download_data.py --variant V8
"""
import argparse
import io
import re
import urllib.request
import zipfile
from pathlib import Path

import pandas as pd

DATASETS = {
    # вариант: (адрес архива на UCI, имя файла с данными, имя файла с описанием столбцов)
    "V8": ("https://archive.ics.uci.edu/static/public/94/spambase.zip", "spambase.data", "spambase.names"),
}
DATA_DIR = Path(__file__).resolve().parents[1] / "data"


def column_names(names_text):
    """Имена 57 признаков берём из spambase.names, последний столбец — целевая переменная."""
    names = [line.split(":")[0].strip() for line in names_text.splitlines()
             if re.match(r"^(word|char|capital)_", line)]
    return names + ["is_spam"]


def main():
    parser = argparse.ArgumentParser(description="Загрузка набора данных по варианту")
    parser.add_argument("--variant", default="V8", choices=DATASETS.keys())
    args = parser.parse_args()

    url, data_file, names_file = DATASETS[args.variant]
    print("Скачиваю", url)
    with urllib.request.urlopen(url) as resp:
        archive = zipfile.ZipFile(io.BytesIO(resp.read()))

    names = column_names(archive.read(names_file).decode("utf-8"))
    df = pd.read_csv(archive.open(data_file), header=None, names=names)

    DATA_DIR.mkdir(exist_ok=True)
    out = DATA_DIR / "spambase.csv"
    df.to_csv(out, index=False)
    print(f"Сохранено: {out}  ({df.shape[0]} строк, {df.shape[1]} столбцов)")


if __name__ == "__main__":
    main()
