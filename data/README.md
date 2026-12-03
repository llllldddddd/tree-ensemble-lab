# Данные

Набор данных **Spambase** (UCI Machine Learning Repository, id 94):
https://archive.ics.uci.edu/dataset/94/spambase

- 4601 письмо, 57 числовых признаков, целевая переменная `is_spam` (1 — спам, 0 — обычное письмо);
- лицензия CC BY 4.0;
- сами данные в репозиторий не выкладываются.

Скачать и сохранить в `data/spambase.csv` (из корня репозитория):

```bash
python src/download_data.py --variant V8
```
