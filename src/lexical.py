"""Лексический поиск для гибрида: BM25 / TF-IDF, обученный на текстах каталога (описания, сюжеты, отзывы).

Раньше лексическая часть брала символьный TF-IDF из модели тональности — его словарь и IDF посчитаны
по русским отзывам, поэтому казахские слова в нём представлены плохо. Здесь словарь строится по самому каталогу.

Нормализация: нижний регистр, ё→е, латинская i → казахская і внутри кириллических слов, Unicode NFC.
При translit=True казахские буквы дополнительно сводятся к русским (қ→к, ұ→у …) и в документах, и в запросе —
тогда «унады» и «ұнады» совпадают.
"""
import re
import unicodedata

import joblib
import numpy as np
import scipy.sparse as sparse
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer

KK_TO_RU = str.maketrans("әғқңөұүһі", "агкноуухи")
LATIN_I = re.compile(r"(?<=[а-яәғқңөұүһі])i|i(?=[а-яәғқңөұүһі])")


def normalize(text: str, translit: bool = False) -> str:
    t = unicodedata.normalize("NFC", str(text)).lower().replace("ё", "е")
    t = LATIN_I.sub("і", t)
    if translit:
        t = t.translate(KK_TO_RU)
    return re.sub(r"\s+", " ", t).strip()


class Lexical:
    """kind: 'bm25' (по умолчанию) или 'tfidf'; analyzer: 'char_wb' или 'word'."""

    def __init__(self, kind="bm25", analyzer="char_wb", ngram=(3, 5), k1=1.2, b=0.75, translit=True,
                 min_df=2):
        self.kind, self.analyzer, self.ngram, self.k1, self.b = kind, analyzer, ngram, k1, b
        self.translit, self.min_df = translit, min_df

    def _prep(self, texts):
        return [normalize(t, self.translit) for t in texts]

    def fit_transform(self, texts) -> sparse.csr_matrix:
        """Обучает словарь на документах и возвращает матрицу документов (строки нормированы под скалярное произведение)."""
        docs = self._prep(texts)
        if self.kind == "tfidf":
            self.vec = TfidfVectorizer(analyzer=self.analyzer, ngram_range=self.ngram, min_df=self.min_df,
                                       sublinear_tf=True, dtype=np.float32)
            return self.vec.fit_transform(docs).tocsr()
        self.vec = CountVectorizer(analyzer=self.analyzer, ngram_range=self.ngram, min_df=self.min_df,
                                   dtype=np.float32)
        tf = self.vec.fit_transform(docs).tocsr().astype(np.float32)
        n = tf.shape[0]
        df = np.bincount(tf.indices, minlength=tf.shape[1])
        self.idf = np.log(1 + (n - df + 0.5) / (df + 0.5)).astype(np.float32)
        dl = np.asarray(tf.sum(1)).ravel()
        norm = self.k1 * (1 - self.b + self.b * dl / dl.mean())
        rows = np.repeat(np.arange(n), np.diff(tf.indptr))
        tf.data = tf.data * (self.k1 + 1) / (tf.data + norm[rows]) * self.idf[tf.indices]
        return tf

    def __call__(self, queries) -> sparse.csr_matrix:
        """Векторы запросов: скалярное произведение с матрицей документов = оценка BM25 (или косинус TF-IDF)."""
        q = self.vec.transform(self._prep(queries)).tocsr().astype(np.float32)
        if self.kind == "bm25":
            q.data[:] = 1.0  # каждый термин запроса считаем один раз
        return q

    def save(self, path):
        joblib.dump(self, path)

    @staticmethod
    def load(path) -> "Lexical":
        return joblib.load(path)
