"""
pipeline.py
-----------
Monta o pipeline completo (pre-processamento + modelo) de forma reprodutivel.

Por que um pipeline unico?
  - Toda etapa que APRENDE algo com os dados (mediana do imputer, limites do
    IQR, media/desvio do StandardScaler, categorias do OneHotEncoder, SMOTE)
    so e ajustada (fit) quando chamamos pipeline.fit(X_train, y_train).
    O conjunto de teste nunca participa desse aprendizado -> zero Data Leakage.
  - O mesmo objeto e salvo com joblib e carregado pela API, garantindo que a
    producao receba exatamente o mesmo tratamento do treino.

Ordem das etapas:
  1. padronizar   -> unifica rotulos sinonimos (src/features.py)
  2. imputacao    -> mediana (numericas) / moda (categoricas)
  3. feature_eng  -> cria cashback_por_pedido (src/features.py)
  4. clip_iqr     -> (opcional) limita outliers pelos limites IQR do treino
  5. encoding     -> OneHotEncoder + StandardScaler (opcional)
  6. smote        -> (opcional) reamostragem, roda SO no fit (treino)
  7. modelo
"""

import numpy as np
import pandas as pd
from imblearn.over_sampling import SMOTE
from imblearn.pipeline import Pipeline
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler

from src import config
from src.features import adicionar_cashback_por_pedido, padronizar_categorias


class ClipadorIQR(BaseEstimator, TransformerMixin):
    """
    Limita (clipping) valores extremos usando a regra interquartil:
        limite_inferior = Q1 - fator * IQR
        limite_superior = Q3 + fator * IQR

    Os limites sao aprendidos APENAS no fit (dados de treino) e reaplicados
    no teste e na API. Util para modelos baseados em distancia (KNN), que
    sao sensiveis a escala e a outliers.
    """

    def __init__(self, colunas=None, fator=1.5):
        self.colunas = colunas
        self.fator = fator

    def fit(self, X, y=None):
        colunas = self.colunas or list(X.select_dtypes("number").columns)
        q1 = X[colunas].quantile(0.25)
        q3 = X[colunas].quantile(0.75)
        iqr = q3 - q1
        self.limite_inferior_ = q1 - self.fator * iqr
        self.limite_superior_ = q3 + self.fator * iqr
        self.colunas_ = colunas
        return self

    def transform(self, X):
        X = X.copy()
        X[self.colunas_] = X[self.colunas_].clip(
            lower=self.limite_inferior_, upper=self.limite_superior_, axis=1
        )
        return X


def _etapa_imputacao():
    imputador = ColumnTransformer(
        transformers=[
            ("num", SimpleImputer(strategy="median"), config.COLUNAS_NUMERICAS_ORIGINAIS),
            ("cat", SimpleImputer(strategy="most_frequent"), config.COLUNAS_CATEGORICAS),
        ],
        verbose_feature_names_out=False,
    )
    # devolve DataFrame (com nomes de coluna) para as etapas seguintes
    return imputador.set_output(transform="pandas")


def _etapa_encoding(escalonar: bool):
    numerico = StandardScaler() if escalonar else "passthrough"
    return ColumnTransformer(
        transformers=[
            ("num", numerico, config.COLUNAS_NUMERICAS_FINAIS),
            (
                "cat",
                OneHotEncoder(handle_unknown="ignore", sparse_output=False),
                config.COLUNAS_CATEGORICAS,
            ),
        ],
        verbose_feature_names_out=False,
    )


def montar_pipeline(modelo, escalonar=False, clip_outliers=False, usar_smote=False):
    """
    Cria o pipeline completo.

    Parametros
    ----------
    modelo        : estimador do scikit-learn (ex.: KNeighborsClassifier()).
    escalonar     : aplica StandardScaler nas numericas (necessario p/ KNN).
    clip_outliers : aplica ClipadorIQR (recomendado p/ KNN).
    usar_smote    : aplica SMOTE no treino (p/ modelos sem class_weight).
    """
    etapas = [
        ("padronizar", FunctionTransformer(padronizar_categorias)),
        ("imputacao", _etapa_imputacao()),
        ("feature_eng", FunctionTransformer(adicionar_cashback_por_pedido)),
    ]
    if clip_outliers:
        etapas.append(("clip_iqr", ClipadorIQR(colunas=config.COLUNAS_NUMERICAS_FINAIS)))
    etapas.append(("encoding", _etapa_encoding(escalonar)))
    if usar_smote:
        etapas.append(("smote", SMOTE(random_state=config.SEMENTE)))
    etapas.append(("modelo", modelo))
    return Pipeline(etapas)


def nomes_features_finais(pipeline) -> list:
    """Nomes das colunas que chegam no modelo (apos o OneHotEncoder)."""
    return list(pipeline.named_steps["encoding"].get_feature_names_out())
