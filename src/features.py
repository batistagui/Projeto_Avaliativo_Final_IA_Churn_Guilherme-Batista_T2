"""
features.py
-----------
Regras de transformacao que precisam ser IDENTICAS no treino e na API.

As duas funcoes abaixo entram como etapas (FunctionTransformer) dentro do
pipeline salvo em models/modelo_churn.joblib. Assim, quando a API chama
pipeline.predict_proba(), elas rodam exatamente do mesmo jeito que rodaram
no treino - sem codigo duplicado e sem risco de divergencia.

As duas sao transformacoes "linha a linha" (nao aprendem nada com os dados),
portanto nao geram Data Leakage.
"""

import numpy as np
import pandas as pd

# ---------------------------------------------------------------------------
# 1) Padronizacao de categorias
# ---------------------------------------------------------------------------
# Na EDA encontramos a mesma categoria escrita de formas diferentes.
# Sem padronizar, o OneHotEncoder criaria colunas separadas para "CC" e
# "Credit Card", dividindo a informacao em duas.
MAPA_CATEGORIAS = {
    "PreferredLoginDevice": {"Phone": "Mobile Phone"},
    "PreferredPaymentMode": {"CC": "Credit Card", "COD": "Cash on Delivery"},
    "PreferedOrderCat": {"Mobile": "Mobile Phone"},
}


def padronizar_categorias(df: pd.DataFrame) -> pd.DataFrame:
    """Unifica rotulos sinonimos nas colunas categoricas."""
    df = df.copy()
    for coluna, mapa in MAPA_CATEGORIAS.items():
        if coluna in df.columns:
            df[coluna] = df[coluna].replace(mapa)
    return df


# ---------------------------------------------------------------------------
# 2) Feature Engineering: cashback_por_pedido
# ---------------------------------------------------------------------------
def calcular_cashback_por_pedido(cashback, pedidos):
    """
    cashback_por_pedido = CashbackAmount / OrderCount

    Protecao contra divisao por zero: quando OrderCount for 0 (ou negativo,
    o que seria erro de cadastro), usamos 1 no denominador - ou seja,
    o cashback inteiro e atribuido a um unico pedido.
    """
    cashback = np.asarray(cashback, dtype=float)
    pedidos = np.asarray(pedidos, dtype=float)
    denominador = np.where(pedidos > 0, pedidos, 1.0)
    return cashback / denominador


def adicionar_cashback_por_pedido(df: pd.DataFrame) -> pd.DataFrame:
    """
    Recebe um DataFrame (ja com os nulos imputados pelo pipeline) e devolve
    uma copia com a nova coluna 'cashback_por_pedido'.

    No pipeline esta etapa roda DEPOIS do SimpleImputer, entao OrderCount
    ja chega sem nulos (preenchido com a mediana aprendida no treino).
    """
    df = df.copy()
    df["cashback_por_pedido"] = calcular_cashback_por_pedido(
        df["CashbackAmount"], df["OrderCount"]
    )
    return df
