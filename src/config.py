"""
config.py
---------
Parametros centrais do projeto (caminhos, colunas e premissas de negocio).
Tudo que pode mudar fica aqui, para nao espalhar "numeros magicos" pelo codigo.
"""

from pathlib import Path

# ---------------------------------------------------------------------------
# Caminhos
# ---------------------------------------------------------------------------
# Este arquivo mora em src/, entao a raiz do projeto e uma pasta acima.
PASTA_RAIZ = Path(__file__).resolve().parent.parent
ARQUIVO_DADOS = PASTA_RAIZ / "data" / "raw" / "ecommerce_churn.csv"
PASTA_MODELOS = PASTA_RAIZ / "models"
ARQUIVO_MODELO = PASTA_MODELOS / "modelo_churn.joblib"
PASTA_FIGURAS = PASTA_RAIZ / "reports" / "figures"

# Link original da base (fornecido no enunciado)
URL_DADOS = "https://drive.google.com/file/d/1Gcdv7zg4BDquToRBdRwIDksHicJPO0dd/view?usp=sharing"

# ---------------------------------------------------------------------------
# Colunas
# ---------------------------------------------------------------------------
ALVO = "Churn"
COLUNA_ID = "CustomerID"  # chave tecnica: nao entra no modelo

COLUNAS_CATEGORICAS = [
    "PreferredLoginDevice",
    "PreferredPaymentMode",
    "Gender",
    "PreferedOrderCat",
    "MaritalStatus",
]

COLUNAS_NUMERICAS_ORIGINAIS = [
    "Tenure",
    "CityTier",
    "WarehouseToHome",
    "HourSpendOnApp",
    "NumberOfDeviceRegistered",
    "SatisfactionScore",
    "NumberOfAddress",
    "Complain",
    "OrderAmountHikeFromlastYear",
    "CouponUsed",
    "OrderCount",
    "DaySinceLastOrder",
    "CashbackAmount",
]

# Nova feature criada em src/features.py
NOVA_FEATURE = "cashback_por_pedido"
COLUNAS_NUMERICAS_FINAIS = COLUNAS_NUMERICAS_ORIGINAIS + [NOVA_FEATURE]

# Colunas que o modelo recebe na entrada (= o contrato da API)
COLUNAS_ENTRADA = COLUNAS_NUMERICAS_ORIGINAIS + COLUNAS_CATEGORICAS

# ---------------------------------------------------------------------------
# Regras de limpeza (decididas na EDA)
# ---------------------------------------------------------------------------
# WarehouseToHome: 99,9% dos valores ficam entre 5 e 36 km. Os valores 126 e 127
# sao isolados e parecem erro de digitacao (26/27 com um "1" a mais).
LIMITE_WAREHOUSE_TO_HOME = 100

# ---------------------------------------------------------------------------
# Modelagem
# ---------------------------------------------------------------------------
SEMENTE = 42
TAMANHO_TESTE = 0.20

# ---------------------------------------------------------------------------
# Premissas financeiras (Fase 6) - valores por cliente
# ---------------------------------------------------------------------------
# Falso Positivo: o cliente NAO ia sair, mas recebeu um cupom de retencao.
#   Custo = valor do cupom concedido sem necessidade.
CUSTO_FALSO_POSITIVO = 50.0

# Falso Negativo: o cliente ia sair e o modelo NAO avisou -> cliente perdido.
#   Custo = margem que o cliente geraria nos proximos 12 meses
#   + custo de adquirir um cliente novo para repor (CAC).
CUSTO_FALSO_NEGATIVO = 500.0
