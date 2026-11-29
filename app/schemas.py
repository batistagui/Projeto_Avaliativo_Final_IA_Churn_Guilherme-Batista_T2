"""
schemas.py
----------
Contrato de entrada e saida da API (Pydantic).

- Campos numericos com limites (ge/le) -> o FastAPI devolve erro 422 se o
  valor for impossivel (ex.: idade de cadastro negativa, nota 7 de 1 a 5).
- Campos categoricos com Literal -> so aceita rotulos conhecidos. Os
  sinonimos que existem na base original (ex.: "CC") tambem sao aceitos,
  porque o pipeline os padroniza (src/features.py).
- Campos que tinham nulos na base sao Optional: se vierem vazios, o pipeline
  imputa a mediana aprendida no treino.
"""

from typing import Literal, Optional

from pydantic import BaseModel, ConfigDict, Field

EXEMPLO_ALTO_RISCO = {
    "Tenure": 0,
    "PreferredLoginDevice": "Mobile Phone",
    "CityTier": 3,
    "WarehouseToHome": 22,
    "PreferredPaymentMode": "Debit Card",
    "Gender": "Female",
    "HourSpendOnApp": 3,
    "NumberOfDeviceRegistered": 3,
    "PreferedOrderCat": "Fashion",
    "SatisfactionScore": 5,
    "MaritalStatus": "Single",
    "NumberOfAddress": 3,
    "Complain": 1,
    "OrderAmountHikeFromlastYear": 20,
    "CouponUsed": 0,
    "OrderCount": 1,
    "DaySinceLastOrder": 0,
    "CashbackAmount": 186,
}


class ClienteEntrada(BaseModel):
    """Dados de um cliente do e-commerce (mesmas colunas da base original, sem CustomerID)."""

    model_config = ConfigDict(json_schema_extra={"example": EXEMPLO_ALTO_RISCO})

    # --- numericas (Optional = podem vir nulas; o pipeline imputa a mediana) ---
    Tenure: Optional[float] = Field(None, ge=0, le=120, description="Meses de relacionamento com a loja")
    CityTier: int = Field(..., ge=1, le=3, description="Nivel da cidade (1, 2 ou 3)")
    WarehouseToHome: Optional[float] = Field(None, ge=0, le=100, description="Distancia do armazem ate a casa (km)")
    HourSpendOnApp: Optional[float] = Field(None, ge=0, le=24, description="Horas por dia no app")
    NumberOfDeviceRegistered: int = Field(..., ge=1, le=20, description="Dispositivos cadastrados")
    SatisfactionScore: int = Field(..., ge=1, le=5, description="Nota de satisfacao (1 a 5)")
    NumberOfAddress: int = Field(..., ge=1, le=50, description="Enderecos cadastrados")
    Complain: Literal[0, 1] = Field(..., description="Reclamou no ultimo mes? (1 = sim)")
    OrderAmountHikeFromlastYear: Optional[float] = Field(None, ge=0, le=100, description="Aumento % no valor dos pedidos vs ano anterior")
    CouponUsed: Optional[float] = Field(None, ge=0, le=100, description="Cupons usados no ultimo mes")
    OrderCount: Optional[float] = Field(None, ge=0, le=100, description="Pedidos no ultimo mes")
    DaySinceLastOrder: Optional[float] = Field(None, ge=0, le=365, description="Dias desde o ultimo pedido")
    CashbackAmount: float = Field(..., ge=0, le=10000, description="Cashback medio no ultimo mes")

    # --- categoricas ---
    PreferredLoginDevice: Literal["Mobile Phone", "Phone", "Computer"]
    PreferredPaymentMode: Literal[
        "Debit Card", "Credit Card", "CC", "E wallet", "UPI", "Cash on Delivery", "COD"
    ]
    Gender: Literal["Male", "Female"]
    PreferedOrderCat: Literal[
        "Laptop & Accessory", "Mobile Phone", "Mobile", "Fashion", "Grocery", "Others"
    ]
    MaritalStatus: Literal["Single", "Married", "Divorced"]


class PrevisaoSaida(BaseModel):
    """Resposta do POST /predict."""

    probabilidade_churn: float = Field(..., description="Probabilidade de churn (0 a 1)")
    churn_previsto: bool = Field(..., description="True se probabilidade >= threshold de producao")
    classificacao_risco: Literal["Baixo", "Medio", "Alto"]
    acao_recomendada: str
    threshold_utilizado: float


class StatusSaude(BaseModel):
    """Resposta do GET /health."""

    status: str
    modelo_carregado: bool
    modelo: Optional[str] = None
    threshold: Optional[float] = None
