"""
main.py
-------
API REST de previsao de churn (FastAPI).

Como rodar (na raiz do projeto):
    uvicorn app.main:app --reload
Documentacao interativa (Swagger UI):
    http://127.0.0.1:8000/docs
"""

import sys
from contextlib import asynccontextmanager
from pathlib import Path

import joblib
import pandas as pd
from fastapi import FastAPI, HTTPException

# Garante que a pasta raiz esteja no path: o pipeline salvo referencia
# funcoes de src/features.py e src/pipeline.py, que precisam ser importaveis.
RAIZ = Path(__file__).resolve().parent.parent
if str(RAIZ) not in sys.path:
    sys.path.insert(0, str(RAIZ))

from src import config  # noqa: E402
from app.schemas import ClienteEntrada, PrevisaoSaida, StatusSaude  # noqa: E402

# Guarda o artefato carregado (pipeline + threshold)
ARTEFATO = {}


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Carrega o modelo UMA vez, na inicializacao do servidor."""
    if config.ARQUIVO_MODELO.exists():
        ARTEFATO.update(joblib.load(config.ARQUIVO_MODELO))
        print(f"Modelo carregado: {ARTEFATO['modelo']} | threshold = {ARTEFATO['threshold']:.2f}")
    else:
        print(f"ATENCAO: {config.ARQUIVO_MODELO} nao encontrado. Rode o notebook para gerar o modelo.")
    yield
    ARTEFATO.clear()


app = FastAPI(
    title="API de Previsao de Churn - E-commerce",
    description=(
        "Recebe os dados de um cliente e devolve a probabilidade de churn, "
        "a classificacao de risco e a acao de retencao recomendada."
    ),
    version="1.0.0",
    lifespan=lifespan,
)


def classificar_risco(probabilidade: float, threshold: float):
    """
    Faixas de risco a partir do threshold de producao (calibrado pelo custo):
      - Alto : prob >= threshold        -> entra na campanha de retencao
      - Medio: prob >= threshold / 2    -> zona de atencao, acao barata
      - Baixo: abaixo disso             -> nenhuma acao
    """
    if probabilidade >= threshold:
        return "Alto", "Enviar cupom de retencao imediatamente e acionar contato do time de CRM."
    if probabilidade >= threshold / 2:
        return "Medio", "Monitorar o cliente e incluir em campanha de engajamento sem desconto (e-mail/push)."
    return "Baixo", "Nenhuma acao de retencao necessaria. Manter comunicacao padrao."


@app.get("/health", response_model=StatusSaude, tags=["Monitoramento"])
def health():
    """Verifica se a API esta no ar e se o modelo foi carregado."""
    carregado = "pipeline" in ARTEFATO
    return StatusSaude(
        status="ok" if carregado else "modelo_nao_carregado",
        modelo_carregado=carregado,
        modelo=ARTEFATO.get("modelo"),
        threshold=ARTEFATO.get("threshold"),
    )


@app.post("/predict", response_model=PrevisaoSaida, tags=["Previsao"])
def predict(cliente: ClienteEntrada):
    """Calcula a probabilidade de churn de um cliente."""
    if "pipeline" not in ARTEFATO:
        raise HTTPException(status_code=503, detail="Modelo nao carregado. Gere models/modelo_churn.joblib.")

    # Monta um DataFrame de 1 linha, na mesma ordem de colunas do treino.
    # Padronizacao de categorias, imputacao, cashback_por_pedido e encoding
    # acontecem DENTRO do pipeline - identico ao treino.
    entrada = pd.DataFrame([cliente.model_dump()])[ARTEFATO["colunas_entrada"]]
    probabilidade = float(ARTEFATO["pipeline"].predict_proba(entrada)[0, 1])
    threshold = float(ARTEFATO["threshold"])
    risco, acao = classificar_risco(probabilidade, threshold)

    return PrevisaoSaida(
        probabilidade_churn=round(probabilidade, 4),
        churn_previsto=probabilidade >= threshold,
        classificacao_risco=risco,
        acao_recomendada=acao,
        threshold_utilizado=threshold,
    )
