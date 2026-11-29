# 🛒 Previsão de Churn em E-commerce — do dado bruto à API

**SCTEC Aperfeiçoar · Integração de IA com Dados (T2) · Projeto Avaliativo Final · Opção B**
Autor: **Guilherme Batista**

> 🎥 **Vídeo de apresentação:** _[link do vídeo]_

Solução preditiva completa para identificar **clientes prestes a abandonar o app** e direcionar cupons de retenção só para quem precisa. O projeto cobre o ciclo inteiro: EDA → limpeza → feature engineering → pipeline sem Data Leakage → controle de overfitting → calibração financeira do threshold → **API REST com FastAPI**.

---

## 1. Contexto e objetivo de negócio

A plataforma quer prever `Churn = 1` (cliente vai sair) para disparar campanhas **preventivas**. Os dois erros do modelo têm custos bem diferentes:

| Erro | O que acontece | Custo por cliente (premissa) |
|---|---|---|
| **Falso Positivo** | Cliente fiel recebe cupom sem precisar | **R$ 50** (cupom) |
| **Falso Negativo** | Cliente que ia sair não é avisado e vai embora | **R$ 500** (margem de 12 meses + custo de aquisição de outro cliente) |

👉 **Perder um cliente custa 10x mais que um cupom "desperdiçado"**. Por isso o modelo prioriza **Recall** e o threshold é calibrado para **minimizar o custo total**, e não a acurácia. As premissas ficam em [`src/config.py`](src/config.py).

---

## 2. Resultado em uma tabela

Base de teste: 1.015 clientes nunca vistos no treino, 168 deles com churn.

| Estratégia | Clientes em risco encontrados | Cupons desnecessários | Custo dos erros |
|---|---|---|---|
| Não fazer nada | 0 de 168 | 0 | **R$ 84.000** |
| Cupom para todos | 168 de 168 | 847 | **R$ 42.350** |
| KNN (k=5) | 164 de 168 | 113 | **R$ 7.650** |
| ✅ **Random Forest (max_depth=15) + threshold 0,28** | **167 de 168** | 81 | **R$ 4.550** |

**Modelo em produção:** Random Forest · ROC-AUC 0,996 · Recall 99,4% · threshold 0,28.

---

## 3. Estrutura do repositório

```
├── app/
│   ├── main.py                  # API FastAPI (GET /health, POST /predict)
│   └── schemas.py               # contrato Pydantic de entrada/saída
├── data/raw/
│   └── ecommerce_churn.csv      # base original (fonte: link do enunciado)
├── docs/
│   ├── exemplos_requisicao.json # clientes de exemplo para testar a API
├── models/
│   └── modelo_churn.joblib      # pipeline campeão + threshold + métricas
├── notebooks/
│   └── projeto_churn_ecommerce.ipynb  # Fases 1 a 6 (executado)
├── reports/figures/             # gráficos gerados pelo notebook
├── src/
│   ├── config.py                # caminhos, colunas e premissas de custo
│   ├── features.py              # padronização de categorias + cashback_por_pedido
│   └── pipeline.py              # Pipeline/ColumnTransformer, ClipadorIQR, SMOTE
├── requirements.txt
└── README.md
```

---

## 4. Dicionário de dados (atualizado)

| Coluna | Tipo | Descrição |
|---|---|---|
| `CustomerID` | id | Chave técnica, **removida do modelo** |
| **`Churn`** | alvo | 1 = cliente abandonou, 0 = continua |
| `Tenure` | num | Meses de relacionamento |
| `PreferredLoginDevice` | cat | Dispositivo de login (`Phone` → `Mobile Phone`) |
| `CityTier` | num | Nível da cidade (1 a 3) |
| `WarehouseToHome` | num | Distância armazém → casa (km) |
| `PreferredPaymentMode` | cat | Forma de pagamento (`CC` → `Credit Card`, `COD` → `Cash on Delivery`) |
| `Gender` | cat | Gênero |
| `HourSpendOnApp` | num | Horas por dia no app |
| `NumberOfDeviceRegistered` | num | Dispositivos cadastrados |
| `PreferedOrderCat` | cat | Categoria preferida (`Mobile` → `Mobile Phone`) |
| `SatisfactionScore` | num | Satisfação (1 a 5) |
| `MaritalStatus` | cat | Estado civil |
| `NumberOfAddress` | num | Endereços cadastrados |
| `Complain` | num | Reclamou no último mês (1 = sim) |
| `OrderAmountHikeFromlastYear` | num | Aumento % no valor dos pedidos vs ano anterior |
| `CouponUsed` | num | Cupons usados no último mês |
| `OrderCount` | num | Pedidos no último mês |
| `DaySinceLastOrder` | num | Dias desde o último pedido |
| `CashbackAmount` | num | Cashback médio no último mês |
| 🆕 **`cashback_por_pedido`** | num | **`CashbackAmount / OrderCount`**: benefício percebido por compra. Criada em [`src/features.py`](src/features.py) **depois** da imputação, com proteção contra divisão por zero (denominador 0 vira 1) |

---

## 5. Principais descobertas da EDA

| | |
|---|---|
| ![Alvo](reports/figures/01_alvo_desbalanceado.png) | ![Perfis](reports/figures/04_churn_por_perfil.png) |

- **Alvo desbalanceado:** só 16,8% de churn. A acurácia engana (um modelo que diz "ninguém sai" acerta 83%), por isso usamos Recall, F1 e ROC-AUC, split estratificado e balanceamento só no treino.
- **Clientes novos saem mais:** `Tenure` tem a correlação mais forte (−0,35). Com 0 ou 1 mês de casa, o churn passa de 50%.
- **Reclamação triplica o risco:** churn de 32% entre quem reclamou, contra 11% entre quem não reclamou.
- **Solteiros** e a categoria **Mobile Phone** têm o maior churn. Quem recebe **menos cashback por pedido** também sai mais.
- **Qualidade dos dados:** 557 duplicadas escondidas pelo `CustomerID`, nulos em 7 colunas (~5% cada, 1/3 das linhas com algum nulo), rótulos sinônimos e outliers (`WarehouseToHome` = 127 km).

### Tratamento (Fase 2)

| Problema | Decisão | Justificativa |
|---|---|---|
| Duplicadas | **Removidas** (557) | São cópias exatas sem o ID. Se ficassem, poderiam cair no treino e no teste ao mesmo tempo (leakage) |
| Nulos numéricos | **Mediana**, dentro do pipeline | 6 de 7 colunas têm assimetria positiva (0,75 a 2,46), e a mediana não é puxada pela cauda. Apagar as linhas perderia 1/3 da base |
| Rótulos sinônimos | **Unificados** | Evita que o One-Hot divida a mesma categoria em duas colunas |
| `WarehouseToHome` > 100 | **Removidos** (2 linhas) | Valores isolados (126/127 vs máximo de 36), provável erro de digitação |
| Outliers reais (`CouponUsed`, `OrderCount`…) | **Mantidos** no RF / **clipping IQR** no KNN | Árvores são robustas a outliers. O KNN mede distância e é sensível a eles, por isso recebe clipping com limites aprendidos só no treino |

---

## 6. Pipeline sem Data Leakage

```mermaid
flowchart LR
    A["CSV bruto"] --> B["Padroniza rótulos, remove duplicadas e erros de digitação"]
    B --> C{"Split estratificado 80/20"}
    C -->|X_train| D["pipeline.fit"]
    C -->|X_test| E["pipeline.predict"]
    D --> P1
    E --> P1
    subgraph PIPE["Pipeline salvo em .joblib"]
        P1["padronizar"] --> P2["SimpleImputer mediana/moda"]
        P2 --> P3["cashback_por_pedido"]
        P3 --> P4["ClipadorIQR - só KNN"]
        P4 --> P5["OneHot + StandardScaler"]
        P5 --> P6["SMOTE só no fit - só KNN"]
        P6 --> P7["Modelo"]
    end
```
<sub>* etapas usadas só no KNN. O Random Forest usa `class_weight="balanced"` no lugar do SMOTE.</sub>

- Antes do split entram **apenas regras determinísticas**, que não aprendem nada com a distribuição dos dados.
- **Tudo que aprende estatística** (mediana, limites IQR, média/desvio, categorias, SMOTE) é ajustado **só no treino** dentro do pipeline.
- O mesmo pipeline é salvo e carregado pela API. A feature `cashback_por_pedido` roda **com o mesmo código** no treino e em produção.

---

## 7. Modelagem e diagnóstico de overfitting

Duas famílias, com o hiperparâmetro de complexidade variando, medidas em **Treino × Validação cruzada (5 folds) × Teste**:

![Curvas de overfitting](reports/figures/07_curvas_overfitting.png)

| Modelo | Valores testados | Escolhido | AUC treino | AUC validação | AUC teste |
|---|---|---|---|---|---|
| KNN + SMOTE | k = 1, 3, 5, 7, 11, 21, 41 | **k = 5** | 0,999 | 0,943 | 0,977 |
| Random Forest (balanced) | max_depth = 2, 4, 6, 8, 10, 12, 15, 20, None | **max_depth = 15** | 1,000 | **0,982** | **0,996** |

- **KNN, k = 1:** overfitting clássico. Treino = 1,000 e validação = 0,904, a maior distância da grade. **k = 41** é underfitting. O equilíbrio é **k = 5**, no pico da validação.
- **Random Forest:** a validação sobe até a profundidade 15 e depois **estabiliza** (0,982 em 15, 20 e None), enquanto o treino já está saturado em 1,000. O F1 de teste chega a cair (0,945 → 0,93). É aí que o modelo começa a decorar. O equilíbrio é **max_depth = 15**.
- **Critério de escolha:** a maior AUC de **validação** (o teste não participa da escolha). Em caso de empate, fica o modelo mais simples.

---

## 8. Avaliação financeira e veredito

![Custo por threshold](reports/figures/09_custo_por_threshold.png)

O threshold foi escolhido com probabilidades **out-of-fold** do treino, sem usar o teste. O ótimo do RF é **0,28**.

**Achado importante:** **53% do teste** tem um cliente "quase gêmeo" no treino (diferença de até 2 das 18 colunas), provavelmente o mesmo cliente em momentos diferentes. Nesses casos o modelo já "decorou" a resposta, e qualquer threshold acerta. Separando os grupos:

| Clientes do teste | Threshold 0,50 | Threshold 0,28 |
|---|---|---|
| Com gêmeo no treino (535) | recall 100% · R$ 100 | recall 100% · R$ 1.700 |
| **Realmente novos (480)** | recall 89,8% · R$ 3.550 | **recall 98,3% · R$ 2.850** ✅ |

Em produção, os clientes avaliados são **novos**. Para eles o threshold 0,28 encontra mais clientes em risco e custa menos.

### ✅ Veredito
**Random Forest (`max_depth=15`, `class_weight="balanced"`) com threshold 0,28**, porque:
1. Tem o **menor custo** de erros: R$ 4.550 contra R$ 7.650 do KNN e R$ 84.000 sem modelo.
2. Deixa escapar só **1 de 168** clientes em risco (o FN é o erro de R$ 500).
3. Tem a **melhor generalização** (AUC de validação 0,982 vs 0,943).
4. É **robusto** a outliers e a escala na entrada da API.
5. Gera **probabilidades contínuas**, que permitem calibrar o threshold. O KNN (k=5) só gera degraus de 0,2.

---

## 9. Como executar

### 9.1 Instalação
Pré-requisito: **Python 3.12+**

```bash
git clone https://github.com/batistagui/Projeto_Avaliativo_Final_IA_Churn_Guilherme-Batista_T2.git
cd Projeto_Avaliativo_Final_IA_Churn_Guilherme-Batista_T2

python -m venv .venv
# Windows
.venv\Scripts\activate
# Linux/Mac
source .venv/bin/activate

pip install -r requirements.txt
```

### 9.2 (Opcional) Treinar novamente
Abra `notebooks/projeto_churn_ecommerce.ipynb` no VS Code/Jupyter e execute **Run All** (~2 minutos). O notebook recria `models/modelo_churn.joblib` e os gráficos de `reports/figures/`.

### 9.3 Subir a API
Na **raiz** do projeto:
```bash
uvicorn app.main:app --reload
```
- Swagger UI: **http://127.0.0.1:8000/docs**
- Health check: http://127.0.0.1:8000/health

### 9.4 Endpoints

**`GET /health`**
```json
{"status": "ok", "modelo_carregado": true, "modelo": "Random Forest (max_depth=15)", "threshold": 0.28}
```

**`POST /predict`** (o corpo de exemplo já vem preenchido no Swagger)
```json
{
  "Tenure": 0, "PreferredLoginDevice": "Mobile Phone", "CityTier": 3, "WarehouseToHome": 22,
  "PreferredPaymentMode": "Debit Card", "Gender": "Female", "HourSpendOnApp": 3,
  "NumberOfDeviceRegistered": 3, "PreferedOrderCat": "Fashion", "SatisfactionScore": 5,
  "MaritalStatus": "Single", "NumberOfAddress": 3, "Complain": 1,
  "OrderAmountHikeFromlastYear": 20, "CouponUsed": 0, "OrderCount": 1,
  "DaySinceLastOrder": 0, "CashbackAmount": 186
}
```
Resposta:
```json
{
  "probabilidade_churn": 0.9717,
  "churn_previsto": true,
  "classificacao_risco": "Alto",
  "acao_recomendada": "Enviar cupom de retencao imediatamente e acionar contato do time de CRM.",
  "threshold_utilizado": 0.28
}
```

| Faixa de risco | Regra | Ação |
|---|---|---|
| **Alto** | prob ≥ 0,28 | Cupom de retenção + contato do CRM |
| **Médio** | 0,14 ≤ prob < 0,28 | Campanha de engajamento sem desconto |
| **Baixo** | prob < 0,14 | Nenhuma ação |

**Validação de entrada (Pydantic):** valores fora da faixa (ex.: `SatisfactionScore = 7`) ou categorias desconhecidas retornam **HTTP 422**. Campos numéricos podem ser enviados como `null`, e o pipeline imputa a mediana do treino. Outros clientes de teste estão em [`docs/exemplos_requisicao.json`](docs/exemplos_requisicao.json).

---

## 10. Conclusão e próximos passos

O modelo reduz o custo dos erros de **R$ 84 mil** (sem ação) para **R$ 4,5 mil** no conjunto de teste. Ele encontra praticamente todos os clientes em risco e gasta cupom com menos de 10% dos clientes fiéis.

**Próximos passos:**
- Deduplicar também por similaridade, ou separar treino e teste por período, para medir o desempenho real com mais rigor.
- Validar as premissas de custo com a área financeira.
- Criar indicadores de "dado ausente" (os nulos de `Tenure` e `WarehouseToHome` têm churn ~2x maior).
- Monitorar o churn real após as campanhas e retreinar o modelo periodicamente.

---
<sub>Base de dados: [E-commerce Churn (link do enunciado)](https://drive.google.com/file/d/1Gcdv7zg4BDquToRBdRwIDksHicJPO0dd/view?usp=sharing)</sub>
