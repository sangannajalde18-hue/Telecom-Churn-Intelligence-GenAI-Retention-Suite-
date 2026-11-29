<div align="center">

# 📡 Telecom Churn Intelligence & GenAI Retention Suite

**An end-to-end system that predicts telecom customer churn, explains the drivers behind each prediction with SHAP, and uses a RAG-powered GenAI assistant to recommend personalised retention offers grounded in company policy.**

![Python](https://img.shields.io/badge/Python-3.10+-3776AB?logo=python&logoColor=white)
![Scikit-learn](https://img.shields.io/badge/scikit--learn-ML-F7931E?logo=scikitlearn&logoColor=white)
![XGBoost](https://img.shields.io/badge/XGBoost-Gradient_Boosting-189AB4)
![SHAP](https://img.shields.io/badge/SHAP-Explainability-8A2BE2)
![LangChain](https://img.shields.io/badge/LangChain-RAG-1C3C3C)
![OpenAI](https://img.shields.io/badge/OpenAI-LLM_%26_Embeddings-412991?logo=openai&logoColor=white)
![FAISS](https://img.shields.io/badge/FAISS-Vector_Store-0467DF)
![Streamlit](https://img.shields.io/badge/Streamlit-App-FF4B4B?logo=streamlit&logoColor=white)

[🚀 Live Demo]([LIVE_DEMO_LINK]) · [🎥 Demo Video]([VIDEO_LINK])

</div>

---

## 📑 Table of Contents

1. [Overview](#-overview)
2. [Business Problem](#-business-problem)
3. [Key Features](#-key-features)
4. [System Architecture](#️-system-architecture)
5. [Dataset](#-dataset)
6. [Methodology](#-methodology)
7. [Model Performance](#-model-performance)
8. [Explainability with SHAP](#-explainability-with-shap)
9. [GenAI Retention Engine (RAG)](#-genai-retention-engine-rag)
10. [Application Layer](#️-application-layer)
11. [Project Structure](#️-project-structure)
12. [Installation & Usage](#️-installation--usage)
13. [Screenshots](#️-screenshots)
14. [Tech Stack](#-tech-stack)
15. [Future Enhancements](#-future-enhancements)
16. [Author](#-author)

---

## 🎯 Overview

Customer churn is one of the biggest sources of revenue leakage in telecom. Most churn projects stop at producing a probability score. This project closes the loop from **prediction → explanation → action**:

| Stage | What it does |
|-------|--------------|
| **Predict** | A tuned machine learning model scores each customer's probability of churning |
| **Explain** | TreeSHAP attributions show *why* a specific customer is at risk |
| **Act** | A Retrieval-Augmented Generation (RAG) assistant retrieves the company's retention schemes and discount offers, and recommends the most suitable one for that customer |

---

## 💼 Business Problem

- Acquiring a new customer costs far more than retaining an existing one.
- Retention teams often know *who* might leave, but not *why*, or *which offer* to make.
- Generic, one-size-fits-all campaigns waste budget and miss genuinely at-risk customers.
- LLM-only recommendations can hallucinate offers that the company does not actually provide.

**Objective:** Build a decision-support suite that identifies high-risk customers, explains their churn drivers, and generates retention recommendations that are **grounded in the company's actual schemes and discount policies**.

---

## ✨ Key Features

- 🔍 **Churn prediction** using three models (Logistic Regression, Random Forest, XGBoost) compared on recall-focused metrics
- ⚖️ **Class imbalance handling** with `class_weight='balanced'`, with no synthetic oversampling
- 🧠 **TreeSHAP explainability** with global feature importance and per-customer waterfall charts
- 📚 **RAG pipeline** built with LangChain (LCEL), OpenAI embeddings and a FAISS vector store over the company knowledge base
- ✅ **Document relevance verification and reliability metrics** to reduce hallucinated or irrelevant recommendations
- 📊 **Interactive Streamlit app** with Plotly risk gauges, SHAP waterfall charts and a custom enterprise UI
- 🧩 **Modular backend** (`explainability.py`, `rag_engine.py`) that is cleanly decoupled from the UI

---

## 🏗️ System Architecture

```mermaid
flowchart TD
    A[Customer Profile Input] --> B[Preprocessing Pipeline]
    B --> C[Random Forest Model]
    C --> D[Churn Probability and Risk Tier]
    C --> E[TreeSHAP: Churn Drivers and Retention Anchors]
    D --> F[Streamlit UI: Risk Gauge]
    E --> G[Streamlit UI: SHAP Waterfall]
    E --> H[Driver-to-Offer Matching]
    O[(Approved Offers Catalog with Eligibility Rules)] --> H
    H --> I[Eligible Offers, max 2]
    K[(company_docs: Policies and Retention Playbook)] --> L[OpenAI Embeddings]
    L --> M[(FAISS Vector Store)]
    E --> N[Retrieve Top-K Chunks]
    M --> N
    N --> V[LLM Relevance Verifier]
    V --> W[Verified Context]
    I --> X[Grounded Generation: LangChain LCEL + gpt-4o-mini]
    W --> X
    X --> Y[Retention Brief + Agent Call Script]
    Y --> Z[Reliability Index]
    Y --> R[Streamlit UI: Recommendation Panel]
    Z --> R
```

**Design principle:** the ML layer, explainability layer and RAG layer are separate modules. The Streamlit app only orchestrates them, so each part can be tested, replaced or deployed independently.

---

## 📂 Dataset

| Attribute | Details |
|-----------|---------|
| **Source** | [Telco Customer Churn, Kaggle](https://www.kaggle.com/datasets/blastchar/telco-customer-churn) |
| **Records** | 7,043 customers |
| **Columns** | 21 (including the target) |
| **Target** | `Churn` (Yes / No) |
| **Churned customers** | 1,869 (about 26.5%) |

**Feature groups:**

- **Demographics:** gender, senior citizen, partner, dependents
- **Account information:** tenure, contract type, paperless billing, payment method
- **Services subscribed:** phone, multiple lines, internet service, online security, online backup, device protection, tech support, streaming TV and movies
- **Charges:** monthly charges, total charges

---

## 🔬 Methodology

### 1. Data Preprocessing
- Cleaned data types (including converting `TotalCharges` to numeric and handling blanks)
- Encoded categorical variables and scaled numerical features inside a single preprocessing pipeline (`cat__` and `num__` feature prefixes)

### 2. Exploratory Data Analysis
- Class distribution and churn rate analysis
- Churn behaviour across contract type, tenure, internet service, charges and support services

### 3. Modelling
Three models were trained and compared:

| Model | Purpose |
|-------|---------|
| Logistic Regression | Interpretable baseline |
| Random Forest | Non-linear ensemble benchmark |
| XGBoost | Gradient-boosted tree model |

- **Imbalance handling:** `class_weight='balanced'` only (no SMOTE, oversampling or undersampling)
- **Hyperparameter tuning and validation:** [e.g. GridSearchCV with 5-fold stratified cross-validation, edit to match your notebook]

### 4. Evaluation
Because only about one in four customers churns, accuracy alone is misleading. Models were compared on **Recall, Precision, F1-score, ROC-AUC and PR-AUC**, with emphasis on correctly catching customers who actually churn.

---

## 📈 Model Performance

| Model | Accuracy | Precision | Recall | F1-Score | ROC-AUC | PR-AUC |
|-------|:--------:|:---------:|:------:|:--------:|:-------:|:------:|
| Logistic Regression | 0.7499 | 0.5187 | 0.8020 | 0.6297 | 0.8459 | 0.6600 |
| **Random Forest** (selected) | 0.7533 | 0.5232 | **0.8040** | **0.6338** | 0.8463 | 0.6584 |
| XGBoost | **0.8072** | **0.6720** | 0.5365 | 0.5961 | **0.8471** | **0.6667** |

**Why Random Forest was selected:** in churn prediction, missing a customer who is about to leave costs more than contacting one who would have stayed, so **recall on the churn class** was the priority. Random Forest achieved the highest recall (80.4%) and the highest F1-score (0.634). XGBoost had higher accuracy and precision, but it caught only 53.7% of churners, so it would miss almost half of the customers the retention team needs to reach. ROC-AUC and PR-AUC were nearly identical across all three models, so the choice came down to recall and F1. The selected model is deployed as `churnguard_random_forest.pkl`.

<!-- ![Confusion Matrix](assets/confusion_matrix.png) -->
<!-- ![ROC Curve](assets/roc_curve.png) -->

---

## 🧠 Explainability with SHAP

TreeSHAP is used for both global and local explanations:

- **Global view:** which features drive churn across the customer base
- **Local view:** a per-customer SHAP waterfall chart in the app, showing which attributes push that customer's churn risk up or down

**Top features by mean absolute SHAP value:**

| Rank | Feature | Mean \|SHAP\| |
|:----:|---------|:-------------:|
| 1 | Contract: Two year | 0.158 |
| 2 | Tenure | 0.078 |
| 3 | Internet Service: Fiber optic | 0.076 |
| 4 | Total Charges | 0.047 |
| 5 | Tech Support: Yes | 0.036 |

**Takeaway:** contract length and customer tenure are the strongest drivers of churn behaviour, followed by the type of internet service, total charges and whether the customer has tech support.

<!-- ![SHAP Summary](assets/shap_summary.png) -->

---

## 🤖 GenAI Retention Engine (RAG)

Instead of letting an LLM invent discounts, the engine combines a **rule-based catalog of approved offers** with **verified retrieval over company documentation**. Every recommendation is therefore eligible, approved and grounded in company policy.

### Pipeline

1. **Index the knowledge base:** Markdown and text files in `company_docs/` are split by section headers into chunks, embedded with OpenAI embeddings, and stored in a **FAISS** vector store.
2. **Match approved offers:** the top SHAP churn drivers are mapped to driver tags, and each tag is matched against a catalog of approved offers. Every offer has an explicit **eligibility rule** checked against the customer's actual attributes, and a maximum of **2 offers** is recommended.
3. **Retrieve context:** a query built from the customer's churn drivers, contract and payment method retrieves the top-4 relevant chunks with similarity scores.
4. **Verify relevance:** a LangChain **LLM-as-judge evaluator chain** (`gpt-4o-mini`, temperature 0) returns structured JSON for every chunk (`is_relevant`, `relevance_score`, `reason`). Irrelevant chunks are filtered out, and a full audit trail is kept.
5. **Generate a grounded brief:** an LCEL chain (`prompt | LLM | output parser`, `gpt-4o-mini`, temperature 0.15) is instructed to use **only** the verified context and the approved offers, and never to invent offers, prices or discounts.
6. **Score reliability:** a composite reliability index is computed for every recommendation (see below).
7. **Degrade gracefully:** if the API key is missing or a call fails, the system falls back to keyword-based retrieval and a deterministic, template-based retention plan, so the app keeps working.

### Approved Offers Catalog

| Offer ID | Offer | Eligibility rule |
|----------|-------|------------------|
| `OFF-CONTRACT-01` | Contract Commitment Incentive | Month-to-month contract |
| `OFF-PAYMENT-02` | Auto-Pay Switch Incentive | Pays by electronic or mailed check |
| `OFF-FIBER-03` | Fiber Value Programme | Fiber optic internet |
| `OFF-SECURITY-04` | Online Security Trial | Internet customer without online security |
| `OFF-TECHSUPPORT-05` | Premium Tech Support Trial | Internet customer without tech support |
| `OFF-PROTECT-06` | Digital Protection Bundle | Internet customer missing 2+ digital add-ons |
| `OFF-ONBOARD-07` | New Customer Care Programme | Tenure of 12 months or less |
| `OFF-LOYAL-08` | Loyalty Bill Credit Discount | Tenure of 12+ months and monthly charges of $70+ |
| `OFF-GENERAL-00` | General Retention Review | All active accounts (fallback) |

### RAG Reliability Metrics

| Metric | What it measures | Weight |
|--------|------------------|:------:|
| **Retrieval Precision** | Share of retrieved chunks that the verifier judged relevant | 40% |
| **Offer Faithfulness** | Share of recommended offers (by ID or name) that appear in the generated brief | 30% |
| **Eligibility Compliance** | Offers validated against the customer's attributes through the eligibility rules | 30% |

The weighted **Reliability Index** is labelled **High Reliability** (80 or above), **Moderate** (60 to 79) or **Requires Review** (below 60), and is shown in the app.

### Generated Retention Brief

Each brief follows a fixed structure, so a retention agent can use it directly:

1. 🎯 Executive Churn Diagnosis
2. 🔍 Key Predictive Drivers (with SHAP contributions and retention anchors)
3. 🎁 Recommended Retention Package (offer IDs, benefits and eligibility)
4. 📞 Agent Call Script (verbatim talk-track)
5. 🛡️ Compliance & Guardrails Checklist
6. ✉️ Follow-Up Customer Message (SMS / email)

| Component | Details |
|-----------|---------|
| **Framework** | LangChain (LCEL chains, `ChatPromptTemplate`, `JsonOutputParser`, `StrOutputParser`) |
| **LLM** | OpenAI `gpt-4o-mini` (evaluator at temperature 0.0, generator at 0.15) |
| **Embeddings** | OpenAI embeddings |
| **Vector store** | FAISS |
| **Grounding** | Approved offers catalog with eligibility rules plus verified `company_docs/` context |

---

## 🖥️ Application Layer

The **Streamlit** app is a unified full-stack interface that orchestrates the Python backend modules directly.

| Layer | Implementation |
|-------|----------------|
| **Frontend / UI** | Streamlit, Plotly (interactive risk gauges and SHAP waterfall charts), custom enterprise CSS (glassmorphism header, responsive KPI cards, custom risk badges) |
| **Explainability backend** | `explainability.py`: model loading, inference pipeline, TreeSHAP attributions |
| **RAG backend** | `rag_engine.py`: LangChain LCEL chains, FAISS vector store, document relevance verification, reliability metrics |

Because the business logic is decoupled from the UI, the backend modules can be wrapped in a REST API (for example with FastAPI) if the system needs to be deployed as separate services.

---

## 🗂️ Project Structure

```text
Telecom-Churn-Intelligence-GenAI-Retention-Suite/
│
├── company_docs/                  # RAG knowledge base: retention schemes & discount offers
├── app.py                         # Streamlit application entry point
├── explainability.py              # Model loading, inference & TreeSHAP attributions
├── rag_engine.py                  # LangChain LCEL + FAISS RAG pipeline
├── telecomChurn.ipynb             # EDA, preprocessing, modelling & SHAP analysis
├── telecom churn data vois.csv    # Telco customer churn dataset
├── churnguard_random_forest.pkl   # Trained model artefact
├── requirements.txt               # Python dependencies
├── .env.example                   # Template for environment variables (API key)
├── .gitignore
└── README.md
```

---

## ⚙️ Installation & Usage

### Prerequisites
- Python 3.10 or above
- An OpenAI API key

### Setup

```bash
# 1. Clone the repository
git clone https://github.com/sangannajalde18-hue/Telecom-Churn-Intelligence-GenAI-Retention-Suite-.git
cd Telecom-Churn-Intelligence-GenAI-Retention-Suite-

# 2. Create and activate a virtual environment
python -m venv venv
source venv/bin/activate        # On Windows: venv\Scripts\activate

# 3. Install dependencies
pip install -r requirements.txt

# 4. Configure your API key
cp .env.example .env            # On Windows: copy .env.example .env
# Open .env and set your OpenAI API key, e.g.  OPENAI_API_KEY=your_key_here
```

### Run the application

```bash
streamlit run app.py
```

### Reproduce the analysis
Open `telecomChurn.ipynb` and run all cells to reproduce the EDA, model comparison and SHAP analysis.

---

## 🖼️ Screenshots

| Risk Gauge & KPIs | SHAP Waterfall | RAG Recommendation |
|:-----------------:|:--------------:|:------------------:|
| ![Dashboard](assets/dashboard.png) | ![SHAP](assets/shap_waterfall.png) | ![RAG](assets/rag_recommendation.png) |

---

## 🧰 Tech Stack

| Category | Tools |
|----------|-------|
| **Language** | Python |
| **Data & Analysis** | Pandas, NumPy, Matplotlib, Seaborn |
| **Machine Learning** | Scikit-learn, XGBoost |
| **Explainability** | SHAP (TreeSHAP) |
| **Generative AI** | LangChain (LCEL), OpenAI (chat + embeddings), FAISS |
| **Visualisation & App** | Streamlit, Plotly, custom CSS |
| **Version Control** | Git, GitHub |

---

## 🚀 Future Enhancements

- [ ] Expose `explainability.py` and `rag_engine.py` as a FastAPI REST service for microservice deployment
- [ ] Add customer lifetime value to prioritise high-value customers
- [ ] A/B test RAG-recommended offers against baseline campaigns
- [ ] Containerise with Docker and deploy to the cloud
- [ ] Add model monitoring and drift detection

---

## 👩‍💻 Author

**Sanganna Jalade**
MSc Data Science, Fergusson College, Pune

[![LinkedIn](https://img.shields.io/badge/LinkedIn-Connect-0A66C2?logo=linkedin&logoColor=white)]([https://www.linkedin.com/in/sanganna18/])
[![GitHub](https://img.shields.io/badge/GitHub-Follow-181717?logo=github&logoColor=white)](https://github.com/sangannajalde18-hue)
[![Email](https://img.shields.io/badge/Email-Contact-D14836?logo=gmail&logoColor=white)](mailto:[sangannajalde18@gmail.com])

---

<div align="center">

⭐ If you found this project useful, consider giving it a star.

</div>
