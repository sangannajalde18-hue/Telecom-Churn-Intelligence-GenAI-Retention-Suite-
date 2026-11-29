# 🛡️ Telecom Churn Intelligence & GenAI Retention Suite (RetainIQ)

[![Python 3.10+](https://img.shields.io/badge/Python-3.10+-blue.svg)](https://www.python.org/)
[![Streamlit](https://img.shields.io/badge/Streamlit-1.35+-FF4B4B.svg)](https://streamlit.io/)
[![LangChain](https://img.shields.io/badge/LangChain-1.5+-green.svg)](https://www.langchain.com/)
[![Scikit-Learn](https://img.shields.io/badge/Scikit--Learn-1.3+-orange.svg)](https://scikit-learn.org/)
[![TreeSHAP](https://img.shields.io/badge/Explainability-TreeSHAP-brightgreen.svg)](https://shap.readthedocs.io/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)

An enterprise-grade customer retention platform that bridges **Explainable Machine Learning (Random Forest + TreeSHAP)** with a **Verified LangChain Retrieval-Augmented Generation (RAG)** copilot. It diagnoses customer churn risk, audits retrieved company documentation for relevance, and generates policy-compliant retention plans and verbatim agent call scripts.

---

## 📌 Architecture Overview

```mermaid
flowchart TD
    A["Customer Data\n(19 Behavioral & Billing Features)"] --> B["Random Forest Pipeline\n(Preprocessing + Model .pkl)"]
    A --> C["TreeSHAP Attribution Engine\n(Local Feature Impact)"]
    
    B --> D["Churn Risk Probability &\nClassification Tier"]
    C --> E["Directional Drivers\n(+Churn Accelerators / -Loyalty Anchors)"]
    
    D --> F["LangChain Vector Search\n(FAISS + OpenAI Embeddings)"]
    E --> F
    G["Company Retention Playbook\n(company_info_template.md)"] --> F
    
    F --> H["LangChain Document Relevance Auditor\n(Prompt | LLM | JsonOutputParser)"]
    H -->|Irrelevant Chunks| I["Filtered Out (Noise Purge)"]
    H -->|Relevant Chunks| J["Verified Passages"]
    
    J --> K["LangChain Retention Generator\n(Prompt | GPT-4o-mini | StrOutputParser)"]
    K --> L["Executive Retention Brief,\nAgent Talk-Track & Follow-Up SMS"]
    
    J --> M["RAG Reliability Scorecard\n(Precision, Faithfulness, Eligibility)"]
```

---

## 🚀 Key Features

### 1. 🔍 Explainable ML & Local Feature Attribution
- **Random Forest Classifier Pipeline:** Predicts churn probability and assigns severity tiers (*High Risk &ge; 70%, Medium Risk 40–70%, Low Risk < 40%*).
- **TreeSHAP Explainability:** Decomposes individual scores into **Churn Accelerators** (positive SHAP pushing towards churn) and **Loyalty Anchors** (negative SHAP keeping the customer loyal).
- **Interactive Visualizations:** High-polish Plotly semi-circular speedometer gauges and bidirectional horizontal waterfall charts.

### 2. 🧠 Verified LangChain RAG Retention Copilot
- **Semantic Markdown Chunking:** Parses `company_info_template.md` by section headers (`### OFF-...`) to preserve complete offer terms, discount limits, and eligibility rules.
- **Automated Relevance Verification:** Uses an LLM evaluator chain to score candidate chunks (0.0 to 1.0) and purge irrelevant passages before generation.
- **RAG Reliability Triad:** Measures and displays real-time **Retrieval Precision**, **Grounded Faithfulness**, and **100% Policy Eligibility Compliance**.
- **Agent Call Script:** Outputs ready-to-read, empathetic phone talk-tracks for frontline retention agents.

### 3. 💻 Modern Enterprise Dashboard (Streamlit)
- **🎯 Individual Risk & Retention Suite:** 1-click archetype presets (*High-Risk Fiber Customer, Senior Citizen, Loyal Multi-Line Household*) and full profile diagnostics.
- **📊 Portfolio Fleet Scanner:** Batch-score uploaded CSVs or included telecom dataset, calculate total monthly revenue at risk, and triage at-risk accounts.
- **💬 AI Retention Policy Assistant:** RAG chatbot answering company policy questions with direct source citations.
- **📚 Company Knowledge Playbook:** Interactive catalog of all 14 retention offers (`OFF-CONTRACT-01` to `OFF-CROSSSELL-13`) and role discount limits.

---

## 🛠️ Tech Stack

- **Machine Learning:** Scikit-Learn, Random Forest, ColumnTransformer, Pipeline, Joblib
- **Explainable AI (XAI):** TreeSHAP, Plotly (Gauge & Waterfall charts)
- **GenAI & RAG:** LangChain (LCEL), OpenAI (GPT-4o-mini & Embeddings), FAISS Vector Store
- **Web Interface:** Streamlit, Custom Modern Enterprise CSS Theme
- **Data Engineering:** Pandas, NumPy

---

## 📦 Installation & Quickstart

### 1. Clone the Repository
```bash
git clone https://github.com/sangannajalde18-hue/Telecom-Churn-Intelligence-GenAI-Retention-Suite-.git
cd Telecom-Churn-Intelligence-GenAI-Retention-Suite-
```

### 2. Set Up Virtual Environment
```bash
# Windows
python -m venv myenv
.\myenv\Scripts\activate

# macOS / Linux
python3 -m venv myenv
source myenv/bin/activate
```

### 3. Install Dependencies
```bash
pip install -r requirements.txt
```

### 4. Configure Environment Variables
Create a `.env` file in the root directory:
```env
OPENAI_API_KEY="your-openai-api-key-here"
```
*(Note: If no API key is provided, the platform automatically runs on the deterministic playbook engine).*

### 5. Launch the Application
```bash
streamlit run app.py
```
Open **`http://localhost:8501`** in your browser.

---

## 📁 Repository Structure

```text
├── app.py                         # Streamlit multi-tab enterprise dashboard
├── explainability.py              # ML inference, TreeSHAP attribution & Plotly charts
├── rag_engine.py                  # LangChain RAG pipeline, relevance auditor & reliability matrix
├── churnguard_random_forest.pkl   # Trained scikit-learn pipeline (.pkl)
├── company_docs/
│   └── company_info_template.md   # Retention playbook, offers, and governance rules
├── telecom churn data vois.csv    # Benchmark dataset for portfolio fleet scoring
├── telecomChurn.ipynb             # Model training, exploratory analysis & SHAP evaluation
├── requirements.txt               # Project Python dependencies
├── .env.example                   # Example environment configuration
├── .gitignore                     # Git ignore rules (protects credentials & venv)
└── README.md                      # Project documentation
```

---

## 🛡️ License
This project is licensed under the MIT License.
