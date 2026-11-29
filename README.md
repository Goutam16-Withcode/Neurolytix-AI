# Neurolytix AI 🧠

**Neurolytix AI** is a next-generation automated machine learning, data intelligence, and **Agentic RAG decision engine** designed for both non-technical business users and data scientists. 

Featuring a modern **Aceternity UI-inspired light theme** on **Next.js**, it transforms raw data into verified executive decisions, automated ML models, and high-FPS visual analytics.

---

## 🚀 Key Features (v3.0)

* **🤖 Real Multi-Algorithm AutoML Tournament**: Trains actual `LightGBM`, `XGBoost`, `HistGradientBoosting`, `RandomForest`, Time-Series causal lag models, and `TF-IDF` NLP pipelines on your active dataset — auto-detecting classification vs. regression, computing real ROC-AUC / F1 / R² / Confusion Matrices / Feature Importances, and persisting the winning Champion pipeline.
* **⚡ Schema-Synced Live Inference & Code Export**: Auto-generates interactive feature sliders/selectors from the active dataset's columns, scores predictions in real time via `POST /api/model/predict`, and exports ready-to-run Python REST snippets.
* **⚖️ Grounded Agentic RAG & JEV Decision Room**: `JEVDecisionEngine` retrieves real numerical correlations, completeness stats, and trained Champion feature drivers before running multi-agent consensus (`Aria`, `Marcus`, `Chloe` ➔ Fact Verifier ➔ JEV Verdict).
* **🛡️ Subgroup Fairness & Welch's T-Test Diagnostics**: Real subgroup target disparity audits (`GET /api/diagnostics/fairness`) and `scipy.stats.ttest_ind` hypothesis testing (`POST /api/statistics/test`).
* **🧹 Real 1-Click Auto-Clean & Export**: Drops duplicates, imputes median/mode nulls, caps IQR outliers (`POST /api/clean`), and exports cleaned CSVs (`GET /api/dataset/download`).
* **📝 Multi-Format Executive Dossiers**: Printable PDF (`@media print`), Markdown (`.md`), and JSON bundle exports synced with live trained models and JEV decisions.
* **⌨️ Pro Navigation & `⌘K` Quick Palette**: Phase completion badges (`✓`), synchronized benchmark dataset switcher, and keyboard-first `Ctrl/Cmd + K` studio jumping.

---

## 🛠️ Quick Start

### 1. Launch Full-Stack Studio (Recommended)
Double-click `run_fullstack.bat` or run:

```bash
# Terminal 1: Python FastAPI API Server
python -m uvicorn server:app --host 127.0.0.1 --port 8000 --reload

# Terminal 2: Next.js Frontend
cd web
npm run dev
```

Open your browser to **`http://localhost:3000`** to access the Next.js Studio.

---

## 📁 Architecture & Project Structure

* `web/`: Next.js 16+ React 19 App Router frontend with Aceternity UI and Tailwind CSS.
  * `src/app/page.tsx`: Main studio entry point.
  * `src/components/bento-hub.tsx`: Bento grid health and model showcase.
  * `src/components/decision-room.tsx`: Agentic RAG & JEV consensus decision engine.
  * `src/components/automl-studio.tsx`: AutoML tournament and feature importance explainability.
  * `src/components/dataset-studio.tsx`: Data ingestion and interactive table explorer.
  * `src/components/ai-copilot-drawer.tsx`: Natural language AI copilot.
  * `src/components/reports-hub.tsx`: One-click executive PDF report generator.
* `server.py`: FastAPI server bridging Next.js to Python data science algorithms.
* `src/`: 32 core Python modules:
  * `jev_decision_engine.py`: Agentic RAG and JEV deliberation engine.
  * `automl.py`: XGBoost, LightGBM, and CatBoost pipelines.
  * `offline_rag.py`: Offline vector embeddings and retrieval.
  * `dataset_intelligence.py` & `cleaning.py`: Automated quality scanning and imputation.
  * `agents.py` & `autonomous.py`: Autonomous AI data scientist agents.
* `app.py`: Legacy Streamlit interface (accessible via `streamlit run app.py`).
