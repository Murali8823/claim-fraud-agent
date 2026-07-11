# PS079 — Claims Fraud Investigation Agent

An AI-powered insurance claims fraud investigation system built with
production-quality architecture around a pre-trained Isolation Forest model.

---

## Architecture

The application follows a **pipeline architecture** where each module has a
single responsibility:

```
Raw CSV → DataLoader → FeatureEngineer → Predictor → EvidenceBuilder → RiskEngine → FraudAgent → ReportGenerator → Dashboard
```

---

## Project Structure

```
PS079-Claims-Fraud-Agent/
│
├── app.py                          # Application entry point (thin shell)
├── requirements.txt                # Python dependencies
├── README.md                       # This file
├── .gitignore                      # Git ignore rules
│
├── data/                           # Raw CSV datasets
│   ├── insurance_data.csv
│   ├── vendor_data.csv
│   └── employee_data.csv
│
├── models/                         # Trained model artifacts
│   ├── isolation_forest.joblib
│   ├── scaler.joblib
│   └── feature_schema.json
│
├── core/                           # Core business logic modules
│   ├── __init__.py
│   ├── data_loader.py              # CSV loading and validation
│   ├── feature_engineering.py      # Feature generation
│   ├── predictor.py                # Model inference
│   ├── evidence_builder.py         # Human-readable evidence
│   └── risk_engine.py              # Risk scoring and classification
│
├── agents/                         # AI agent orchestration
│   ├── __init__.py
│   ├── fraud_agent.py              # Pipeline orchestrator
│   └── prompts.py                  # LLM prompt templates
│
├── reports/                        # Report generation
│   ├── __init__.py
│   └── report_generator.py         # JSON / Markdown / PDF reports
│
├── ui/                             # Frontend
│   ├── __init__.py
│   └── dashboard.py                # Streamlit dashboard
│
├── tests/                          # Unit tests
│   ├── __init__.py
│   ├── test_data_loader.py
│   ├── test_feature_engineering.py
│   ├── test_predictor.py
│   └── test_risk_engine.py
│
└── notebooks/
    └── model_training.ipynb        # Training notebook (reference)
```

---

## Technology Stack

| Layer          | Technology              |
|----------------|-------------------------|
| Language       | Python 3.12             |
| Backend        | Pandas, NumPy, scikit-learn, Joblib |
| Frontend       | Streamlit               |
| LLM            | Anthropic Claude API    |
| Model Hosting  | HuggingFace Hub         |
| Testing        | pytest                  |
| Deployment     | Streamlit Community Cloud |

---

## Quick Start

### 1. Create a Virtual Environment

```bash
python -m venv venv

# Windows
venv\Scripts\activate

# macOS / Linux
source venv/bin/activate
```

### 2. Install Dependencies

```bash
pip install -r requirements.txt
```

### 3. Run the Dashboard

```bash
streamlit run app.py
```

---

## Coding Standards

- Type hints on all functions
- Docstrings on all public methods
- `pathlib.Path` for file paths (no hardcoded strings)
- `logging` module (no print statements)
- `dataclasses` where appropriate
- PEP 8 compliant
- Custom exceptions for meaningful error handling

---

## License

Private — Internal Use Only.
