# PS079 - Claims Fraud Investigation Agent

## Overview

Build a production-quality AI-powered insurance claims fraud investigation system.

This is NOT just an ML project.

The trained Isolation Forest model is already completed.

This project now focuses on building the backend architecture around that model.

The application should be modular, maintainable, and follow clean software engineering principles.

---

# Technology Stack

Language:
- Python 3.12

Backend:
- Pandas
- NumPy
- scikit-learn
- Joblib

Frontend:
- Streamlit

Model Hosting:
- HuggingFace Hub

LLM:
- Anthropic Claude API

Deployment:
- Streamlit Community Cloud

Repository:
- GitHub

---

# Folder Structure

PS079-Claims-Fraud-Agent/

app.py

requirements.txt

README.md

.gitignore

data/

models/

core/

agents/

reports/

ui/

tests/

---

# Core Architecture

The application should use a pipeline architecture.

Raw CSV

↓

Data Loader

↓

Feature Engineering

↓

Prediction Engine

↓

Evidence Builder

↓

Risk Engine

↓

Fraud Investigation Agent

↓

Report Generator

↓

Dashboard

Each module should have only ONE responsibility.

No business logic should exist inside app.py.

---

# Core Modules

## DataLoader

Responsibilities

- Load CSV files
- Parse dates
- Validate schema
- Raise meaningful exceptions
- Return DataFrames

---

## FeatureEngineer

Responsibilities

Generate exactly the same features used during model training.

Feature generation MUST remain identical to the training notebook.

Never duplicate code elsewhere.

---

## Predictor

Responsibilities

Load

- Isolation Forest
- Scaler
- Feature Schema

Perform

- Scaling
- Prediction
- Score normalization

Return anomaly scores.

---

## Evidence Builder

Responsibilities

Convert numerical features into human-readable evidence.

Example

Claim amount exceeds premium by 1000x

instead of

ratio=1000

No model inference occurs here.

---

## Risk Engine

Responsibilities

Combine

Isolation Forest score

+

Business Rules

↓

Produce

Risk Level

Risk Score

Recommendation

---

## Fraud Agent

Responsibilities

Acts as the orchestrator.

Calls every previous module.

Returns one investigation object.

The FraudAgent should NEVER implement prediction logic directly.

It should only orchestrate.

---

## Report Generator

Responsibilities

Generate structured investigation reports.

Output

JSON

and

Markdown

Later

PDF

---

# Coding Standards

Use

type hints

throughout.

Every public function

must contain

docstrings.

Avoid global variables.

No hardcoded paths.

Use pathlib.

Use logging.

Use dataclasses where appropriate.

Follow PEP8.

---

# Error Handling

Never silently ignore exceptions.

Raise meaningful custom exceptions.

---

# Testing

Every module should eventually receive unit tests.

Use pytest.

---

# Future Expansion

The architecture should make it easy to replace

Isolation Forest

with another anomaly detection model

without modifying any other module.

This is a strict requirement.