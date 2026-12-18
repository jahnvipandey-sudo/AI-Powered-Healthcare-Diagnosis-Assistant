# HealthAI – AI Healthcare Diagnosis Assistant

> **Academic AI Healthcare Decision-Support Prototype**  
> **Important Medical Notice:** HealthAI is strictly an academic decision-support prototype. It is not certified for clinical diagnosis, treatment, or emergency triage. It does not replace the professional clinical judgment of a licensed medical practitioner.

---

## 1. Project Overview

**HealthAI** is an upgraded academic AI healthcare decision-support system designed to demonstrate how modern machine learning classification and **Retrieval-Augmented Generation (RAG)** can be safely combined for preliminary symptom assessment.

The project addresses a critical real-world flaw common in naive machine learning healthcare models: **premature diagnostic certainty on non-specific inputs** (such as predicting `AIDS` from an isolated `high fever`). By introducing an evidence-based clinical validation layer, symptom intelligence, synonym mapping, and a local **ChromaDB** vector database indexing authoritative medical guidelines (WHO, CDC, MedlinePlus, NHS), HealthAI delivers transparent, uncertainty-aware differential assessments.

---

## 2. Key Upgrades in Version 2.0

| Feature | Original Implementation | Upgraded HealthAI 2.0 |
| :--- | :--- | :--- |
| **Prediction Reliability** | Blindly output AIDS on single symptom `high fever` (~9% prob) | **Clinical Validation Layer**: Detects non-specific symptoms, checks symptom overlap and coverage, returns uncertainty-aware differential analysis |
| **Chatbot Architecture** | 100% hard-coded `if/elif` string matching | **RAG Pipeline**: Semantic vector search with ChromaDB, source attribution, and emergency triage |
| **Symptom Intelligence** | Strict string comparison | **Synonym Mapping & Fuzzy Matching**: Handles medical synonyms (e.g. *stomach ache* → `stomach_pain`), spelling typos, and reports unknown inputs |
| **Disease Coverage** | Confined strictly to 41 classes | **Tiered Architecture**: Transparently separates 41 ML-predictable diseases from verified RAG-only medical knowledge |
| **REST API** | Minimal endpoints (`/predict`, `/chat`, `/health`) | Added `/api/symptoms`, `/api/diseases`, `/api/rag/query`, with request validation, timing logs, and status codes |
| **User Interface** | Basic CSS & unstyled layout | **Modern Healthcare SaaS UI**: Custom SVG branding, responsive chat drawer, typing indicator, confidence bar, clarifying questions |
| **Safety & Compliance** | Minimal emergency handling | **Automated Emergency Triage**: Detects acute red flags (chest pain, stroke, dyspnea, anaphylaxis, crisis) and escalates to emergency care |
| **Testing & Verification**| Empty `tests/` directory | Automated test suite (`test_api.py`, `test_prediction.py`, `test_chatbot.py`) + validation CSV report |

---

## 3. System Architecture

```text
User Input (Symptoms or Query)
              ↓
   [Input Normalization & Synonym Mapping]
              ↓
  ┌───────────────────────┴────────────────────────┐
  ▼                                                ▼
[Symptom Assessment Path]                [Conversational RAG Path]
  │                                                │
  ├─► ML Feature Vector (131 cols)                 ├─► Emergency Triage Filter
  │                                                │
  ├─► Logistic Regression Inference                ├─► Query Embedding (all-MiniLM-L6-v2)
  │                                                │
  ├─► Clinical Compatibility Validation            ├─► ChromaDB Vector Search
  │   - Overlap ratio & coverage check             │   - Top-K authoritative documents
  │   - Non-specific symptom detector              │
  │   - Evidence thresholding                      ├─► Clinical Knowledge Synthesizer / LLM
  │                                                │   - Structured 7-part format
  ▼                                                ▼
[Uncertainty-Aware Differential Output]   [Source-Attributed Medical Guidance]
  │                                                │
  └───────────────────────┬────────────────────────┘
                          ▼
            [Flask REST API Service Layer]
                          ▼
        [Responsive Healthcare SaaS Frontend]
```

---

## 4. Addressing the Wrong Disease Prediction Problem

### The Problem
When a user entered `high fever`, naive logistic regression models evaluated an input with 130 zeroes and 1 one. Because `AIDS` happens to have `high_fever` in its feature set along with a slightly positive intercept, the model selected `AIDS` with a tiny probability (~9.41%), and the system displayed:
```text
Predicted Disease: AIDS
Confidence: 9.41%
```
In clinical medicine, **high fever is shared by dozens of common conditions** (viral infections, malaria, typhoid, pneumonia, influenza, common cold) and is entirely non-specific. Presenting a life-altering diagnosis like AIDS based on fever alone is dangerous and medically invalid.

### The Solution: Evidence-Based Clinical Compatibility Layer
HealthAI introduces a multi-stage validation check:
1. **Non-Specific Symptom Filter**: System flags constitutional symptoms (`high_fever`, `headache`, `fatigue`, `nausea`, `vomiting`, `dizziness`, `abdominal_pain`) that cannot diagnose disease in isolation.
2. **Symptom Coverage Check**: Compares user input against the canonical disease profile. AIDS requires cardinal symptoms (`muscle_wasting`, `patches_in_throat`, `extra_marital_contacts`). When only 1 of 4 symptoms is matched (25% coverage), the prediction is halted.
3. **Probability & Evidence Thresholding**: If model probability is below 30% or symptom overlap is under 50%, the system flags `is_uncertain: true`.
4. **Transparent Uncertainty Output**:
   ```json
   {
     "success": true,
     "predicted_disease": "Inconclusive (Additional Symptoms Required)",
     "confidence": 9.41,
     "confidence_level": "Low (Uncertain)",
     "is_uncertain": true,
     "message": "The available symptom ('high fever') is a non-specific clinical symptom associated with at least 12 conditions in our reference database (including AIDS, Bronchial Asthma, Jaundice, Malaria, Dengue, Typhoid). A single generic symptom is medically insufficient to distinguish between these diseases. Please provide additional accompanying symptoms to refine the analysis.",
     "top_predictions": [
       {"disease": "AIDS", "probability": 9.41},
       {"disease": "Impetigo", "probability": 8.18},
       {"disease": "Bronchial Asthma", "probability": 5.75}
     ],
     "suggested_clarifying_symptoms": ["chills", "cough", "headache", "vomiting", "joint pain", "skin rash"]
   }
   ```

---

## 5. RAG Architecture & Medical Knowledge Base

The RAG layer indexes structured medical reference documents from authoritative sources:
- **World Health Organization (WHO)**
- **Centers for Disease Control and Prevention (CDC)**
- **MedlinePlus / National Institutes of Health (NIH)**
- **National Health Service (NHS)**

### Knowledge Base Organization
```text
knowledge_base/
├── emergency/        # Acute emergency protocols (Chest Pain, Stroke BE-FAST, Anaphylaxis, Sepsis, Crisis)
├── diseases/         # Both ML-supported (41 classes) and RAG-only conditions (COVID-19, Influenza, CKD, etc.)
├── symptoms/         # Clinical symptom guides, red flags, and when to seek care
├── precautions/      # Infection control, hygiene, dietary, and seasonal wellness guidelines
└── general_health/   # Platform guidance, confidence score interpretation, preventive medicine
```

### Response Format
Every clinical chatbot response follows a structured, transparent 7-part format:
1. **Short answer**
2. **What it may mean**
3. **Common symptoms**
4. **General information**
5. **When to seek medical care**
6. **Source / knowledge basis** (with clickable authoritative reference pills)
7. **Medical disclaimer**

### Hybrid Generation (Online & Offline Resilience)
- **Offline / Local Mode (Default)**: Uses local ChromaDB semantic search and the built-in Clinical Knowledge Synthesizer. Runs 100% locally with **zero external API keys or cloud dependencies**.
- **LLM Mode (Optional)**: If `GROQ_API_KEY` is set in `.env`, the system connects to Groq (`llama-3.1-8b-instant`) with strict medical guardrails to synthesize natural language answers from retrieved context.

---

## 6. Disease Coverage: ML vs. RAG Knowledge

To prevent misleading claims, HealthAI strictly distinguishes between:
1. **ML-Trained Diseases (41 Classes)**: Algorithmically predicted via 131 symptom feature vectors (e.g. *Dengue, Malaria, Typhoid, Fungal infection, Hepatitis A-E, Tuberculosis, Common Cold, Pneumonia, Bronchial Asthma, Diabetes, Hypertension, Migraine, GERD*).
2. **RAG Knowledge-Supported Conditions**: Conditions explained via verified medical literature retrieved from ChromaDB (*COVID-19, Seasonal Influenza, Acute Coronary Syndrome, Acute Stroke, Appendicitis, Chronic Kidney Disease, Sepsis*).

The system **never** claims that the ML classifier can diagnose diseases outside its 41 trained classes.

---

## 7. REST API Endpoints

| Method | Endpoint | Description | Request Body | Status Codes |
| :--- | :--- | :--- | :--- | :--- |
| `GET` | `/` | API metadata and documentation | None | `200` |
| `GET` | `/api/health` | Health check & component status | None | `200` |
| `GET` | `/api/symptoms` | List of 131 canonical symptoms | None | `200` |
| `GET` | `/api/diseases` | Metadata on ML vs RAG diseases | None | `200` |
| `POST` | `/api/extract-symptoms` | Extract canonical symptoms from plain text | `{"text": "I have fever and headache"}` | `200`, `400`, `500` |
| `POST` | `/api/predict` | Predict disease from symptoms or text | `{"symptoms": ["itching", "skin rash"]}` | `200`, `400`, `500` |
| `POST` | `/api/chat` | RAG medical chatbot assistant | `{"message": "What is Dengue?"}` | `200`, `400`, `500` |
| `POST` | `/api/rag/query` | Direct RAG knowledge query | `{"query": "high fever causes"}` | `200`, `400`, `500` |

---

## 8. Installation & Setup

### 🚀 1-Click Launch (All-In-One)

You can run the entire system (Flask REST backend + interactive frontend) with **a single command**:

#### Option A: Using the Python Runner
```bash
python run.py
```
*(Or in PowerShell using the virtual environment: `.\venv\Scripts\python.exe run.py`)*

#### Option B: Windows 1-Click Batch File
Simply double-click:
```text
start.bat
```
*(Or in PowerShell run: `.\start.ps1`)*

This automatically:
1. Starts the **Flask REST API** backend on `http://127.0.0.1:5000`.
2. Serves the **HealthAI Frontend UI** on `http://127.0.0.1:8000`.
3. Verifies ChromaDB and ML model readiness.
4. **Automatically opens HealthAI in your default web browser.**

---

### Manual Step-by-Step Setup (Alternative)

#### 1. Activate Virtual Environment
On Windows (PowerShell):
```powershell
.\venv\Scripts\Activate.ps1
```
On Linux/macOS:
```bash
source venv/bin/activate
```

### 3. Install Required Packages
```bash
pip install -r requirements.txt
```

### 4. Configure Environment Variables (Optional)
Copy the example environment file:
```bash
cp .env.example .env
```
*(Optional)* Add your Groq API key in `.env` if you wish to enable cloud LLM generation:
```ini
GROQ_API_KEY=your_groq_api_key_here
```
> If left blank, HealthAI operates completely offline using its local ChromaDB vector store and built-in Clinical Knowledge Synthesizer!

### 5. Start the Flask Backend Server
```bash
python backend/app.py
```
The backend starts at `http://127.0.0.1:5000`.

### 6. Open the Frontend
Open `frontend/index.html` directly in your web browser, or serve it using VS Code Live Server / Python HTTP server:
```bash
# Optional: serve frontend on port 8000
python -m http.server 8000 --directory frontend
```
Navigate to `http://127.0.0.1:8000` (or open `frontend/index.html`).

---

## 9. Automated Testing & Verification

Run the complete test suite:

```bash
# 1. Test Prediction Engine & Clinical Validation
python tests/test_prediction.py

# 2. Test RAG Chatbot & Emergency Triage
python tests/test_chatbot.py

# 3. Test Flask REST API Endpoints
python tests/test_api.py
```

### Test Results Summary

| Test Suite | Test Count | Key Scenarios Tested | Status |
| :--- | :---: | :--- | :---: |
| `test_prediction.py` | 7 | Mandatory `high fever` ≠ AIDS, multi-symptom Fungal infection, synonym mapping (*stomach ache*), unknown symptoms, empty input | **PASS** (7/7) |
| `test_chatbot.py` | 6 | Emergency chest pain triage, breathing distress, Dengue clinical Q&A, source attribution, ChromaDB retriever singleton | **PASS** (6/6) |
| `test_api.py` | 14 | Health, Symptoms, Diseases, NLP symptom extraction, Prediction validation, Chatbot, RAG query, error handling (400, 404, 405) | **PASS** (14/14) |
| **Total** | **27** | **Complete unit, integration, and clinical safety test coverage** | **100% PASS** (27/27) |

Validation and evaluation metrics reports are archived at:
- `models/validation_results.csv` (Specific test case evaluations)
- `models/ml_metrics.csv` (Overall ML accuracy, precision, recall, F1, cross-validation)
- `models/ml_per_class_metrics.csv` (Per-disease precision, recall, F1, support)

---

## 10. Clinical Safety Disclaimer

**HealthAI is an academic AI decision-support prototype.**
- It is designed strictly for research, technical demonstration, and educational purposes.
- It does **not** provide clinical diagnoses, medical consultations, or prescription guidance.
- Any model confidence score represents an internal statistical probability and must never be interpreted as clinical certainty.
- In life-threatening emergencies (acute chest pain, difficulty breathing, stroke symptoms, severe bleeding, or mental health crisis), contact emergency medical services (such as 911, 112, or 999) immediately.
