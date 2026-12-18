"""
HealthAI - REST API Backend
============================
Academic AI Healthcare Decision-Support Prototype
Flask REST API with Machine Learning Prediction & RAG Medical Knowledge Layer
"""

import logging
import os
import sys
import time
from pathlib import Path
from flask import Flask, request, jsonify
from flask_cors import CORS
from dotenv import load_dotenv

# ==========================================================
# PROJECT PATH & CONFIGURATION
# ==========================================================

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.append(str(PROJECT_ROOT))

load_dotenv(PROJECT_ROOT / ".env")

# Configure Logging
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s"
)
logger = logging.getLogger("HealthAI-API")

# ==========================================================
# SERVICE & RAG IMPORTS
# ==========================================================

from backend.services.diagnosis_service import (
    analyze_symptoms_service,
    get_all_supported_symptoms,
    get_all_diseases_metadata
)
from backend.chatbot import chatbot_response
from backend.rag.generator import answer_medical_query
from backend.rag.ingest import ingest_knowledge_base

# Auto-ensure knowledge base is indexed
try:
    ingest_knowledge_base(force_reindex=False)
except Exception as e:
    logger.warning(f"ChromaDB auto-ingest check warning: {e}")

# ==========================================================
# CREATE FLASK APP
# ==========================================================

app = Flask(__name__)
CORS(app, resources={r"/api/*": {"origins": "*"}})

# Request timing middleware
@app.before_request
def start_timer():
    request.start_time = time.time()


@app.after_request
def log_request(response):
    if hasattr(request, "start_time"):
        elapsed_ms = round((time.time() - request.start_time) * 1000, 2)
        logger.info(f"{request.method} {request.path} [{response.status_code}] - {elapsed_ms}ms")
    return response


# ==========================================================
# 1. ROOT ROUTE
# ==========================================================

@app.route("/", methods=["GET"])
def home():
    return jsonify({
        "success": True,
        "name": "HealthAI - AI Healthcare Diagnosis Assistant API",
        "version": "2.0-academic",
        "status": "operational",
        "description": "Academic AI decision-support prototype with ML symptom validation and RAG knowledge retrieval.",
        "endpoints": {
            "health": "GET /api/health",
            "symptoms": "GET /api/symptoms",
            "diseases": "GET /api/diseases",
            "predict": "POST /api/predict",
            "chat": "POST /api/chat",
            "rag_query": "POST /api/rag/query"
        },
        "disclaimer": "HealthAI is an academic decision-support prototype. It does not provide clinical diagnosis or treatment."
    })


# ==========================================================
# 2. HEALTH CHECK ROUTE
# ==========================================================

@app.route("/api/health", methods=["GET"])
def health_check():
    return jsonify({
        "success": True,
        "status": "healthy",
        "service": "HealthAI Decision-Support System",
        "components": {
            "ml_predictor": "loaded",
            "clinical_validation": "active",
            "chroma_rag": "ready"
        },
        "timestamp": time.time()
    }), 200


# ==========================================================
# 3. SYMPTOMS DIRECTORY ROUTE
# ==========================================================

@app.route("/api/symptoms", methods=["GET"])
def get_symptoms():
    try:
        symptoms = get_all_supported_symptoms()
        return jsonify({
            "success": True,
            "count": len(symptoms),
            "symptoms": symptoms
        }), 200
    except Exception as error:
        logger.error(f"Error fetching symptoms: {error}")
        return jsonify({
            "success": False,
            "error": "Failed to retrieve symptom list."
        }), 500


@app.route("/api/extract-symptoms", methods=["POST"])
def extract_symptoms():
    try:
        data = request.get_json(silent=True) or {}
        text = data.get("text", "").strip()
        if not text:
            return jsonify({
                "success": False,
                "error": "'text' field is required."
            }), 400

        from ml.symptom_nlp import extract_symptoms_from_text
        res = extract_symptoms_from_text(text)
        return jsonify({
            "success": True,
            "extracted_symptoms": res.get("matched_symptoms", []),
            "unrecognized_terms": res.get("unrecognized_terms", []),
            "mappings": res.get("mappings", []),
            "data": res
        }), 200
    except Exception as error:
        logger.error(f"Error extracting symptoms: {error}")
        return jsonify({
            "success": False,
            "error": "Failed to extract symptoms from text."
        }), 500


# ==========================================================
# 4. DISEASES DIRECTORY ROUTE (ML vs RAG Separation)
# ==========================================================

@app.route("/api/diseases", methods=["GET"])
def get_diseases():
    try:
        meta = get_all_diseases_metadata()
        return jsonify({
            "success": True,
            "data": meta
        }), 200
    except Exception as error:
        logger.error(f"Error fetching diseases: {error}")
        return jsonify({
            "success": False,
            "error": "Failed to retrieve disease metadata."
        }), 500


# ==========================================================
# 5. PREDICTION ROUTE (With Validation & Uncertainty Check)
# ==========================================================

@app.route("/api/predict", methods=["POST"])
def predict():
    try:
        data = request.get_json(silent=True)
        if data is None:
            return jsonify({
                "success": False,
                "error": "Request body must contain valid JSON."
            }), 400

        symptoms = data.get("symptoms")
        if symptoms is None and "text" in data:
            symptoms = data.get("text")

        if symptoms is None:
            return jsonify({
                "success": False,
                "error": "Missing 'symptoms' or 'text' field."
            }), 400

        if not isinstance(symptoms, (list, str)):
            return jsonify({
                "success": False,
                "error": "'symptoms' must be a list of symptoms or a text string."
            }), 400

        if isinstance(symptoms, list) and len(symptoms) == 0:
            return jsonify({
                "success": False,
                "error": "Please provide at least one symptom."
            }), 400

        if isinstance(symptoms, str) and not symptoms.strip():
            return jsonify({
                "success": False,
                "error": "Text description cannot be empty."
            }), 400

        # Execute clinical analysis service
        result = analyze_symptoms_service(symptoms)

        status_code = 200 if result.get("success", False) else 400
        return jsonify(result), status_code

    except Exception as error:
        logger.error(f"Prediction API exception: {error}", exc_info=True)
        return jsonify({
            "success": False,
            "error": "An internal server error occurred while analyzing symptoms."
        }), 500


# ==========================================================
# 6. RAG CHATBOT ROUTE
# ==========================================================

@app.route("/api/chat", methods=["POST"])
def chat():
    try:
        data = request.get_json(silent=True)
        if not data:
            return jsonify({
                "success": False,
                "error": "Request body must contain valid JSON."
            }), 400

        message = data.get("message", "").strip()
        history = data.get("history", [])

        if not message:
            return jsonify({
                "success": False,
                "error": "Message is required."
            }), 400

        # Call RAG Chatbot
        response = chatbot_response(message, history=history)

        return jsonify(response), 200

    except Exception as error:
        logger.error(f"Chatbot API exception: {error}", exc_info=True)
        return jsonify({
            "success": False,
            "error": "An internal server error occurred while processing your message."
        }), 500


# ==========================================================
# 7. DEDICATED RAG QUERY ROUTE
# ==========================================================

@app.route("/api/rag/query", methods=["POST"])
def rag_query():
    try:
        data = request.get_json(silent=True)
        if not data:
            return jsonify({
                "success": False,
                "error": "Request body is required."
            }), 400

        query = data.get("query", "").strip()
        if not query:
            return jsonify({
                "success": False,
                "error": "'query' parameter is required."
            }), 400

        result = answer_medical_query(query)
        return jsonify(result), 200

    except Exception as error:
        logger.error(f"RAG query exception: {error}", exc_info=True)
        return jsonify({
            "success": False,
            "error": "Failed to process RAG knowledge query."
        }), 500


# ==========================================================
# ERROR HANDLERS
# ==========================================================

@app.errorhandler(400)
def bad_request(error):
    return jsonify({
        "success": False,
        "error": "Bad request. Please verify request parameters."
    }), 400


@app.errorhandler(404)
def not_found(error):
    return jsonify({
        "success": False,
        "error": "Endpoint not found."
    }), 404


@app.errorhandler(405)
def method_not_allowed(error):
    return jsonify({
        "success": False,
        "error": "HTTP method not allowed for this endpoint."
    }), 405


@app.errorhandler(500)
def internal_error(error):
    return jsonify({
        "success": False,
        "error": "Internal server error."
    }), 500


# ==========================================================
# SERVER ENTRY POINT
# ==========================================================

if __name__ == "__main__":
    port = int(os.getenv("PORT", 5000))
    debug = os.getenv("DEBUG", "True").lower() == "true"

    print("=" * 70)
    print("HealthAI - AI Healthcare Diagnosis Assistant API")
    print("Version: 2.0 (Academic Decision-Support Prototype)")
    print("=" * 70)
    print(f"\nServer running at: http://127.0.0.1:{port}/")
    print(f"Health Check:     http://127.0.0.1:{port}/api/health")
    print(f"Symptoms List:    http://127.0.0.1:{port}/api/symptoms")
    print(f"Diseases List:    http://127.0.0.1:{port}/api/diseases")
    print(f"Predict Endpoint: POST http://127.0.0.1:{port}/api/predict")
    print(f"Chat Endpoint:    POST http://127.0.0.1:{port}/api/chat")
    print(f"RAG Endpoint:     POST http://127.0.0.1:{port}/api/rag/query")
    print("=" * 70)

    app.run(
        host="127.0.0.1",
        port=port,
        debug=debug
    )
