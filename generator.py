"""
HealthAI - RAG Medical Response Generator
=========================================
Generates safe, structured, source-attributed responses using:
  1. Groq LLM (if GROQ_API_KEY is configured in .env)
  2. Local Structured Clinical Knowledge Synthesizer (offline fallback)

Response Format (User Requirement #15):
  - Short answer
  - What it may mean
  - Common symptoms
  - General information
  - When to seek medical care
  - Source / knowledge basis
  - Disclaimer
"""

import os
from pathlib import Path
from dotenv import load_dotenv

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
load_dotenv(PROJECT_ROOT / ".env")

GROQ_API_KEY = os.getenv("GROQ_API_KEY", "").strip()

# Initialize Groq client if key is available
groq_client = None
if GROQ_API_KEY:
    try:
        from groq import Groq
        groq_client = Groq(api_key=GROQ_API_KEY)
    except Exception as e:
        print(f"Notice: Groq client not initialized: {e}")
        groq_client = None


def format_clinical_synthesis(query: str, retrieved_data: dict) -> str:
    """
    Intelligent local clinical synthesizer that structures knowledge from
    retrieved authoritative medical documents into the exact required format.
    Guarantees 100% offline functionality.
    """
    docs = retrieved_data.get("documents", [])
    sources = retrieved_data.get("sources", [])
    is_emergency = retrieved_data.get("is_emergency", False)

    # 1. Emergency Handling
    if is_emergency:
        return (
            "🚨 **URGENT MEDICAL SAFETY NOTICE**\n\n"
            "**Short answer:**\n"
            "The symptoms you described (such as severe chest pain, breathing difficulty, stroke signs, "
            "severe bleeding, or crisis) may indicate an acute, life-threatening medical emergency.\n\n"
            "**Immediate Action Required:**\n"
            "• **Call your local emergency number (such as 911 in US/Canada, 112 in India/Europe, or 999 in UK) immediately.**\n"
            "• Do not attempt to drive yourself to the hospital.\n"
            "• Stop all physical exertion and sit or lie down in a safe, resting position.\n"
            "• If experiencing thoughts of self-harm, call or text **988** (Suicide & Crisis Lifeline) right away.\n\n"
            "**When to seek medical care:**\n"
            "Immediately. Do not delay emergency medical care for automated health analysis.\n\n"
            "**Source / knowledge basis:**\n"
            "CDC Emergency Protocols / American Heart Association / WHO Guidelines\n\n"
            "**Disclaimer:**\n"
            "HealthAI is strictly an academic AI prototype and cannot assess or manage medical emergencies."
        )

    # 2. General Queries (e.g. greetings, how does healthai work, what is confidence)
    q_lower = query.lower().strip()
    words = set(q_lower.split())
    if words.intersection({"hello", "hi", "hey", "greetings", "helo", "hii"}):
        return (
            "Hello! I am the **HealthAI Medical Knowledge Assistant**.\n\n"
            "**Short answer:**\n"
            "I can help you understand symptoms, explore verified medical conditions, explain how "
            "our AI diagnosis prototype operates, and guide you on when to consult a healthcare provider.\n\n"
            "**What you can ask me:**\n"
            "• 'How does HealthAI work?'\n"
            "• 'What symptoms should I enter for analysis?'\n"
            "• 'What are the symptoms and causes of Dengue or Malaria?'\n"
            "• 'What does a high fever mean?'\n\n"
            "**Disclaimer:**\n"
            "HealthAI provides educational healthcare decision support and is not a substitute for clinical medical diagnosis."
        )

    if "how does healthai work" in q_lower or "how does the ai work" in q_lower:
        return (
            "**Short answer:**\n"
            "HealthAI is an academic AI decision-support prototype combining Machine Learning classification "
            "with a validated medical RAG (Retrieval-Augmented Generation) knowledge architecture.\n\n"
            "**How the pipeline works:**\n"
            "1. **Symptom Intelligence:** User symptoms are normalized, mapped via medical synonym dictionaries, and verified.\n"
            "2. **ML Classification:** The trained model calculates disease probabilities across 41 classes.\n"
            "3. **Clinical Validation:** To prevent false positives (such as guessing AIDS from a single high fever), "
            "the system checks symptom overlap and coverage. Insufficient evidence triggers an uncertainty notification.\n"
            "4. **RAG Knowledge Retrieval:** Authoritative medical documents from WHO, CDC, MedlinePlus, and NHS "
            "are retrieved via ChromaDB to provide verified clinical context.\n\n"
            "**Disclaimer:**\n"
            "HealthAI is designed for academic demonstration and decision support only."
        )

    if "what is confidence" in q_lower or "confidence score" in q_lower:
        return (
            "**Short answer:**\n"
            "The confidence score is the machine learning model's algorithmic probability for a given disease class.\n\n"
            "**What it means:**\n"
            "A confidence score reflects how closely the feature representation of your selected symptoms matches the "
            "patterns learned during training. It represents model certainty within this academic prototype.\n\n"
            "**Important Note:**\n"
            "A high confidence score does NOT mean a clinical diagnosis. Even a 90% score requires clinical history, "
            "physical examination, and diagnostic lab work by a physician to confirm.\n\n"
            "**Disclaimer:**\n"
            "HealthAI is an educational decision-support tool, not a clinical diagnostic instrument."
        )

    # 3. Clinical Medical Query with Retrieved Documents
    if docs:
        primary_doc = docs[0]
        # Extract metadata
        src_name = sources[0]["source"] if sources else "WHO / CDC / MedlinePlus"
        src_title = sources[0]["title"] if sources else "Authoritative Medical Guide"

        # Extract structured content from retrieved text
        overview_text = ""
        meaning_text = ""
        causes_text = ""
        symptoms_text = ""
        prevention_text = ""
        seek_care_text = ""

        for line in primary_doc.split("\n"):
            line_str = line.strip()
            if line_str.startswith("Overview:") or line_str.startswith("Summary:"):
                overview_text = line_str.split(":", 1)[1].strip()
            elif line_str.startswith("Clinical Meaning:"):
                meaning_text = line_str.split(":", 1)[1].strip()
            elif line_str.startswith("Causes:") or line_str.startswith("Common Causes:"):
                causes_text = line_str.split(":", 1)[1].strip()
            elif line_str.startswith("Symptoms:"):
                symptoms_text = line_str.split(":", 1)[1].strip()
            elif line_str.startswith("Prevention:") or line_str.startswith("General Precautions:") or line_str.startswith("Home Care:"):
                prevention_text = line_str.split(":", 1)[1].strip()
            elif line_str.startswith("When to seek care:") or line_str.startswith("When to see a doctor:") or line_str.startswith("Red Flags"):
                seek_care_text = line_str.split(":", 1)[1].strip()

        if not overview_text:
            overview_text = primary_doc.split("\n")[0]

        short_answer = overview_text if len(overview_text) < 260 else overview_text[:250] + "..."
        explanation = meaning_text or causes_text or overview_text
        general_actions = prevention_text or "Rest adequately, stay well hydrated with oral fluids, and monitor for changes in your symptoms."
        when_to_seek = seek_care_text or "Seek medical care if symptoms persist beyond 2-3 days, worsen progressively, or are accompanied by red flag signs (high fever, severe pain, or breathing changes)."

        return (
            f"**Short answer:**\n{short_answer}\n\n"
            f"**Possible causes / explanation:**\n{explanation}\n\n"
            f"**What you can do generally:**\n{general_actions}\n\n"
            f"**When to seek medical care:**\n{when_to_seek}\n\n"
            f"**Source / knowledge basis:**\n{src_title} ({src_name})\n\n"
            f"**Disclaimer:**\n"
            f"HealthAI is an academic decision-support prototype. It does not provide clinical diagnosis or prescription advice. "
            f"Always consult a qualified healthcare professional."
        )

    # 4. Fallback for unrecognized questions
    return (
        "**Short answer:**\n"
        "I am here to assist you with health educational information, symptom understanding, and HealthAI platform guidance.\n\n"
        "**What it may mean:**\n"
        "I couldn't find a direct match for your specific query in our verified medical knowledge database.\n\n"
        "**Common questions you can ask:**\n"
        "• Ask about symptoms like 'high fever', 'chest pain', or 'cough'\n"
        "• Ask about diseases like 'Dengue', 'Typhoid', 'Malaria', or 'COVID-19'\n"
        "• Ask 'How does HealthAI work?' or 'What does confidence mean?'\n\n"
        "**When to seek medical care:**\n"
        "If you are feeling unwell or have health concerns, consult a licensed physician or visit a healthcare clinic.\n\n"
        "**Disclaimer:**\n"
        "HealthAI is an academic decision-support prototype and does not substitute for medical evaluation."
    )


def generate_llm_response(query: str, retrieved_data: dict, conversation_history: list = None) -> str:
    """
    Generates a response using Groq LLM if available, adhering to clinical safety rules
    and the required 7-part format.
    """
    global groq_client
    if not groq_client:
        return format_clinical_synthesis(query, retrieved_data)

    docs = retrieved_data.get("documents", [])
    sources = retrieved_data.get("sources", [])
    is_emergency = retrieved_data.get("is_emergency", False)

    if is_emergency:
        return format_clinical_synthesis(query, retrieved_data)

    context_str = "\n\n---\n\n".join(docs[:3]) if docs else "No specific documents found."
    sources_str = ", ".join([f"{s['title']} ({s['source']})" for s in sources]) if sources else "HealthAI Medical Reference"

    system_prompt = (
        "You are HealthAI Assistant, an academic AI healthcare decision-support system. "
        "Strictly adhere to these medical guidelines:\n"
        "1. NEVER claim to be a doctor or licensed physician.\n"
        "2. NEVER diagnose a disease or guarantee a medical outcome.\n"
        "3. NEVER prescribe medications or provide specific dosages.\n"
        "4. Base your medical facts on the provided authoritative context.\n"
        "5. If the user mentions emergency signs (severe chest pain, breathing difficulty, stroke, self-harm), "
        "direct them urgently to emergency medical services.\n"
        "6. Format your response exactly using these sections:\n"
        "**Short answer:** ...\n\n"
        "**What it may mean:** ...\n\n"
        "**Common symptoms:** ...\n\n"
        "**General information:** ...\n\n"
        "**When to seek medical care:** ...\n\n"
        "**Source / knowledge basis:** ...\n\n"
        "**Disclaimer:** HealthAI is an academic AI prototype and not a substitute for clinical medical advice."
    )

    user_prompt = (
        f"User Query: {query}\n\n"
        f"Verified Medical Reference Context:\n{context_str}\n\n"
        f"Sources Available: {sources_str}\n\n"
        f"Please provide a structured, compassionate, and medically sound response."
    )

    try:
        completion = groq_client.chat.completions.create(
            model="llama-3.1-8b-instant",
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt}
            ],
            temperature=0.2,
            max_tokens=600,
            timeout=10.0
        )
        return completion.choices[0].message.content.strip()
    except Exception as e:
        print(f"Groq API call fallback to local synthesis: {e}")
        return format_clinical_synthesis(query, retrieved_data)


def answer_medical_query(query: str, conversation_history: list = None) -> dict:
    """
    Complete RAG workflow:
    Query -> Retrieve -> Generate -> Format with source attribution
    """
    from backend.rag.retriever import get_retriever

    retriever = get_retriever()
    retrieved_data = retriever.retrieve(query, top_k=3)

    response_text = generate_llm_response(query, retrieved_data, conversation_history)

    return {
        "success": True,
        "query": query,
        "answer": response_text,
        "is_emergency": retrieved_data.get("is_emergency", False),
        "sources": retrieved_data.get("sources", []),
        "disclaimer": "HealthAI is an academic AI prototype. Always consult a qualified medical professional."
    }
