/**
 * HealthAI - Frontend Client Script
 * Academic AI Healthcare Decision-Support Prototype
 */

const API_URL = "http://127.0.0.1:5000";

let selectedSymptoms = [];
let supportedSymptoms = [];
let chatHistory = [];
let currentPredictedDisease = "";

// Fallback symptom list in case API is temporarily unavailable on load
const fallbackSymptoms = [
    "itching", "skin_rash", "nodal_skin_eruptions", "continuous_sneezing", "shivering",
    "chills", "joint_pain", "stomach_pain", "acidity", "ulcers_on_tongue", "muscle_wasting",
    "vomiting", "burning_micturition", "spotting__urination", "fatigue", "weight_gain",
    "anxiety", "cold_hands_and_feets", "mood_swings", "weight_loss", "restlessness",
    "lethargy", "patches_in_throat", "irregular_sugar_level", "cough", "high_fever",
    "breathlessness", "sweating", "dehydration", "indigestion", "headache", "yellowish_skin",
    "dark_urine", "nausea", "loss_of_appetite", "pain_behind_the_eyes", "back_pain",
    "constipation", "abdominal_pain", "diarrhoea", "mild_fever", "yellow_urine",
    "yellowing_of_eyes", "acute_liver_failure", "fluid_overload", "swelling_of_stomach",
    "swelled_lymph_nodes", "malaise", "blurred_and_distorted_vision", "phlegm",
    "throat_irritation", "redness_of_eyes", "sinus_pressure", "runny_nose", "congestion",
    "chest_pain", "weakness_in_limbs", "fast_heart_rate", "pain_during_bowel_movements",
    "pain_in_anal_region", "bloody_stool", "irritation_in_anus", "neck_pain", "dizziness",
    "cramps", "bruising", "obesity", "swollen_legs", "swollen_blood_vessels", "puffy_face_and_eyes",
    "enlarged_thyroid", "brittle_nails", "swollen_extremeties", "excessive_hunger",
    "extra_marital_contacts", "drying_and_tingling_lips", "slurred_speech", "knee_pain",
    "hip_joint_pain", "muscle_weakness", "stiff_neck", "swelling_joints", "movement_stiffness",
    "spinning_movements", "loss_of_balance", "unsteadiness", "weakness_of_one_body_side",
    "loss_of_smell", "bladder_discomfort", "foul_smell_of_urine", "continuous_feel_of_urine",
    "passage_of_gases", "internal_itching", "toxic_look_(typhos)", "depression", "irritability",
    "muscle_pain", "altered_sensorium", "red_spots_over_body", "belly_pain", "abnormal_menstruation",
    "dischromic__patches", "watering_from_eyes", "increased_appetite", "polyuria", "family_history",
    "mucoid_sputum", "rusty_sputum", "lack_of_concentration", "visual_disturbances",
    "receiving_blood_transfusion", "receiving_unsterile_injections", "coma", "stomach_bleeding",
    "distention_of_abdomen", "history_of_alcohol_consumption", "blood_in_sputum",
    "prominent_veins_on_calf", "palpitations", "painful_walking", "pus_filled_pimples",
    "blackheads", "scurring", "skin_peeling", "silver_like_dusting", "small_dents_in_nails",
    "inflammatory_nails", "blister", "red_sore_around_nose", "yellow_crust_ooze"
];

// ==========================================================
// INITIALIZATION
// ==========================================================

document.addEventListener("DOMContentLoaded", () => {
    fetchSymptomDirectory();
    renderSelectedSymptoms();

    const input = document.getElementById("symptomInput");
    if (input) {
        input.addEventListener("input", handleSymptomSearch);
        input.addEventListener("keydown", (e) => {
            if (e.key === "Enter") {
                e.preventDefault();
                addSymptomFromInput();
            }
        });
    }

    const nlpInput = document.getElementById("nlpInput");
    if (nlpInput) {
        nlpInput.addEventListener("keydown", (e) => {
            if (e.key === "Enter" && (e.ctrlKey || !e.shiftKey)) {
                e.preventDefault();
                extractFromNaturalLanguage();
            }
        });
    }

    // Close suggestions dropdown when clicking outside
    document.addEventListener("click", (e) => {
        const wrapper = document.querySelector(".search-wrapper");
        if (wrapper && !wrapper.contains(e.target)) {
            const suggestions = document.getElementById("suggestions");
            if (suggestions) suggestions.innerHTML = "";
        }
    });

    console.log("HealthAI Decision-Support System initialized.");
});

// ==========================================================
// SYMPTOM DIRECTORY & SEARCH
// ==========================================================

async function fetchSymptomDirectory() {
    try {
        const response = await fetch(`${API_URL}/api/symptoms`);
        if (response.ok) {
            const data = await response.json();
            if (data.success && data.symptoms) {
                supportedSymptoms = data.symptoms.map(s => s.name || s.key);
                return;
            }
        }
    } catch (e) {
        console.warn("Could not fetch remote symptom directory, using fallback list.");
    }

    supportedSymptoms = fallbackSymptoms.map(s =>
        s.replace(/__/g, " ").replace(/_/g, " ").replace(/\b\w/g, l => l.toUpperCase())
    );
}

function normalizeCompare(s) {
    return s.trim().toLowerCase().replace(/[\s-_]+/g, "");
}

function handleSymptomSearch() {
    const input = document.getElementById("symptomInput");
    const query = input.value.trim().toLowerCase();
    const container = document.getElementById("suggestions");
    container.innerHTML = "";

    if (!query || query.length < 1) {
        return;
    }

    const matches = supportedSymptoms
        .filter(sym => sym.toLowerCase().includes(query))
        .filter(sym => !selectedSymptoms.some(sel => normalizeCompare(sel) === normalizeCompare(sym)))
        .slice(0, 7);

    matches.forEach(symptom => {
        const item = document.createElement("div");
        item.className = "suggestion-item";
        
        // Highlight matching substring
        const regex = new RegExp(`(${query})`, "gi");
        const highlighted = symptom.replace(regex, "<strong>$1</strong>");

        item.innerHTML = `
            <span>${highlighted}</span>
            <span class="suggestion-add-tag">+ Add</span>
        `;

        item.onclick = () => {
            addSymptom(symptom);
            input.focus();
        };

        container.appendChild(item);
    });
}

function addSymptom(symptom) {
    if (!symptom || !symptom.trim()) return;
    const clean = symptom.trim();

    const alreadySelected = selectedSymptoms.some(
        item => normalizeCompare(item) === normalizeCompare(clean)
    );

    if (alreadySelected) {
        return;
    }

    selectedSymptoms.push(clean);

    const input = document.getElementById("symptomInput");
    if (input) input.value = "";

    const suggestions = document.getElementById("suggestions");
    if (suggestions) suggestions.innerHTML = "";

    renderSelectedSymptoms();
}

function addSymptomFromInput() {
    const input = document.getElementById("symptomInput");
    if (input && input.value.trim()) {
        addSymptom(input.value.trim());
    }
}

function removeSymptom(index) {
    selectedSymptoms.splice(index, 1);
    renderSelectedSymptoms();
}

function clearAllSymptoms() {
    selectedSymptoms = [];
    renderSelectedSymptoms();
}

function renderSelectedSymptoms() {
    const container = document.getElementById("selectedSymptoms");
    const countSpan = document.getElementById("symptomCount");
    const clearBtn = document.getElementById("clearBtn");

    if (countSpan) countSpan.textContent = selectedSymptoms.length;
    if (clearBtn) clearBtn.style.display = selectedSymptoms.length > 0 ? "inline-block" : "none";

    container.innerHTML = "";

    if (selectedSymptoms.length === 0) {
        container.innerHTML = `
            <div class="empty-state">
                <span class="empty-icon">🩺</span>
                <p>No symptoms selected yet. Search above or select common symptoms.</p>
            </div>
        `;
        return;
    }

    selectedSymptoms.forEach((symptom, index) => {
        const tag = document.createElement("div");
        tag.className = "symptom-tag";
        tag.innerHTML = `
            <span>${symptom}</span>
            <button type="button" onclick="removeSymptom(${index})" title="Remove symptom" aria-label="Remove ${symptom}">×</button>
        `;
        container.appendChild(tag);
    });
}

function scrollToSymptoms() {
    const el = document.getElementById("symptoms");
    if (el) el.scrollIntoView({ behavior: "smooth" });
}

// ==========================================================
// NATURAL LANGUAGE SYMPTOM EXTRACTION
// ==========================================================

async function extractFromNaturalLanguage() {
    const input = document.getElementById("nlpInput");
    if (!input) return;
    const text = input.value.trim();
    if (!text) {
        alert("Please describe your symptoms in plain English first (e.g. 'I have a fever, cough and severe headache').");
        input.focus();
        return;
    }

    const btn = document.querySelector(".nlp-extract-btn");
    const originalContent = btn ? btn.innerHTML : "";
    if (btn) {
        btn.disabled = true;
        btn.innerHTML = "<span>⏳ Extracting...</span>";
    }

    try {
        const response = await fetch(`${API_URL}/api/extract-symptoms`, {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify({ text: text })
        });

        const data = await response.json();
        if (!response.ok || !data.success) {
            throw new Error(data.error || "Failed to extract symptoms from text.");
        }

        const extracted = data.extracted_symptoms || [];
        if (extracted.length === 0) {
            alert(
                "No recognizable medical symptoms were identified in your text.\n\n" +
                "Try mentioning specific terms such as fever, headache, cough, fatigue, joint pain, or pick from common symptoms below."
            );
        } else {
            let addedCount = 0;
            extracted.forEach(sym => {
                const clean = sym.replace(/__/g, " ").replace(/_/g, " ").replace(/\b\w/g, l => l.toUpperCase());
                const alreadySelected = selectedSymptoms.some(
                    item => normalizeCompare(item) === normalizeCompare(clean)
                );
                if (!alreadySelected) {
                    addSymptom(clean);
                    addedCount++;
                }
            });

            const selContainer = document.getElementById("selectedSymptoms");
            if (selContainer) selContainer.scrollIntoView({ behavior: "smooth", block: "nearest" });
        }
    } catch (err) {
        console.error("NLP extraction error:", err);
        alert(`Error extracting symptoms: ${err.message}`);
    } finally {
        if (btn) {
            btn.disabled = false;
            btn.innerHTML = originalContent;
        }
    }
}

// ==========================================================
// PREDICTION & CLINICAL ANALYSIS
// ==========================================================

async function analyzeSymptoms() {
    if (selectedSymptoms.length === 0) {
        alert("Please select at least one symptom before running the analysis.");
        document.getElementById("symptomInput").focus();
        return;
    }

    const loading = document.getElementById("loading");
    const resultCard = document.getElementById("resultCard");
    const analyzeBtn = document.getElementById("analyzeBtn");
    const analyzeBtnText = document.getElementById("analyzeBtnText");
    const analyzeSpinner = document.getElementById("analyzeSpinner");

    loading.classList.remove("hidden");
    resultCard.classList.add("hidden");

    analyzeBtn.disabled = true;
    if (analyzeBtnText) analyzeBtnText.textContent = "Analyzing Clinical Evidence...";
    if (analyzeSpinner) analyzeSpinner.classList.remove("hidden");

    document.getElementById("result").scrollIntoView({ behavior: "smooth" });

    try {
        const response = await fetch(`${API_URL}/api/predict`, {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify({ symptoms: selectedSymptoms })
        });

        const data = await response.json();

        if (!response.ok || !data.success) {
            throw new Error(data.error || data.message || "Failed to analyze symptoms.");
        }

        displayPrediction(data);

    } catch (error) {
        console.error("Prediction error:", error);
        alert(
            `Unable to complete clinical analysis:\n\n${error.message}\n\nPlease verify that the HealthAI Flask server is running at ${API_URL}.`
        );
    } finally {
        loading.classList.add("hidden");
        analyzeBtn.disabled = false;
        if (analyzeBtnText) analyzeBtnText.textContent = "Run Clinical AI Analysis";
        if (analyzeSpinner) analyzeSpinner.classList.add("hidden");
    }
}

function displayPrediction(data) {
    const resultCard = document.getElementById("resultCard");
    resultCard.classList.remove("hidden");

    currentPredictedDisease = data.predicted_disease || "General Assessment";

    // 1. Disease Title & Uncertainty Flagging
    const diseaseNameEl = document.getElementById("diseaseName");
    diseaseNameEl.textContent = data.predicted_disease || "Inconclusive";

    const uncertaintyBanner = document.getElementById("uncertaintyBanner");
    const uncertaintyText = document.getElementById("uncertaintyText");
    const confidencePill = document.getElementById("confidencePill");
    const uncertaintyPill = document.getElementById("uncertaintyPill");
    const confidenceFill = document.getElementById("confidenceFill");

    if (data.is_uncertain) {
        uncertaintyBanner.classList.remove("hidden");
        uncertaintyText.textContent = data.uncertainty_reason || data.message ||
            "The available symptoms are insufficient to reliably determine a single disease. Additional symptoms are required.";

        confidencePill.className = "confidence-pill low";
        confidencePill.textContent = data.confidence_level || "Low (Uncertain)";

        uncertaintyPill.classList.remove("hidden");
        confidenceFill.className = "confidence-fill low";
    } else {
        uncertaintyBanner.classList.add("hidden");

        confidencePill.className = "confidence-pill";
        confidencePill.textContent = (data.confidence_level || "Moderate") + " Evidence";

        uncertaintyPill.classList.add("hidden");
        confidenceFill.className = "confidence-fill";
    }

    // 2. Confidence Score Gauge
    const confidenceScore = Number(data.confidence || 0);
    document.getElementById("confidenceScore").textContent = `${confidenceScore.toFixed(2)}%`;

    setTimeout(() => {
        confidenceFill.style.width = `${Math.min(confidenceScore, 100)}%`;
    }, 100);

    // 3. Unknown Symptoms Notice
    const unknownBanner = document.getElementById("unknownBanner");
    const unknownList = document.getElementById("unknownList");
    if (data.unknown_symptoms && data.unknown_symptoms.length > 0) {
        unknownBanner.classList.remove("hidden");
        unknownList.textContent = data.unknown_symptoms.join(", ");
    } else {
        unknownBanner.classList.add("hidden");
    }

    // 4. Clinical Description
    document.getElementById("diseaseDescription").textContent =
        data.description || "No description currently available.";

    // 5. Precautions List
    const precautionsList = document.getElementById("precautionsList");
    precautionsList.innerHTML = "";
    if (data.precautions && data.precautions.length > 0) {
        data.precautions.forEach(p => {
            const li = document.createElement("li");
            li.textContent = p;
            precautionsList.appendChild(li);
        });
    } else {
        precautionsList.innerHTML = "<li>Consult a qualified healthcare provider for guidance.</li>";
    }

    // 6. Matched Symptoms Chips
    const matchedContainer = document.getElementById("matchedSymptoms");
    matchedContainer.innerHTML = "";
    const matchedList = data.supporting_symptoms && data.supporting_symptoms.length > 0
        ? data.supporting_symptoms
        : data.matched_symptoms || [];

    if (matchedList.length > 0) {
        matchedList.forEach(s => {
            const chip = document.createElement("span");
            chip.className = "chip matched";
            chip.textContent = s.replace(/__/g, " ").replace(/_/g, " ");
            matchedContainer.appendChild(chip);
        });
    } else {
        matchedContainer.innerHTML = "<span class='chip'>None matched</span>";
    }

    // 7. Clarifying / Missing Key Symptoms Box
    const clarifyingBox = document.getElementById("clarifyingBox");
    const missingContainer = document.getElementById("missingKeySymptoms");
    missingContainer.innerHTML = "";

    const clarifyingSymptoms = data.suggested_clarifying_symptoms && data.suggested_clarifying_symptoms.length > 0
        ? data.suggested_clarifying_symptoms
        : data.missing_key_symptoms || [];

    if (clarifyingSymptoms.length > 0) {
        clarifyingBox.classList.remove("hidden");
        clarifyingSymptoms.forEach(s => {
            const chip = document.createElement("button");
            chip.type = "button";
            chip.className = "chip clarifying";
            chip.title = `Click to add ${s} and refine analysis`;
            chip.innerHTML = `+ ${s}`;
            chip.onclick = () => {
                addSymptom(s);
                scrollToSymptoms();
            };
            missingContainer.appendChild(chip);
        });
    } else {
        clarifyingBox.classList.add("hidden");
    }

    // 8. Differential Clinical Questions
    const diffBox = document.getElementById("differentialQuestionsBox");
    const diffList = document.getElementById("differentialQuestionsList");
    if (diffBox && diffList) {
        diffList.innerHTML = "";
        const diffQuestions = data.differential_questions || [];
        if (diffQuestions.length > 0) {
            diffQuestions.forEach(q => {
                const li = document.createElement("li");
                li.textContent = q;
                diffList.appendChild(li);
            });
            diffBox.classList.remove("hidden");
        } else {
            diffBox.classList.add("hidden");
        }
    }

    // 9. Alternative Differential Candidates
    const topPredictionsContainer = document.getElementById("topPredictions");
    topPredictionsContainer.innerHTML = "";
    if (data.top_predictions && data.top_predictions.length > 0) {
        data.top_predictions.forEach(cand => {
            const item = document.createElement("div");
            item.className = "alt-item";
            item.innerHTML = `
                <span class="alt-name">${cand.disease}</span>
                <span class="alt-prob">${Number(cand.probability).toFixed(2)}%</span>
            `;
            topPredictionsContainer.appendChild(item);
        });
    } else {
        topPredictionsContainer.innerHTML = "<p class='alt-subtitle'>No distinct alternative predictions calculated.</p>";
    }

    // 9. Disclaimer
    if (data.disclaimer) {
        document.getElementById("disclaimerNotice").textContent = data.disclaimer;
    }

    document.getElementById("result").scrollIntoView({ behavior: "smooth" });
}

// ==========================================================
// RAG MEDICAL CHATBOT
// ==========================================================

function toggleChat() {
    const chatWindow = document.getElementById("chatWindow");
    chatWindow.classList.toggle("hidden");

    if (!chatWindow.classList.contains("hidden")) {
        const input = document.getElementById("chatInput");
        if (input) {
            setTimeout(() => input.focus(), 150);
        }
    }
}

function handleChatKey(event) {
    if (event.key === "Enter" && !event.shiftKey) {
        event.preventDefault();
        sendChatMessage();
    }
}

function sendQuickPrompt(promptText) {
    const input = document.getElementById("chatInput");
    if (input) {
        input.value = promptText;
        sendChatMessage();
    }
}

function askChatbotAboutResult() {
    toggleChat();
    const query = currentPredictedDisease && !currentPredictedDisease.includes("Inconclusive")
        ? `What are the causes, common symptoms, and medical precautions for ${currentPredictedDisease}?`
        : `What does a high fever mean, and what other symptoms should I check for?`;
    sendQuickPrompt(query);
}

function parseMarkdown(text) {
    if (!text) return "";
    let formatted = text
        .replace(/&/g, "&amp;")
        .replace(/</g, "&lt;")
        .replace(/>/g, "&gt;");

    // Bold
    formatted = formatted.replace(/\*\*(.*?)\*\*/g, "<strong>$1</strong>");

    // Bullet points (lines starting with • or - or *)
    formatted = formatted.replace(/^[•\-\*]\s*(.*)$/gm, "<li>$1</li>");
    formatted = formatted.replace(/(<li>.*<\/li>)/s, "<ul>$1</ul>");

    // Double line breaks to paragraphs
    formatted = formatted.split("\n\n").map(p => {
        if (p.startsWith("<ul>") || p.startsWith("<li>") || p.startsWith("<div")) {
            return p;
        }
        return `<p>${p.replace(/\n/g, "<br>")}</p>`;
    }).join("");

    return formatted;
}

function addChatMessage(content, sender = "bot", sources = [], isEmergency = false) {
    const container = document.getElementById("chatMessages");
    const msgDiv = document.createElement("div");
    msgDiv.className = `message ${sender}-message ${isEmergency ? "emergency-msg" : ""}`;

    const timeStr = new Date().toLocaleTimeString([], { hour: '2-digit', minute: '2-digit' });

    let avatarHtml = "";
    if (sender === "bot") {
        avatarHtml = `
            <div class="msg-avatar">
                <img src="assets/healthai-logo.svg" alt="HealthAI" width="24" height="24">
            </div>
        `;
    }

    let sourcesHtml = "";
    if (sources && sources.length > 0) {
        sourcesHtml = `
            <div class="chat-sources-accordion">
                <span class="sources-label">Verified Medical References:</span>
                <div class="sources-pills-list">
                    ${sources.map(s => `
                        <a href="${s.url || '#'}" target="_blank" rel="noopener noreferrer" class="source-pill-link" title="${s.title}">
                            <span>📚</span>
                            <span>${s.source || 'Reference'}</span>
                        </a>
                    `).join("")}
                </div>
            </div>
        `;
    }

    msgDiv.innerHTML = `
        ${avatarHtml}
        <div class="msg-bubble">
            <div class="msg-text">
                ${parseMarkdown(content)}
            </div>
            ${sourcesHtml}
            <div class="msg-meta">
                <span class="msg-time">${timeStr}</span>
            </div>
        </div>
    `;

    container.appendChild(msgDiv);
    container.scrollTop = container.scrollHeight;
}

async function sendChatMessage() {
    const input = document.getElementById("chatInput");
    const sendBtn = document.getElementById("chatSendBtn");
    const typing = document.getElementById("chatTyping");
    const message = input.value.trim();

    if (!message) return;

    // Add user message
    addChatMessage(message, "user");
    chatHistory.push({ role: "user", content: message });

    input.value = "";
    input.style.height = "auto";

    // Disable input while generating
    input.disabled = true;
    sendBtn.disabled = true;
    typing.classList.remove("hidden");

    const container = document.getElementById("chatMessages");
    container.scrollTop = container.scrollHeight;

    try {
        const response = await fetch(`${API_URL}/api/chat`, {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify({
                message: message,
                history: chatHistory.slice(-6)
            })
        });

        const data = await response.json();

        if (!response.ok || !data.success) {
            throw new Error(data.error || "Medical query processing failed.");
        }

        const botReply = data.message || data.answer || "I received your question.";
        const sources = data.sources || [];
        const isEmergency = data.is_emergency || false;

        addChatMessage(botReply, "bot", sources, isEmergency);
        chatHistory.push({ role: "assistant", content: botReply });

    } catch (error) {
        console.error("Chat error:", error);
        addChatMessage(
            "⚠️ Unable to reach the HealthAI medical knowledge server. Please verify that the Flask backend is running on port 5000.",
            "bot"
        );
    } finally {
        typing.classList.add("hidden");
        input.disabled = false;
        sendBtn.disabled = false;
        input.focus();
    }
}
