"""
Flask REST API for SmartPharma RAG backend.
Main entry point that orchestrates pre-processing, retrieval, and LLM generation.
"""

import time
import json
from flask import Flask, request, jsonify, make_response

from config import (
    TOP_K, OLLAMA_MODEL,
    FLASK_HOST, FLASK_PORT, FLASK_DEBUG,
    ALLOWED_SOURCES
)
from vector_store import build_or_load_store
from prompt_builder import make_prompt, ensure_verification_line, fix_references, normalize_frequency_to_hours
from llm_client import call_ollama
from drug_database import (
    resolve_drug_name, get_drug_class, get_drug_info,
    is_supportive_care, check_ingredient_duplication,
    check_class_overlap, check_max_dose_safety, DrugClass
)

# Initialize CORS if available
try:
    from flask_cors import CORS
    _HAS_CORS = True
except ImportError:
    _HAS_CORS = False

from reranker import hybrid_rerank

# =========================
# Initialize Flask app
# =========================
app = Flask(__name__)

if _HAS_CORS:
    CORS(app, resources={r"/*": {"origins": "*"}})


@app.after_request
def add_cors_headers(resp):
    resp.headers["Access-Control-Allow-Origin"] = "*"
    resp.headers["Access-Control-Allow-Headers"] = "Content-Type, Authorization"
    resp.headers["Access-Control-Allow-Methods"] = "GET, POST, OPTIONS"
    return resp


# =========================
# Load vector store
# =========================
print("Initializing vector store...")
STORE = build_or_load_store()
print(f"Vector store ready with {len(STORE.texts)} documents")


# =========================
# Routes
# =========================
@app.route("/health", methods=["GET"])
def health():
    return jsonify({
        "status": "ok",
        "docs": len(STORE.texts),
        "model": OLLAMA_MODEL
    })


@app.route("/ask", methods=["POST", "OPTIONS"])
def ask():
    """
    Main RAG endpoint with full pre-processing pipeline.
    Flow:
      1. Parse input
      2. Pre-process medicines (spell check, brand resolution, class tagging)
      3. Run safety checks (duplication, max dose)
      4. Retrieve guideline chunks
      5. Build prompt with all pre-computed verdicts
      6. Call LLM
      7. Post-process and return
    """
    if request.method == "OPTIONS":
        resp = make_response("", 200)
        req_headers = request.headers.get("Access-Control-Request-Headers", "")
        resp.headers["Access-Control-Allow-Origin"] = "*"
        resp.headers["Access-Control-Allow-Methods"] = "GET, POST, OPTIONS"
        resp.headers["Access-Control-Allow-Headers"] = (
            req_headers if req_headers else "Content-Type, Authorization"
        )
        return resp

    t0 = time.time()

    data = request.get_json(force=True, silent=True) or {}

    # Debug logging
    with open('received_data.json', 'w') as json_file:
        json.dump(data, json_file, indent=2)

    print("\n" + "="*60)
    print("DEBUG: Received data from Flutter")
    print("="*60)
    print(json.dumps(data, indent=2))

    question = (data.get("question") or "").strip()
    if not question:
        return jsonify({"error": "Missing 'question'"}), 400

    k = int(data.get("k", TOP_K))
    age_raw = data.get("age", None)
    try:
        age = int(age_raw) if age_raw else None
    except (ValueError, TypeError):
        age = None

    patient_data = data.get("patient", {})
    labs_data = data.get("labs", {})
    vitals_data = data.get("vitals", {})
    diagnosis = (data.get("diagnosis") or "").strip()
    medicines_raw = data.get("prescribed_medicines", [])

    if age and age < 18:
        print("[WARN] Paediatric patient — only adult guidelines available")

    allowed = ALLOWED_SOURCES

    # =========================================================
    # PHASE 1: PRE-PROCESSING LAYER
    # Spell check, brand-to-generic, class tagging
    # =========================================================
    medicines = []
    preprocessing_alerts = []

    for med in medicines_raw:
        if not med:
            continue

        original_name = med.get("name", "").strip()
        if not original_name:
            continue

        # Resolve drug name (spell check + brand-to-generic)
        generic_name, original, was_corrected = resolve_drug_name(original_name)

        if was_corrected:
            print(f"DEBUG: Drug name corrected: '{original_name}' → '{generic_name}'")
            preprocessing_alerts.append({
                "type": "SPELL_CORRECTION",
                "severity": "INFO",
                "message": (
                    f"Drug name '{original_name}' was auto-corrected to "
                    f"'{generic_name}'. Please verify this is correct."
                )
            })

        # Build enriched medicine dict
        enriched = {
            "name": generic_name,
            "generic_name": generic_name,
            "original_name": original_name,
            "was_corrected": was_corrected,
            "dose": med.get("dose", ""),
            "unit": med.get("unit", "mg"),
            "frequency": med.get("frequency", ""),
            "route": med.get("route", ""),
            "drug_class": get_drug_class(generic_name),
        }
        medicines.append(enriched)

    print(f"\nDEBUG: Processed {len(medicines)} medicines:")
    for m in medicines:
        print(f"  {m['original_name']} → {m['generic_name']} [{m['drug_class']}]"
              f" (corrected={m['was_corrected']})")

    # =========================================================
    # PHASE 2: DETERMINISTIC SAFETY CHECKS
    # Duplication, max dose limits
    # =========================================================

    # Check ingredient duplication (CRITICAL — same active ingredient)
    duplication_alerts = check_ingredient_duplication(medicines)
    preprocessing_alerts.extend(duplication_alerts)
    if duplication_alerts:
        print(f"DEBUG: DUPLICATION DETECTED: {duplication_alerts}")

    # Check same-class redundancy (WARNING — same antibiotic class)
    class_alerts = check_class_overlap(medicines)
    preprocessing_alerts.extend(class_alerts)
    if class_alerts:
        print(f"DEBUG: CLASS OVERLAP DETECTED: {class_alerts}")

    # Check max dose safety for each drug
    for med in medicines:
        dose_str = med.get("dose", "")
        unit = med.get("unit", "mg")
        frequency = med.get("frequency", "")

        try:
            dose_val = float(dose_str)
            if unit.lower() == 'g':
                dose_val = dose_val * 1000
        except (ValueError, TypeError):
            continue

        freq_hours = normalize_frequency_to_hours(frequency) if frequency else None
        dose_alert = check_max_dose_safety(med["generic_name"], dose_val, freq_hours)
        if dose_alert:
            preprocessing_alerts.append(dose_alert)
            print(f"DEBUG: DOSE SAFETY ALERT: {dose_alert['message']}")

    if preprocessing_alerts:
        print(f"\nDEBUG: Total preprocessing alerts: {len(preprocessing_alerts)}")
        for alert in preprocessing_alerts:
            print(f"  [{alert['severity']}] {alert['message']}")

    # =========================================================
    # PHASE 3: RETRIEVAL
    # Separate antimicrobial retrieval from anticoagulant drugs
    # =========================================================
    # Only use antimicrobial drug names in rerank query
    antimicrobial_names = [
        m["generic_name"] for m in medicines
        if m["drug_class"] == DrugClass.ANTIBIOTIC
    ]
    non_antimicrobial_names = [
        m["generic_name"] for m in medicines
        if m["drug_class"] != DrugClass.ANTIBIOTIC
    ]

    if non_antimicrobial_names:
        print(f"DEBUG: Non-antimicrobial drugs excluded from rerank: {non_antimicrobial_names}")

    retrieval_query = diagnosis
    print(f"DEBUG: Retrieval query: {retrieval_query}")

    try:
        # Retrieve documents for the DIAGNOSIS
        retrieved_all = STORE.search(retrieval_query, max(k * 3, k + 5))
        retrieved = [
            item for item in retrieved_all
            if item.get("meta", {}).get("source") in allowed
        ]

        if not retrieved:
            retrieved = retrieved_all

        # Rerank with only antimicrobial names
        rerank_query = f"{diagnosis} {' '.join(antimicrobial_names)} antimicrobial treatment"
        retrieved = hybrid_rerank(rerank_query, retrieved, top_k=k)

        print(f"DEBUG: Retrieved {len(retrieved)} documents for diagnosis")

        # =========================================================
        # PHASE 3b: PER-DRUG REVERSE LOOKUP
        # For each antibiotic, search guidelines BY DRUG NAME to find
        # what diseases/conditions that drug is actually indicated for.
        # This enables the system to say "Daptomycin is indicated for
        # MRSA bacteremia and skin infections, NOT for pneumonia."
        # =========================================================
        per_drug_results = {}
        for med in medicines:
            drug_name = med["generic_name"]
            drug_class = med.get("drug_class", get_drug_class(drug_name))

            # Check if drug appears in the diagnosis-specific retrieved chunks
            found_in_diagnosis_chunks = any(
                drug_name.lower() in item["text"].lower()
                for item in retrieved
            )

            # --- Reverse lookup: search guidelines for the DRUG NAME ---
            # This finds which diseases/chapters mention this drug
            drug_query = f"{drug_name}"
            drug_results_raw = STORE.search(drug_query, k=10)
            drug_results = [
                item for item in drug_results_raw
                if item.get("meta", {}).get("source") in allowed
            ]

            # Extract the disease/chapter context from chunks where drug IS mentioned
            indicated_contexts = []
            indicated_chunks = []
            for item in drug_results:
                if drug_name.lower() in item["text"].lower():
                    meta = item.get("meta", {})
                    file_path = meta.get("file_path", "")
                    source_label = meta.get("source", "")
                    page = meta.get("page", "")

                    # Extract chapter/disease from filename
                    import os
                    basename = os.path.basename(file_path) if file_path else ""
                    # Clean up filename to get chapter name
                    chapter_name = basename
                    for ext in ('.pdf', '.PDF', '.txt', '.docx'):
                        if chapter_name.endswith(ext):
                            chapter_name = chapter_name[:-len(ext)]

                    context_entry = {
                        "chapter": chapter_name,
                        "source": source_label,
                        "page": page,
                        "snippet": item["text"][:300],
                    }

                    # Avoid duplicate chapters
                    if chapter_name not in [c["chapter"] for c in indicated_contexts]:
                        indicated_contexts.append(context_entry)
                    indicated_chunks.append(item)

            # Check if any of the indicated chapters match the current diagnosis
            # (i.e., the drug IS in the guidelines but for a DIFFERENT disease)
            diagnosis_lower = diagnosis.lower()
            matches_current_diagnosis = found_in_diagnosis_chunks

            per_drug_results[drug_name] = {
                "found_in_diagnosis_chunks": found_in_diagnosis_chunks,
                "matches_current_diagnosis": matches_current_diagnosis,
                "indicated_contexts": indicated_contexts,
                "indicated_chunks": indicated_chunks,
                "results": drug_results,
            }

            print(f"DEBUG: Drug '{drug_name}' — "
                  f"in_diagnosis_chunks={found_in_diagnosis_chunks}, "
                  f"indicated_chapters={[c['chapter'] for c in indicated_contexts]}")

        # =========================================================
        # PHASE 4: BUILD PROMPT & CALL LLM
        # =========================================================
        prompt = make_prompt(
            question=question,
            retrieved=retrieved,
            patient=patient_data,
            labs=labs_data,
            vitals=vitals_data,
            diagnosis=diagnosis,
            medicines=medicines,
            per_drug_results=per_drug_results,
            preprocessing_alerts=preprocessing_alerts
        )

        print(f"DEBUG: Prompt length: {len(prompt)} chars")

        answer = call_ollama(prompt)

        print(f"\nDEBUG: Raw LLM response (length {len(answer)} chars):")
        print(f"'{answer[:500]}'...")
        print("="*60)

        answer = ensure_verification_line(answer)

        # Replace LLM-generated placeholder references with real guideline citations
        answer = fix_references(answer, retrieved)

        elapsed = round(time.time() - t0, 3)

        return jsonify({
            "question": question,
            "answer": answer,
            "retrieved": retrieved,
            "preprocessing_alerts": preprocessing_alerts,
            "elapsed_s": elapsed
        })

    except Exception as e:
        elapsed = round(time.time() - t0, 3)
        print(f"DEBUG: ERROR - {e}")
        import traceback
        traceback.print_exc()
        return jsonify({
            "error": f"Backend failed: {e}",
            "elapsed_s": elapsed
        }), 500


# =========================
# Main entry point
# =========================
if __name__ == "__main__":
    app.run(host=FLASK_HOST, port=FLASK_PORT, debug=FLASK_DEBUG)