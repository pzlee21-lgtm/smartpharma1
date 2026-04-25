"""
Prompt building and text normalization for SmartPharma RAG.
Handles context assembly and response post-processing.
"""
import re
import os
from typing import List, Dict, Any, Optional, Tuple
from config import SYSTEM_PRIMER
from drug_database import (
    DrugClass, SUPPORTIVE_CARE_CLASSES,
    get_drug_class, get_drug_subclass, get_ingredients,
    is_supportive_care, check_ingredient_duplication,
    check_max_dose_safety, get_drug_info,
    DRUG_DB,
)


# =========================
# Anticoagulant indications (for context-aware relevance)
# =========================
ANTICOAGULANT_INDICATIONS = {
    "dvt", "deep vein thrombosis", "pe", "pulmonary embolism",
    "vte", "venous thromboembolism", "atrial fibrillation", "af",
    "stroke prevention", "mechanical heart valve", "prosthetic valve",
    "thromboprophylaxis", "thrombosis", "embolism",
    "left ventricular thrombus", "lvt", "acs", "acute coronary syndrome",
    "nstemi", "stemi", "myocardial infarction"
}


# =========================
# Frequency normalization  -  comprehensive
# =========================
FREQUENCY_TO_HOURS = {
    "once a day": 24, "once daily": 24, "every 24 hours": 24,
    "every 24 hrs": 24, "every 24h": 24, "24 hourly": 24,
    "q24h": 24, "q24": 24, "od": 24, "qd": 24,
    "daily": 24, "once per day": 24,
    "twice a day": 12, "twice daily": 12, "every 12 hours": 12,
    "every 12 hrs": 12, "every 12h": 12, "12 hourly": 12,
    "q12h": 12, "q12": 12, "bd": 12, "bid": 12, "b.d.": 12, "b.i.d.": 12,
    "three times a day": 8, "three times daily": 8, "every 8 hours": 8,
    "every 8 hrs": 8, "every 8h": 8, "8 hourly": 8,
    "q8h": 8, "q8": 8, "tds": 8, "tid": 8, "t.d.s.": 8, "t.i.d.": 8,
    "thrice daily": 8, "thrice a day": 8,
    "four times a day": 6, "four times daily": 6, "every 6 hours": 6,
    "every 6 hrs": 6, "every 6h": 6, "6 hourly": 6,
    "q6h": 6, "q6": 6, "qid": 6, "qds": 6, "q.i.d.": 6, "q.d.s.": 6,
    "every 4 hours": 4, "every 4 hrs": 4, "q4h": 4, "q4": 4,
    "every 48 hours": 48, "q48h": 48, "every other day": 48, "alternate days": 48,
    "every 72 hours": 72, "q72h": 72,
    "once a week": 168, "once weekly": 168, "weekly": 168,
    "stat": 0, "single dose": 0, "once only": 0,
}


def normalize_frequency_to_hours(freq_str: str) -> Optional[int]:
    """Convert any frequency string to hours between doses."""
    if not freq_str:
        return None
    cleaned = freq_str.lower().strip().rstrip(".")

    if cleaned in FREQUENCY_TO_HOURS:
        return FREQUENCY_TO_HOURS[cleaned]

    m = re.match(r'every\s+(\d+)\s*(?:hours?|hrs?|h)\b', cleaned)
    if m:
        return int(m.group(1))

    m = re.match(r'(\d+)\s*hourly', cleaned)
    if m:
        return int(m.group(1))

    m = re.match(r'q\s*(\d+)\s*h?', cleaned)
    if m:
        return int(m.group(1))

    m = re.match(r'(\d+)\s*times?\s*(?:a\s*day|daily|per\s*day)', cleaned)
    if m:
        times = int(m.group(1))
        if times > 0:
            return 24 // times

    return None


def extract_guideline_frequency(drug_name: str, text: str):
    """Extract guideline frequency for a drug from text. Returns (min_h, max_h, raw) or None."""
    escaped = re.escape(drug_name)
    window_match = re.search(rf'{escaped}(.{{0,200}})', text, re.IGNORECASE | re.DOTALL)
    if not window_match:
        return None
    window = window_match.group(1)

    m = re.search(r'q\s*(\d+)\s*(?:[-–]\s*(\d+))?\s*h', window, re.IGNORECASE)
    if m:
        return (int(m.group(1)), int(m.group(2)) if m.group(2) else int(m.group(1)), m.group(0).strip())

    abbrev_map = {
        r'\bOD\b': (24, 24), r'\bBD\b': (12, 12), r'\bBID\b': (12, 12),
        r'\bTDS\b': (8, 8), r'\bTID\b': (8, 8),
        r'\bQID\b': (6, 6), r'\bQDS\b': (6, 6),
    }
    for pattern, (min_h, max_h) in abbrev_map.items():
        m = re.search(pattern, window, re.IGNORECASE)
        if m:
            return (min_h, max_h, m.group(0).strip())

    word_map = {
        r'once\s+daily': (24, 24), r'twice\s+daily': (12, 12),
        r'three\s+times?\s+daily': (8, 8), r'four\s+times?\s+daily': (6, 6),
    }
    for pattern, (min_h, max_h) in word_map.items():
        m = re.search(pattern, window, re.IGNORECASE)
        if m:
            return (min_h, max_h, m.group(0).strip())

    m = re.search(r'every\s+(\d+)\s*(?:[-–]\s*(\d+))?\s*(?:hours?|hrs?|h)', window, re.IGNORECASE)
    if m:
        return (int(m.group(1)), int(m.group(2)) if m.group(2) else int(m.group(1)), m.group(0).strip())

    return None


# =========================
# Three-Tier Relevance System (with Reverse Guideline Lookup)
# =========================

def determine_relevance(
    med: dict,
    retrieved: list,
    diagnosis: str,
    per_drug_results: Dict[str, Dict[str, Any]] = None
) -> Tuple[str, str]:
    """
    Determine the relevance tier for a single drug.
    Uses REVERSE LOOKUP: if a drug is NOT in the diagnosis-specific chunks,
    check what diseases the guidelines DO mention it for and compare.

    Returns: (tier, explanation)
    Tiers: GUIDELINE_PREFERRED, ACCEPTABLE_ALTERNATIVE, NOT_INDICATED
    """
    name = med.get("generic_name", med.get("name", "")).strip()
    original_name = med.get("original_name", name)
    name_lower = name.lower()
    diagnosis_lower = diagnosis.lower().strip()

    drug_class = get_drug_class(name)
    drug_subclass = get_drug_subclass(name)

    # Check if drug is found in the DIAGNOSIS-SPECIFIC retrieved chunks
    found_in_diagnosis_chunks = any(
        name_lower in item["text"].lower()
        for item in retrieved
    )

    # Also check original name (brand name) in chunks
    if not found_in_diagnosis_chunks and original_name.lower() != name_lower:
        found_in_diagnosis_chunks = any(
            original_name.lower() in item["text"].lower()
            for item in retrieved
        )

    has_anticoag_indication = any(
        ind in diagnosis_lower for ind in ANTICOAGULANT_INDICATIONS
    )

    # Get reverse lookup data from per_drug_results
    drug_lookup = (per_drug_results or {}).get(name, {})
    indicated_contexts = drug_lookup.get("indicated_contexts", [])

    # --- Decision tree ---

    # 1. Found in the diagnosis-specific chunks = confirmed for this diagnosis
    if found_in_diagnosis_chunks:
        return ("GUIDELINE_PREFERRED",
                f"{name} is found in the UMMC guidelines for '{diagnosis}'. "
                f"Drug class: {drug_subclass or drug_class}.")

    # 2. Supportive care drug
    if is_supportive_care(name):
        return ("ACCEPTABLE_ALTERNATIVE",
                f"{name} is a {drug_subclass or drug_class} - recognized supportive care "
                f"medication. Commonly co-prescribed for symptom management. "
                f"This is NOT a prescription error.")

    # 3. Anticoagulant WITHOUT anticoagulant indication
    if drug_class == DrugClass.ANTICOAGULANT and not has_anticoag_indication:
        return ("NOT_INDICATED",
                f"{name} is an anticoagulant ({drug_subclass}). No anticoagulant indication "
                f"(DVT/PE/AF/VTE) found for this patient. Flag as potential prescription error.")

    # 4. ANTIBIOTIC — use reverse lookup to determine relevance
    if drug_class == DrugClass.ANTIBIOTIC:
        if indicated_contexts:
            chapter_names = [c["chapter"] for c in indicated_contexts[:5]]
            chapter_list = ", ".join(chapter_names)

            return ("NOT_INDICATED",
                    f"{name} ({drug_subclass}) is found in the UMMC guidelines but "
                    f"for DIFFERENT conditions: [{chapter_list}]. "
                    f"It is NOT listed for '{diagnosis}'. "
                    f"This drug is inappropriate for the current diagnosis. "
                    f"Recommend switching to a guideline-recommended antibiotic for "
                    f"'{diagnosis}'. See the DRUG INDICATION EVIDENCE section below "
                    f"for the conditions where {name} IS indicated.")
        else:
            return ("NOT_INDICATED",
                    f"{name} ({drug_subclass}) is NOT found anywhere in the UMMC "
                    f"Antimicrobial Guidelines. No guideline evidence supports its use "
                    f"for '{diagnosis}' or any other condition in the formulary. "
                    f"Verify with prescriber — this may be a prescription error. "
                    f"Use clinical knowledge to assess if there is a specific reason "
                    f"for choosing this drug.")

    # 5. Any other KNOWN drug class not found in guidelines
    if drug_class != DrugClass.UNKNOWN:
        return ("ACCEPTABLE_ALTERNATIVE",
                f"{name} ({drug_subclass or drug_class}) is not an antimicrobial. "
                f"It is not covered by the UMMC antimicrobial guidelines. "
                f"It may be prescribed for a co-existing condition. "
                f"Use clinical knowledge to assess appropriateness.")

    # 6. Unknown drug
    return ("ACCEPTABLE_ALTERNATIVE",
            f"{name} is not in the drug database. Cannot determine class. "
            f"Use your medical knowledge to assess appropriateness.")


def normalize_dose_to_mg(dose: str, unit: str) -> str:
    try:
        val = float(dose)
        if unit.lower() == 'g':
            return f"{dose}{unit} ({int(val * 1000)}mg equivalent)"
        return f"{dose}{unit}"
    except (ValueError, TypeError):
        return f"{dose}{unit}"


def _clean_filename(file_path: str) -> str:
    """Remove only file extensions (.pdf, .txt, etc.) from filename,
    preserving dots in chapter numbers like '3.8 Respiratory...'"""
    basename = os.path.basename(file_path)
    for ext in ('.pdf', '.PDF', '.txt', '.docx', '.doc'):
        if basename.endswith(ext):
            return basename[:-len(ext)]
    return basename


def _format_ref_line(item: dict, rank: int) -> str:
    """Build a single reference line string from a chunk item."""
    m = item.get("meta", {})
    file_path = m.get("file_path", "")
    source_label = m.get("source", "")
    page = m.get("page", "")

    if file_path:
        src = _clean_filename(file_path)
    else:
        src = source_label or "UMMC Guidelines"

    ident = f"(pg {int(page) + 1})" if page != "" else ""

    if source_label == "ANTICOAG":
        return f"[{rank}] MOH Anticoagulant Quick Guide 1st Edition {ident}"
    else:
        return f"[{rank}] {src} {ident}"


def make_prompt(
    question: str,
    retrieved: List[Dict[str, Any]],
    patient: Dict[str, Any] = None,
    labs: Dict[str, Any] = None,
    vitals: Dict[str, Any] = None,
    diagnosis: str = "",
    medicines: List[Dict[str, Any]] = None,
    per_drug_results: Dict[str, Dict[str, Any]] = None,
    preprocessing_alerts: List[dict] = None
) -> str:
    patient = patient or {}
    labs = labs or {}
    vitals = vitals or {}
    medicines = medicines or []
    preprocessing_alerts = preprocessing_alerts or []

    # --- Patient section ---
    patient_section = ""
    if patient:
        patient_section = "\nPATIENT PROFILE:\n"
        for key, value in patient.items():
            if value:
                formatted_key = key.replace("_", " ").title()
                patient_section += f"- {formatted_key}: {value}\n"

    age_val = patient.get("age") or patient.get("Age")
    try:
        if age_val and int(age_val) < 18:
            patient_section += (
                "\n[!] NOTE: This patient is a minor. "
                "Only adult guidelines are currently loaded.\n"
            )
    except (ValueError, TypeError):
        pass

    allergy_val = (
        patient.get("allergy_details") or
        patient.get("allergy") or
        patient.get("Allergy Details") or
        "None reported"
    )
    allergy_str = str(allergy_val).strip()
    if not allergy_str or allergy_str.lower() in ("none", "null", "n/a", ""):
        allergy_str = "None reported"
    patient_section += f"\n[!] ALLERGY STATUS: {allergy_str}  -  use this ONLY, do not infer.\n"

    # --- Vitals ---
    vitals_section = ""
    if vitals:
        vitals_section = "\nVITALS:\n"
        for key, value in vitals.items():
            if value:
                vitals_section += f"- {key.replace('_', ' ').title()}: {value}\n"

    # --- Labs ---
    labs_section = ""
    if labs:
        labs_section = "\nLABORATORY RESULTS:\n"
        for key, value in labs.items():
            if value:
                labs_section += f"- {key.replace('_', ' ').title()}: {value}\n"

    # --- Diagnosis ---
    diagnosis_section = f"\nDIAGNOSIS:\n{diagnosis}\n" if diagnosis else ""

    # =========================
    # Pre-processing alerts
    # =========================
    alerts_section = ""
    if preprocessing_alerts:
        alert_lines = []
        for alert in preprocessing_alerts:
            alert_lines.append(f"[!] {alert['message']}")
        alerts_section = (
            "\nSAFETY ALERTS (SYSTEM-GENERATED  -  MUST REPORT ALL):\n"
            + "\n".join(alert_lines) + "\n"
        )

    # =========================
    # Three-tier relevance + combined dose/frequency verdicts
    # =========================
    medicines_section = ""
    verdict_section = ""
    if medicines:
        medicines_section = "\nPRESCRIBED MEDICINES:\n"
        verdict_lines = []

        for med in medicines:
            name = med.get("generic_name", med.get("name", "Unknown"))
            original_name = med.get("original_name", name)
            dose_str = med.get("dose", "")
            unit = med.get("unit", "mg")
            frequency = med.get("frequency", "")
            route = med.get("route", "")
            was_corrected = med.get("was_corrected", False)

            drug_class = get_drug_class(name)
            drug_subclass = get_drug_subclass(name)

            # Determine relevance tier
            tier, explanation = determine_relevance(
                med, retrieved, diagnosis, per_drug_results
            )

            # Build medicine line with inline tags
            med_line = f"- {name}"
            if was_corrected:
                med_line = f"- {name} (corrected from '{original_name}')"
            if dose_str:
                med_line += f" {normalize_dose_to_mg(dose_str, unit)}"
            if route:
                med_line += f" ({route})"
            if frequency:
                med_line += f" {frequency}"

            if tier == "GUIDELINE_PREFERRED":
                med_line += f" [OK] [GUIDELINE PREFERRED  -  {drug_subclass or drug_class}]"
            elif tier == "ACCEPTABLE_ALTERNATIVE":
                med_line += f" [INFO] [{explanation}]"
            elif tier == "NOT_INDICATED":
                med_line += f" [!] [NOT INDICATED  -  {explanation}]"

            medicines_section += med_line + "\n"

            # =========================
            # Build verdict for EVERY drug
            # =========================
            drug_verdicts = []

            # --- Dose verdict ---
            try:
                dose_val = float(dose_str)
                if unit.lower() == 'g':
                    dose_val = dose_val * 1000
            except (ValueError, TypeError):
                dose_val = None

            if dose_val is not None:
                range_found = None
                single_dose_found = None

                drug_lookup = (per_drug_results or {}).get(name, {})
                indicated_chunks = drug_lookup.get("indicated_chunks", [])
                all_chunks_for_dose = retrieved + indicated_chunks

                for item in all_chunks_for_dose:
                    text = item.get("text", "")
                    escaped = re.escape(name)

                    window_match = re.search(
                        rf'{escaped}(.{{0,200}})', text, re.IGNORECASE | re.DOTALL
                    )
                    if not window_match:
                        continue
                    window = window_match.group(1)

                    p = re.search(r'(\d+)\s*[-–]\s*(\d+)\s*mg', window, re.IGNORECASE)
                    if p:
                        range_found = (float(p.group(1)), float(p.group(2)))
                        break

                    p = re.search(r'(\d+\.?\d*)\s*[-–]\s*(\d+\.?\d*)\s*g\b', window, re.IGNORECASE)
                    if p:
                        range_found = (float(p.group(1)) * 1000, float(p.group(2)) * 1000)
                        break

                    p = re.search(r'(?<!\d[-–])\b(\d+\.?\d*)\s*g\b(?!\s*[-–])', window, re.IGNORECASE)
                    if p:
                        single_dose_found = float(p.group(1)) * 1000
                        break

                    p = re.search(r'(?<!\d[-–])\b(\d+)\s*mg\b(?!\s*[-–])', window, re.IGNORECASE)
                    if p:
                        single_dose_found = float(p.group(1))
                        break

                if range_found:
                    min_d, max_d = range_found
                    if min_d <= dose_val <= max_d:
                        drug_verdicts.append(
                            f"  Dose: {dose_val:.0f}mg  -  CORRECT (guideline: {min_d:.0f}-{max_d:.0f}mg)")
                    else:
                        drug_verdicts.append(
                            f"  Dose: {dose_val:.0f}mg  -  INCORRECT (guideline: {min_d:.0f}-{max_d:.0f}mg)")
                elif single_dose_found:
                    if abs(dose_val - single_dose_found) < 1:
                        drug_verdicts.append(
                            f"  Dose: {dose_val:.0f}mg  -  CORRECT (guideline: {single_dose_found:.0f}mg)")
                    else:
                        drug_verdicts.append(
                            f"  Dose: {dose_val:.0f}mg  -  INCORRECT (guideline: {single_dose_found:.0f}mg)")
                else:
                    max_daily = None
                    info = get_drug_info(name)
                    if info:
                        max_daily = info.get("max_daily_dose_mg")

                    if max_daily and dose_val > max_daily:
                        drug_verdicts.append(
                            f"  Dose: {dose_val:.0f}mg  -  EXCEEDS max daily dose "
                            f"({max_daily:.0f}mg/day from drug database). Check safety.")
                    else:
                        drug_verdicts.append(
                            f"  Dose: {dose_val:.0f}mg  -  no guideline range found. "
                            f"Use your medical knowledge to assess.")

            # --- Frequency verdict ---
            if frequency:
                prescribed_hours = normalize_frequency_to_hours(frequency)
                if prescribed_hours and prescribed_hours > 0:
                    guideline_result = None
                    for item in retrieved:
                        result = extract_guideline_frequency(name, item.get("text", ""))
                        if result:
                            guideline_result = result
                            break

                    if guideline_result:
                        min_h, max_h, raw_str = guideline_result
                        if min_h <= prescribed_hours <= max_h:
                            drug_verdicts.append(
                                f"  Frequency: '{frequency}' (every {prescribed_hours}h) "
                                f" -  CORRECT (guideline: {raw_str})")
                        else:
                            drug_verdicts.append(
                                f"  Frequency: '{frequency}' (every {prescribed_hours}h) "
                                f" -  INCORRECT (guideline: {raw_str})")

            if drug_verdicts:
                verdict_lines.append(f"{name} [{tier}]:\n" + "\n".join(drug_verdicts))

        if verdict_lines:
            verdict_section = (
                "\nVERDICTS (SYSTEM-CALCULATED  -  REPORT EXACTLY):\n"
                + "\n".join(verdict_lines) + "\n"
            )

    # =========================
    # Context block — diagnosis-specific retrieved chunks
    # =========================
    ctx_lines = []
    max_diagnosis_rank = 0
    for item in retrieved:
        m = item.get("meta", {})
        file_path = m.get("file_path", "")
        source_label = m.get("source", "")

        if file_path:
            src = _clean_filename(file_path)
        else:
            src = source_label or "UMMC Guidelines"

        page = m.get("page", "")
        ident = f"Page {int(page) + 1}" if page != "" else ""

        if source_label == "ANTICOAG":
            header = f"MOH Anticoagulant Quick Guide 1st Edition [{ident}]"
        else:
            header = f"UMMC Antimicrobial Guidelines 3rd Edition  -  Chapter {src} [{ident}]"

        snippet = item["text"].strip().replace("\n\n", "\n")
        if len(snippet) > 700:
            snippet = snippet[:700] + " ..."

        rank = item.get("rank", 0)
        if rank > max_diagnosis_rank:
            max_diagnosis_rank = rank

        ctx_lines.append(f"REFERENCE [{rank}]: {header}\n{snippet}\n")

    context_block = "\n".join(ctx_lines) if ctx_lines else "No context retrieved."

    # =========================
    # Drug indication evidence block — reverse lookup chunks
    # =========================
    indication_block = ""
    all_indicated_refs = []

    if medicines and per_drug_results:
        indication_lines = []
        next_rank = max_diagnosis_rank + 1

        for med in medicines:
            name = med.get("generic_name", med.get("name", ""))
            drug_class_val = get_drug_class(name)

            if drug_class_val != DrugClass.ANTIBIOTIC:
                continue

            found_in_diagnosis = any(
                name.lower() in item["text"].lower()
                for item in retrieved
            )
            if found_in_diagnosis:
                continue

            drug_lookup = per_drug_results.get(name, {})
            indicated_chunks = drug_lookup.get("indicated_chunks", [])

            if not indicated_chunks:
                continue

            indication_lines.append(
                f"\n--- {name.upper()}: ACTUAL GUIDELINE INDICATIONS "
                f"(conditions this drug IS used for, NOT '{diagnosis}') ---"
            )

            seen = set()
            shown = 0
            for item in indicated_chunks:
                if shown >= 3:
                    break

                meta = item.get("meta", {})
                dedup_key = (meta.get("file_path", ""), meta.get("page", ""))
                if dedup_key in seen:
                    continue
                seen.add(dedup_key)

                if name.lower() not in item.get("text", "").lower():
                    continue

                file_path = meta.get("file_path", "")
                source_label = meta.get("source", "")
                page = meta.get("page", "")

                if file_path:
                    src = _clean_filename(file_path)
                else:
                    src = source_label or "UMMC Guidelines"

                ident = f"Page {int(page) + 1}" if page != "" else ""

                if source_label == "ANTICOAG":
                    header = f"MOH Anticoagulant Quick Guide 1st Edition [{ident}]"
                else:
                    header = (
                        f"UMMC Antimicrobial Guidelines 3rd Edition  -  "
                        f"Chapter {src} [{ident}]"
                    )

                snippet = item["text"].strip().replace("\n\n", "\n")
                if len(snippet) > 700:
                    snippet = snippet[:700] + " ..."

                item["rank"] = next_rank
                indication_lines.append(
                    f"REFERENCE [{next_rank}]: {header}\n{snippet}\n"
                )
                all_indicated_refs.append((name, item))
                next_rank += 1
                shown += 1

        if indication_lines:
            indication_block = (
                f"\n{'=' * 70}\n"
                f"DRUG INDICATION EVIDENCE (from guideline reverse lookup):\n"
                f"{'=' * 70}\n"
                f"The references below show what conditions the prescribed drug(s)\n"
                f"ARE indicated for according to UMMC guidelines. You MUST:\n"
                f"1. Explain WHY the drug is NOT appropriate for '{diagnosis}'\n"
                f"2. State WHICH conditions the drug IS indicated for, citing these refs\n"
                f"3. Use [N] numbers from these references in your response\n"
                f"{'=' * 70}\n"
                + "\n".join(indication_lines) + "\n"
            )

    # =========================
    # Assemble final prompt
    # =========================
    prompt = (
        f"{SYSTEM_PRIMER}\n"
        f"{'=' * 70}\n"
        f"PATIENT CASE TO VERIFY\n"
        f"{'=' * 70}\n"
        f"{patient_section}"
        f"{vitals_section}"
        f"{labs_section}"
        f"{diagnosis_section}"
        f"{medicines_section}"
        f"{alerts_section}"
        f"{verdict_section}\n"
        f"{'=' * 70}\n"
        f"RELEVANT CLINICAL EVIDENCE FROM GUIDELINES:\n"
        f"{'=' * 70}\n"
        f"NOTE: Each reference below is a specific page. "
        f"Only cite the exact [N] numbers shown below. "
        f"Do NOT generate your own reference numbers or placeholder references. "
        f"NEVER write references like '[1] Local guideline (placeholder)'. "
        f"If no reference applies, say 'based on clinical knowledge'.\n"
        f"{'=' * 70}\n"
        f"{context_block}\n"
        f"{indication_block}\n"
        f"{'=' * 70}\n"
        f"YOUR ANALYSIS:\n"
        f"{'=' * 70}\n"
        f"CRITICAL RULES:\n"
        f"- ONLY use [N] citation numbers from the REFERENCE sections above.\n"
        f"- NEVER invent placeholder references.\n"
        f"- For NOT_INDICATED drugs, you MUST explain what conditions they ARE "
        f"used for, citing the DRUG INDICATION EVIDENCE references.\n"
        f"- Do NOT generate a References section at the end  -  the system will "
        f"add real references automatically.\n"
    )

    # Store for fix_references
    make_prompt._last_indicated_refs = all_indicated_refs

    return prompt


# =========================
# Post-processing
# =========================
_RE_VERIF = re.compile(
    r"^\s*(?:\*{1,2}\s*)?verification(?:\s*\*{1,2})?\s*:\s*(.+)$",
    re.I | re.M,
)


def normalize_labels(text: str) -> str:
    return re.sub(
        r"^\s*\*{1,2}\s*(Verification|Guideline Used|Confidence Score|Explanation|Citation)\s*\*{1,2}\s*:",
        r"\1:",
        text,
        flags=re.I | re.M,
    )


def _strip_all_placeholder_refs(text: str) -> str:
    """
    Aggressively remove ALL forms of LLM-generated reference sections
    and individual placeholder reference lines. This is the nuclear option
    that catches everything the model might generate.
    """
    # Remove entire reference sections with any formatting
    # Handles: References:, **References:**, **References**:, *References*:, etc.
    text = re.sub(
        r'\n*\*{0,2}\s*References\s*:?\s*\*{0,2}\s*:?\s*\n.*$',
        '', text, flags=re.I | re.S
    )
    # Same but for inline (no newline after colon)
    text = re.sub(
        r'\n+\*{0,2}\s*References\s*:?\s*\*{0,2}\s*:?[^\n]*$',
        '', text, flags=re.I | re.S
    )

    # Remove individual placeholder reference lines ANYWHERE in the text
    # Catches: [1] Local guideline / formulary (placeholder) — ...
    #          [2] Drug monograph / label (placeholder) — ...
    #          [N] anything with "placeholder" in it
    text = re.sub(
        r'\n?\s*\[\d+\]\s*[^\n]*(?:placeholder|local guideline|drug monograph|'
        r'formulary|label \(placeholder\))[^\n]*',
        '', text, flags=re.I
    )

    # Remove Note/Please note sections
    text = re.sub(r'\n*\*{0,2}\s*Note\s*\*{0,2}\s*:.*$', '', text, flags=re.I | re.S)
    text = re.sub(r'\n*\*{0,2}\s*Please note\s*\*{0,2}\s*:.*$', '', text, flags=re.I | re.S)

    return text.strip()


def ensure_verification_line(text: str) -> str:
    text = normalize_labels(text)
    text = _strip_all_placeholder_refs(text)

    lines = text.splitlines()
    verif_idxs = [
        i for i, line in enumerate(lines)
        if re.match(r"^\s*Verification\s*:", line, re.I)
    ]

    if len(verif_idxs) > 1:
        keep = verif_idxs[-1]
        lines = [
            line for i, line in enumerate(lines)
            if i == keep or i not in verif_idxs
        ]
        text = "\n".join(lines)

    if not _RE_VERIF.search(text):
        text = text + (
            "\nVerification: AI-generated analysis based on UMMC Antimicrobial "
            "Guidelines 3rd Edition, MOH Anticoagulant Quick Guide 1st Edition, "
            "and clinical knowledge. "
            "Clinical judgment required before acting on these recommendations."
        )

    # Strip EVERYTHING after the Verification line
    # Find the Verification line and keep only it (plus its continuation on same paragraph)
    verif_match = re.search(r'Verification\s*:', text, re.I)
    if verif_match:
        verif_start = verif_match.start()
        after_verif = text[verif_start:]

        # Find end of the verification paragraph
        # It ends at a blank line, or at any line starting with [ or * or a capital letter
        # that looks like a new section
        para_end = len(after_verif)  # default: keep to end

        # Check for double newline
        double_nl = after_verif.find('\n\n')
        if double_nl > 0:
            para_end = double_nl

        # Also check for single newline followed by what looks like a references section
        single_nl_match = re.search(
            r'\n(?=\s*(?:\*{0,2}\s*References|\[\d+\]))',
            after_verif, re.I
        )
        if single_nl_match and single_nl_match.start() < para_end:
            para_end = single_nl_match.start()

        text = text[:verif_start + para_end]

    # Final safety sweep — strip placeholders one more time in case any survived
    text = _strip_all_placeholder_refs(text)

    return text.rstrip()


def fix_references(text: str, retrieved: List[Dict[str, Any]]) -> str:
    """
    Strip any remaining LLM-generated references and append ONLY real references.

    Two modes:
    1. If the LLM cited real [N] numbers → append only those cited refs
    2. If the LLM cited nothing or only placeholders → auto-append indication
       evidence refs so the user still sees what the drug is used for
    """
    # Final aggressive strip of any LLM-generated references
    text = _strip_all_placeholder_refs(text)
    text = text.rstrip()

    if not retrieved:
        return text

    # Combine diagnosis chunks + indication evidence chunks
    indicated_refs = getattr(make_prompt, '_last_indicated_refs', [])
    indicated_items = [item for (_drug, item) in indicated_refs]
    indicated_drug_names = {drug for (drug, _item) in indicated_refs}
    all_referable = retrieved + indicated_items

    # Find which [N] citations actually appear in the answer text
    cited_ranks = set()
    for match in re.finditer(r'\[(\d+)\]', text):
        cited_ranks.add(int(match.group(1)))

    # Check if any cited ranks correspond to REAL references
    real_ranks = {item.get("rank", 0) for item in all_referable}
    real_cited = cited_ranks & real_ranks

    # Build reference block
    ref_lines = []
    seen_ranks = set()

    if real_cited:
        # Mode 1: LLM cited real references — only include those
        for item in all_referable:
            rank = item.get("rank", 0)
            if rank not in real_cited or rank in seen_ranks:
                continue
            seen_ranks.add(rank)
            ref_lines.append(_format_ref_line(item, rank))
    else:
        # Mode 2: LLM didn't cite any real refs — auto-append indication evidence
        # This ensures the user always sees what the drug IS used for
        if indicated_items:
            # Add a note about the drug's actual indications to the answer text
            for drug_name in indicated_drug_names:
                drug_refs = [
                    item for (d, item) in indicated_refs if d == drug_name
                ]
                if drug_refs:
                    ref_nums = [str(item.get("rank", 0)) for item in drug_refs]
                    ref_citation = ", ".join(f"[{n}]" for n in ref_nums)
                    text += (
                        f"\n\nNote: According to UMMC guidelines, {drug_name} is "
                        f"indicated for other conditions  -  see {ref_citation}."
                    )

            # Add all indication refs
            for item in indicated_items:
                rank = item.get("rank", 0)
                if rank in seen_ranks:
                    continue
                seen_ranks.add(rank)
                ref_lines.append(_format_ref_line(item, rank))

    if ref_lines:
        text += "\n\nReferences:\n" + "\n".join(ref_lines)

    return text