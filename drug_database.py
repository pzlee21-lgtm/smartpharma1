"""
Local Drug Knowledge Base for SmartPharma.
Pre-processing layer that handles:
  - Fuzzy spell correction for drug names
  - Brand-to-generic name resolution
  - Drug class tagging
  - Active ingredient mapping
  - Therapeutic duplication detection
  - Maximum daily dose safety limits
  - Supportive care drug recognition

This runs BEFORE the LLM sees anything — deterministic Python logic.
"""

from difflib import get_close_matches
from typing import Dict, List, Optional, Tuple


# =========================
# Drug Class Definitions
# =========================
class DrugClass:
    ANTIBIOTIC = "antibiotic"
    ANALGESIC = "analgesic/antipyretic"
    NSAID = "NSAID (anti-inflammatory/analgesic)"
    ANTICOAGULANT = "anticoagulant"
    ANTIFUNGAL = "antifungal"
    ANTIVIRAL = "antiviral"
    ANTIEMETIC = "antiemetic"
    PPI = "proton pump inhibitor"
    CORTICOSTEROID = "corticosteroid"
    BRONCHODILATOR = "bronchodilator"
    ANTIHYPERTENSIVE = "antihypertensive"
    ANTIDIABETIC = "antidiabetic"
    ANTIHISTAMINE = "antihistamine"
    MUCOLYTIC = "mucolytic"
    LAXATIVE = "laxative"
    SUPPLEMENT = "supplement/vitamin"
    UNKNOWN = "unknown"


# =========================
# Supportive Care Classes
# These are drug classes commonly co-prescribed alongside
# primary treatment. They should NOT be flagged as errors.
# =========================
SUPPORTIVE_CARE_CLASSES = {
    DrugClass.ANALGESIC,
    DrugClass.NSAID,
    DrugClass.ANTIEMETIC,
    DrugClass.PPI,
    DrugClass.BRONCHODILATOR,
    DrugClass.MUCOLYTIC,
    DrugClass.SUPPLEMENT,
    DrugClass.ANTIHISTAMINE,
    DrugClass.LAXATIVE,
}

# =========================
# Master Drug Database
# Each entry: generic_name -> {class, ingredients, max_daily_dose_mg, aliases}
# aliases = brand names + common misspellings + alternate generic names
# =========================
DRUG_DB: Dict[str, dict] = {
    # ---- ANTIBIOTICS (Beta-lactams) ----
    "amoxicillin": {
        "class": DrugClass.ANTIBIOTIC,
        "subclass": "beta-lactam/penicillin",
        "ingredients": ["amoxicillin"],
        "max_daily_dose_mg": 3000,
        "aliases": ["amoxil", "amoxacillin", "amoxycillin", "amoxicilin"],
    },
    "co-amoxiclav": {
        "class": DrugClass.ANTIBIOTIC,
        "subclass": "beta-lactam/penicillin + beta-lactamase inhibitor",
        "ingredients": ["amoxicillin", "clavulanate"],
        "max_daily_dose_mg": 3000,  # amoxicillin component
        "aliases": ["augmentin", "co-amoxyclav", "amoxicillin/clavulanate",
                     "amoxicillin-clavulanate", "amoxiclav"],
    },
    "ampicillin": {
        "class": DrugClass.ANTIBIOTIC,
        "subclass": "beta-lactam/penicillin",
        "ingredients": ["ampicillin"],
        "max_daily_dose_mg": 12000,
        "aliases": ["ampicilin"],
    },
    "ampicillin-sulbactam": {
        "class": DrugClass.ANTIBIOTIC,
        "subclass": "beta-lactam/penicillin + beta-lactamase inhibitor",
        "ingredients": ["ampicillin", "sulbactam"],
        "max_daily_dose_mg": 12000,
        "aliases": ["unasyn"],
    },
    "flucloxacillin": {
        "class": DrugClass.ANTIBIOTIC,
        "subclass": "beta-lactam/penicillin",
        "ingredients": ["flucloxacillin"],
        "max_daily_dose_mg": 4000,
        "aliases": ["floxacillin", "flucloxacilin"],
    },
    "piperacillin-tazobactam": {
        "class": DrugClass.ANTIBIOTIC,
        "subclass": "beta-lactam/penicillin + beta-lactamase inhibitor",
        "ingredients": ["piperacillin", "tazobactam"],
        "max_daily_dose_mg": 16000,
        "aliases": ["tazocin", "pip-tazo", "piptaz"],
    },
    "cloxacillin": {
        "class": DrugClass.ANTIBIOTIC,
        "subclass": "beta-lactam/penicillin",
        "ingredients": ["cloxacillin"],
        "max_daily_dose_mg": 4000,
        "aliases": ["cloxacilin"],
    },
    "penicillin v": {
        "class": DrugClass.ANTIBIOTIC,
        "subclass": "beta-lactam/penicillin",
        "ingredients": ["phenoxymethylpenicillin"],
        "max_daily_dose_mg": 2000,
        "aliases": ["phenoxymethylpenicillin", "pen v"],
    },

    # ---- ANTIBIOTICS (Cephalosporins) ----
    "ceftriaxone": {
        "class": DrugClass.ANTIBIOTIC,
        "subclass": "cephalosporin (3rd gen)",
        "ingredients": ["ceftriaxone"],
        "max_daily_dose_mg": 4000,
        "aliases": ["rocephin", "ceftriaxon"],
    },
    "cefuroxime": {
        "class": DrugClass.ANTIBIOTIC,
        "subclass": "cephalosporin (2nd gen)",
        "ingredients": ["cefuroxime"],
        "max_daily_dose_mg": 1500,  # oral
        "aliases": ["zinnat", "cefuroxim"],
    },
    "cefepime": {
        "class": DrugClass.ANTIBIOTIC,
        "subclass": "cephalosporin (4th gen)",
        "ingredients": ["cefepime"],
        "max_daily_dose_mg": 6000,
        "aliases": ["maxipime"],
    },
    "cephalexin": {
        "class": DrugClass.ANTIBIOTIC,
        "subclass": "cephalosporin (1st gen)",
        "ingredients": ["cephalexin"],
        "max_daily_dose_mg": 4000,
        "aliases": ["keflex", "cefalexin", "cephalexin"],
    },
    "ceftazidime": {
        "class": DrugClass.ANTIBIOTIC,
        "subclass": "cephalosporin (3rd gen)",
        "ingredients": ["ceftazidime"],
        "max_daily_dose_mg": 6000,
        "aliases": ["fortaz"],
    },

    # ---- ANTIBIOTICS (Macrolides) ----
    "azithromycin": {
        "class": DrugClass.ANTIBIOTIC,
        "subclass": "macrolide",
        "ingredients": ["azithromycin"],
        "max_daily_dose_mg": 500,
        "aliases": ["zithromax", "azithromicin"],
    },
    "clarithromycin": {
        "class": DrugClass.ANTIBIOTIC,
        "subclass": "macrolide",
        "ingredients": ["clarithromycin"],
        "max_daily_dose_mg": 1000,
        "aliases": ["klacid", "claritromycin", "claritromicin"],
    },
    "erythromycin": {
        "class": DrugClass.ANTIBIOTIC,
        "subclass": "macrolide",
        "ingredients": ["erythromycin"],
        "max_daily_dose_mg": 4000,
        "aliases": ["eryc", "erythromicin"],
    },

    # ---- ANTIBIOTICS (Fluoroquinolones) ----
    "levofloxacin": {
        "class": DrugClass.ANTIBIOTIC,
        "subclass": "fluoroquinolone",
        "ingredients": ["levofloxacin"],
        "max_daily_dose_mg": 750,
        "aliases": ["levaquin", "levofloxacine"],
    },
    "ciprofloxacin": {
        "class": DrugClass.ANTIBIOTIC,
        "subclass": "fluoroquinolone",
        "ingredients": ["ciprofloxacin"],
        "max_daily_dose_mg": 1500,
        "aliases": ["cipro", "ciproxin", "ciprofloxacine"],
    },
    "moxifloxacin": {
        "class": DrugClass.ANTIBIOTIC,
        "subclass": "fluoroquinolone",
        "ingredients": ["moxifloxacin"],
        "max_daily_dose_mg": 400,
        "aliases": ["avelox"],
    },

    # ---- ANTIBIOTICS (Tetracyclines) ----
    "doxycycline": {
        "class": DrugClass.ANTIBIOTIC,
        "subclass": "tetracycline",
        "ingredients": ["doxycycline"],
        "max_daily_dose_mg": 200,
        "aliases": ["vibramycin", "doxycyline"],
    },

    # ---- ANTIBIOTICS (Glycopeptides) ----
    "vancomycin": {
        "class": DrugClass.ANTIBIOTIC,
        "subclass": "glycopeptide",
        "ingredients": ["vancomycin"],
        "max_daily_dose_mg": 4000,
        "aliases": ["vancocin", "vancomicin"],
    },

    # ---- ANTIBIOTICS (Others) ----
    "metronidazole": {
        "class": DrugClass.ANTIBIOTIC,
        "subclass": "nitroimidazole",
        "ingredients": ["metronidazole"],
        "max_daily_dose_mg": 2000,
        "aliases": ["flagyl", "metronidazol"],
    },
    "daptomycin": {
        "class": DrugClass.ANTIBIOTIC,
        "subclass": "lipopeptide",
        "ingredients": ["daptomycin"],
        "max_daily_dose_mg": 700,  # ~6mg/kg for 120kg
        "aliases": ["cubicin"],
    },
    "linezolid": {
        "class": DrugClass.ANTIBIOTIC,
        "subclass": "oxazolidinone",
        "ingredients": ["linezolid"],
        "max_daily_dose_mg": 1200,
        "aliases": ["zyvox"],
    },
    "trimethoprim-sulfamethoxazole": {
        "class": DrugClass.ANTIBIOTIC,
        "subclass": "sulfonamide combination",
        "ingredients": ["trimethoprim", "sulfamethoxazole"],
        "max_daily_dose_mg": 1920,  # TMP component 320mg
        "aliases": ["bactrim", "tmp-smx", "co-trimoxazole", "cotrimoxazole",
                     "septrin"],
    },
    "nitrofurantoin": {
        "class": DrugClass.ANTIBIOTIC,
        "subclass": "nitrofuran",
        "ingredients": ["nitrofurantoin"],
        "max_daily_dose_mg": 400,
        "aliases": ["macrodantin", "macrobid"],
    },
    "clindamycin": {
        "class": DrugClass.ANTIBIOTIC,
        "subclass": "lincosamide",
        "ingredients": ["clindamycin"],
        "max_daily_dose_mg": 2400,
        "aliases": ["dalacin", "clindamicin"],
    },
    "meropenem": {
        "class": DrugClass.ANTIBIOTIC,
        "subclass": "carbapenem",
        "ingredients": ["meropenem"],
        "max_daily_dose_mg": 6000,
        "aliases": ["meronem"],
    },
    "imipenem-cilastatin": {
        "class": DrugClass.ANTIBIOTIC,
        "subclass": "carbapenem",
        "ingredients": ["imipenem", "cilastatin"],
        "max_daily_dose_mg": 4000,
        "aliases": ["primaxin", "tienam"],
    },
    "colistin": {
        "class": DrugClass.ANTIBIOTIC,
        "subclass": "polymyxin",
        "ingredients": ["colistin"],
        "max_daily_dose_mg": 300,  # mg CBA
        "aliases": ["colistimethate", "polymyxin e"],
    },

    # ---- ANTIFUNGALS ----
    "fluconazole": {
        "class": DrugClass.ANTIFUNGAL,
        "subclass": "azole antifungal",
        "ingredients": ["fluconazole"],
        "max_daily_dose_mg": 800,
        "aliases": ["diflucan"],
    },
    "amphotericin b": {
        "class": DrugClass.ANTIFUNGAL,
        "subclass": "polyene antifungal",
        "ingredients": ["amphotericin b"],
        "max_daily_dose_mg": 100,
        "aliases": ["fungizone", "ambisome"],
    },

    # ---- ANALGESICS / ANTIPYRETICS ----
    "paracetamol": {
        "class": DrugClass.ANALGESIC,
        "subclass": "non-opioid analgesic/antipyretic",
        "ingredients": ["paracetamol"],
        "max_daily_dose_mg": 4000,
        "aliases": ["acetaminophen", "tylenol", "panadol", "paracetemol",
                     "paracetamole", "parasetamol"],
    },
    "tramadol": {
        "class": DrugClass.ANALGESIC,
        "subclass": "opioid analgesic",
        "ingredients": ["tramadol"],
        "max_daily_dose_mg": 400,
        "aliases": ["ultram", "tramal"],
    },

    # ---- NSAIDs ----
    "ibuprofen": {
        "class": DrugClass.NSAID,
        "subclass": "propionic acid NSAID",
        "ingredients": ["ibuprofen"],
        "max_daily_dose_mg": 2400,
        "aliases": ["brufen", "advil", "nurofen", "ibuprophen"],
    },
    "diclofenac": {
        "class": DrugClass.NSAID,
        "subclass": "acetic acid NSAID",
        "ingredients": ["diclofenac"],
        "max_daily_dose_mg": 150,
        "aliases": ["voltaren", "diclofenec"],
    },
    "celecoxib": {
        "class": DrugClass.NSAID,
        "subclass": "COX-2 selective NSAID",
        "ingredients": ["celecoxib"],
        "max_daily_dose_mg": 400,
        "aliases": ["celebrex"],
    },
    "mefenamic acid": {
        "class": DrugClass.NSAID,
        "subclass": "fenamate NSAID",
        "ingredients": ["mefenamic acid"],
        "max_daily_dose_mg": 1500,
        "aliases": ["ponstan", "mefenamic"],
    },

    # ---- ANTICOAGULANTS ----
    "enoxaparin": {
        "class": DrugClass.ANTICOAGULANT,
        "subclass": "low molecular weight heparin",
        "ingredients": ["enoxaparin"],
        "max_daily_dose_mg": 300,  # weight-dependent
        "aliases": ["clexane", "lovenox"],
    },
    "heparin": {
        "class": DrugClass.ANTICOAGULANT,
        "subclass": "unfractionated heparin",
        "ingredients": ["heparin"],
        "max_daily_dose_mg": None,  # weight/aPTT dependent
        "aliases": [],
    },
    "warfarin": {
        "class": DrugClass.ANTICOAGULANT,
        "subclass": "vitamin K antagonist",
        "ingredients": ["warfarin"],
        "max_daily_dose_mg": 15,
        "aliases": ["coumadin", "marevan"],
    },
    "rivaroxaban": {
        "class": DrugClass.ANTICOAGULANT,
        "subclass": "direct oral anticoagulant (factor Xa inhibitor)",
        "ingredients": ["rivaroxaban"],
        "max_daily_dose_mg": 30,
        "aliases": ["xarelto"],
    },
    "apixaban": {
        "class": DrugClass.ANTICOAGULANT,
        "subclass": "direct oral anticoagulant (factor Xa inhibitor)",
        "ingredients": ["apixaban"],
        "max_daily_dose_mg": 10,
        "aliases": ["eliquis"],
    },
    "dabigatran": {
        "class": DrugClass.ANTICOAGULANT,
        "subclass": "direct oral anticoagulant (direct thrombin inhibitor)",
        "ingredients": ["dabigatran"],
        "max_daily_dose_mg": 300,
        "aliases": ["pradaxa"],
    },
    "fondaparinux": {
        "class": DrugClass.ANTICOAGULANT,
        "subclass": "factor Xa inhibitor",
        "ingredients": ["fondaparinux"],
        "max_daily_dose_mg": 10,
        "aliases": ["arixtra"],
    },
    "dalteparin": {
        "class": DrugClass.ANTICOAGULANT,
        "subclass": "low molecular weight heparin",
        "ingredients": ["dalteparin"],
        "max_daily_dose_mg": None,
        "aliases": ["fragmin"],
    },
    "edoxaban": {
        "class": DrugClass.ANTICOAGULANT,
        "subclass": "direct oral anticoagulant (factor Xa inhibitor)",
        "ingredients": ["edoxaban"],
        "max_daily_dose_mg": 60,
        "aliases": ["savaysa", "lixiana"],
    },

    # ---- ANTIEMETICS ----
    "ondansetron": {
        "class": DrugClass.ANTIEMETIC,
        "subclass": "5-HT3 antagonist",
        "ingredients": ["ondansetron"],
        "max_daily_dose_mg": 24,
        "aliases": ["zofran"],
    },
    "metoclopramide": {
        "class": DrugClass.ANTIEMETIC,
        "subclass": "dopamine antagonist",
        "ingredients": ["metoclopramide"],
        "max_daily_dose_mg": 30,
        "aliases": ["maxolon"],
    },

    # ---- PPIs ----
    "omeprazole": {
        "class": DrugClass.PPI,
        "subclass": "proton pump inhibitor",
        "ingredients": ["omeprazole"],
        "max_daily_dose_mg": 40,
        "aliases": ["losec"],
    },
    "pantoprazole": {
        "class": DrugClass.PPI,
        "subclass": "proton pump inhibitor",
        "ingredients": ["pantoprazole"],
        "max_daily_dose_mg": 80,
        "aliases": ["controloc"],
    },

    # ---- CORTICOSTEROIDS ----
    "prednisolone": {
        "class": DrugClass.CORTICOSTEROID,
        "subclass": "systemic corticosteroid",
        "ingredients": ["prednisolone"],
        "max_daily_dose_mg": 60,
        "aliases": ["prednisone", "deltasone"],
    },
    "dexamethasone": {
        "class": DrugClass.CORTICOSTEROID,
        "subclass": "systemic corticosteroid",
        "ingredients": ["dexamethasone"],
        "max_daily_dose_mg": 40,
        "aliases": ["decadron"],
    },
    "hydrocortisone": {
        "class": DrugClass.CORTICOSTEROID,
        "subclass": "systemic corticosteroid",
        "ingredients": ["hydrocortisone"],
        "max_daily_dose_mg": 400,
        "aliases": ["solu-cortef"],
    },

    # ---- BRONCHODILATORS ----
    "salbutamol": {
        "class": DrugClass.BRONCHODILATOR,
        "subclass": "short-acting beta-2 agonist",
        "ingredients": ["salbutamol"],
        "max_daily_dose_mg": 32,  # oral; inhaled is different
        "aliases": ["albuterol", "ventolin"],
    },

    # ---- MUCOLYTICS ----
    "acetylcysteine": {
        "class": DrugClass.MUCOLYTIC,
        "subclass": "mucolytic",
        "ingredients": ["acetylcysteine"],
        "max_daily_dose_mg": 600,
        "aliases": ["nac", "fluimucil"],
    },
}

# Build reverse lookup: alias -> generic_name
_ALIAS_MAP: Dict[str, str] = {}
_ALL_KNOWN_NAMES: List[str] = []

for generic, info in DRUG_DB.items():
    _ALIAS_MAP[generic] = generic
    _ALL_KNOWN_NAMES.append(generic)
    for alias in info.get("aliases", []):
        _ALIAS_MAP[alias.lower()] = generic
        _ALL_KNOWN_NAMES.append(alias.lower())

# Runtime cache for drugs resolved via RxNorm API
# These are NOT in DRUG_DB but were found via the API
_RXNORM_CACHE: Dict[str, dict] = {}

# Map RxNorm API class strings to our DrugClass enum
_RXNORM_CLASS_MAP = {
    "antibiotic": DrugClass.ANTIBIOTIC,
    "antifungal": DrugClass.ANTIFUNGAL,
    "antiviral": DrugClass.ANTIVIRAL,
    "antimycobacterial": DrugClass.ANTIBIOTIC,
    "analgesic/antipyretic": DrugClass.ANALGESIC,
    "NSAID (anti-inflammatory/analgesic)": DrugClass.NSAID,
    "anticoagulant": DrugClass.ANTICOAGULANT,
    "proton pump inhibitor": DrugClass.PPI,
    "antiemetic": DrugClass.ANTIEMETIC,
    "bronchodilator": DrugClass.BRONCHODILATOR,
    "corticosteroid": DrugClass.CORTICOSTEROID,
    "mucolytic": DrugClass.MUCOLYTIC,
    "antihypertensive": DrugClass.ANTIHYPERTENSIVE,
    "antidiabetic": DrugClass.ANTIDIABETIC,
    "antihistamine": DrugClass.ANTIHISTAMINE,
    "diuretic": DrugClass.UNKNOWN,
    "beta-blocker": DrugClass.UNKNOWN,
    "calcium channel blocker": DrugClass.UNKNOWN,
    "ACE inhibitor/ARB": DrugClass.UNKNOWN,
    "lipid-lowering agent": DrugClass.UNKNOWN,
}


# =========================
# Public API Functions
# =========================

def resolve_drug_name(input_name: str) -> Tuple[str, str, bool]:
    """
    Resolve a drug name input to its canonical generic name.
    Three-step fallback chain:
      1. Local database (exact match + fuzzy match) — instant
      2. RxNorm API lookup — if not found locally
      3. Return as unknown — if API also fails

    Returns: (generic_name, original_input, was_corrected)
    """
    if not input_name:
        return (input_name, input_name, False)

    cleaned = input_name.lower().strip()

    # =========================================
    # STEP 1: Local database — exact match
    # =========================================
    if cleaned in _ALIAS_MAP:
        generic = _ALIAS_MAP[cleaned]
        was_corrected = (cleaned != generic and cleaned not in DRUG_DB)
        return (generic, input_name, was_corrected)

    # STEP 1b: Local database — fuzzy match (typo correction)
    matches = get_close_matches(cleaned, _ALL_KNOWN_NAMES, n=1, cutoff=0.80)
    if matches:
        matched = matches[0]
        generic = _ALIAS_MAP.get(matched, matched)
        return (generic, input_name, True)

    # =========================================
    # STEP 2: RxNorm API fallback
    # =========================================
    try:
        from rxnorm_client import lookup_drug
        print(f"[drug_database] '{input_name}' not in local DB — trying RxNorm API...")

        result = lookup_drug(input_name)
        if result:
            generic_name = result["generic_name"]
            rxnorm_class = result.get("drug_class", "unknown")
            mapped_class = _RXNORM_CLASS_MAP.get(rxnorm_class, DrugClass.UNKNOWN)

            # Store in runtime cache so get_drug_info/get_drug_class can use it
            _RXNORM_CACHE[generic_name] = {
                "class": mapped_class,
                "subclass": rxnorm_class,  # raw class from API
                "ingredients": result.get("ingredients", [generic_name]),
                "max_daily_dose_mg": None,  # API doesn't provide this
                "aliases": [cleaned],
                "source": "rxnorm",
            }

            # Also cache the original input name for future lookups
            _RXNORM_CACHE[cleaned] = _RXNORM_CACHE[generic_name]

            print(f"[drug_database] RxNorm resolved: '{input_name}' → "
                  f"'{generic_name}' [{rxnorm_class}]")

            was_corrected = (cleaned != generic_name)
            return (generic_name, input_name, was_corrected)

        print(f"[drug_database] RxNorm found nothing for '{input_name}'")

    except ImportError:
        print("[drug_database] rxnorm_client not available — skipping API fallback")
    except Exception as e:
        print(f"[drug_database] RxNorm API error: {e}")

    # =========================================
    # STEP 3: Not found anywhere — return as unknown
    # =========================================
    print(f"[drug_database] '{input_name}' not found in any source — returning as unknown")
    return (input_name.lower(), input_name, False)


def get_drug_info(generic_name: str) -> Optional[dict]:
    """
    Get full drug info. Checks local DB first, then RxNorm cache.
    Returns None if not found in either.
    """
    # Check local database
    info = DRUG_DB.get(generic_name.lower())
    if info:
        return info

    # Check RxNorm cache
    cached = _RXNORM_CACHE.get(generic_name.lower())
    if cached:
        return cached

    return None


def get_drug_class(generic_name: str) -> str:
    """Get the drug class. Checks local DB, then RxNorm cache."""
    info = get_drug_info(generic_name)
    return info["class"] if info else DrugClass.UNKNOWN


def get_drug_subclass(generic_name: str) -> str:
    """Get the drug subclass."""
    info = get_drug_info(generic_name)
    return info.get("subclass", "") if info else ""


def get_ingredients(generic_name: str) -> List[str]:
    """Get list of active ingredients. Checks local DB, then RxNorm cache."""
    info = get_drug_info(generic_name)
    return info["ingredients"] if info else [generic_name.lower()]


def get_max_daily_dose(generic_name: str) -> Optional[float]:
    """
    Get maximum daily dose in mg.
    Note: RxNorm API does not provide max dose, so this only works
    for drugs in the local database.
    """
    info = get_drug_info(generic_name)
    if info:
        return info.get("max_daily_dose_mg")
    return None


def is_supportive_care(generic_name: str) -> bool:
    """Check if drug is a supportive care medication."""
    drug_class = get_drug_class(generic_name)
    return drug_class in SUPPORTIVE_CARE_CLASSES


def check_ingredient_duplication(medicines: List[dict]) -> List[dict]:
    """
    Check for therapeutic duplication by comparing active ingredients.
    Returns list of duplication alerts.
    """
    alerts = []

    # Build ingredient -> drug name mapping
    ingredient_map: Dict[str, List[str]] = {}
    for med in medicines:
        generic = med.get("generic_name", med.get("name", "")).lower()
        ingredients = get_ingredients(generic)
        for ing in ingredients:
            if ing not in ingredient_map:
                ingredient_map[ing] = []
            ingredient_map[ing].append(med.get("name", generic))

    # Find duplicates
    for ingredient, drugs in ingredient_map.items():
        if len(drugs) > 1:
            alerts.append({
                "type": "THERAPEUTIC_DUPLICATION",
                "severity": "CRITICAL",
                "ingredient": ingredient,
                "drugs": drugs,
                "message": (
                    f"CRITICAL — Therapeutic duplication detected: "
                    f"{', '.join(drugs)} both contain '{ingredient}'. "
                    f"This may cause double-dosing toxicity."
                )
            })

    return alerts


def check_class_overlap(medicines: List[dict]) -> List[dict]:
    """
    Check for same-class therapeutic redundancy.
    If two drugs share the same subclass (e.g., both beta-lactams),
    flag as a WARNING — they may be redundant for the same indication.

    This is separate from ingredient duplication:
    - Amoxicillin + Augmentin = CRITICAL (same ingredient)
    - Amoxicillin + Ceftriaxone = WARNING (same class, different drugs)
    """
    alerts = []

    # Build subclass -> list of drug names
    subclass_map: Dict[str, List[str]] = {}
    for med in medicines:
        generic = med.get("generic_name", med.get("name", "")).lower()
        drug_class = get_drug_class(generic)
        subclass = get_drug_subclass(generic)

        # Only check antibiotics — other classes (e.g., two analgesics) are less critical
        if drug_class != DrugClass.ANTIBIOTIC:
            continue

        # Group by broad mechanism class
        # Extract the broad class from subclass (e.g., "cephalosporin (3rd gen)" → "beta-lactam")
        broad_class = _get_broad_antibiotic_class(subclass)
        if not broad_class:
            continue

        if broad_class not in subclass_map:
            subclass_map[broad_class] = []
        subclass_map[broad_class].append(med.get("name", generic))

    # Find overlaps
    for broad_class, drugs in subclass_map.items():
        if len(drugs) > 1:
            alerts.append({
                "type": "CLASS_OVERLAP",
                "severity": "WARNING",
                "drug_class": broad_class,
                "drugs": drugs,
                "message": (
                    f"WARNING — Therapeutic redundancy: "
                    f"{', '.join(drugs)} are both {broad_class} antibiotics. "
                    f"Prescribing multiple drugs from the same class for the same "
                    f"indication is usually redundant. Verify if both are intended "
                    f"(e.g., step-down therapy, different infection sites)."
                )
            })

    return alerts


def _get_broad_antibiotic_class(subclass: str) -> Optional[str]:
    """
    Map specific antibiotic subclasses to their broad mechanism class.
    Used to detect same-class redundancy.
    """
    if not subclass:
        return None

    subclass_lower = subclass.lower()

    # Beta-lactams: penicillins, cephalosporins, carbapenems
    if any(term in subclass_lower for term in
           ["penicillin", "cephalosporin", "carbapenem", "beta-lactam"]):
        return "beta-lactam"

    # Macrolides
    if "macrolide" in subclass_lower:
        return "macrolide"

    # Fluoroquinolones
    if "fluoroquinolone" in subclass_lower or "quinolone" in subclass_lower:
        return "fluoroquinolone"

    # Tetracyclines
    if "tetracycline" in subclass_lower:
        return "tetracycline"

    # Aminoglycosides
    if "aminoglycoside" in subclass_lower:
        return "aminoglycoside"

    # Glycopeptides
    if "glycopeptide" in subclass_lower:
        return "glycopeptide"

    # Polymyxins
    if "polymyxin" in subclass_lower:
        return "polymyxin"

    return None


def check_max_dose_safety(
    generic_name: str,
    single_dose_mg: float,
    frequency_hours: Optional[int]
) -> Optional[dict]:
    """
    Check if the total daily dose exceeds the maximum safe limit.
    Returns alert dict or None if safe.
    """
    max_daily = get_max_daily_dose(generic_name)
    if max_daily is None or single_dose_mg is None:
        return None

    # Calculate daily dose
    if frequency_hours and frequency_hours > 0:
        doses_per_day = 24 / frequency_hours
        daily_dose = single_dose_mg * doses_per_day
    else:
        daily_dose = single_dose_mg  # assume single dose

    if daily_dose <= max_daily:
        return None

    ratio = daily_dose / max_daily

    if ratio >= 3:
        severity = "CRITICAL"
        message = (
            f"CRITICAL OVERDOSE: {generic_name} total daily dose is {daily_dose:.0f}mg "
            f"({ratio:.1f}x the maximum safe limit of {max_daily:.0f}mg/day). "
            f"This is a DANGEROUS dose that could cause severe toxicity."
        )
    else:
        severity = "WARNING"
        message = (
            f"HIGH DOSE WARNING: {generic_name} total daily dose is {daily_dose:.0f}mg "
            f"which exceeds the maximum of {max_daily:.0f}mg/day ({ratio:.1f}x limit)."
        )

    return {
        "type": "MAX_DOSE_EXCEEDED",
        "severity": severity,
        "drug": generic_name,
        "daily_dose_mg": daily_dose,
        "max_daily_mg": max_daily,
        "ratio": ratio,
        "message": message
    }