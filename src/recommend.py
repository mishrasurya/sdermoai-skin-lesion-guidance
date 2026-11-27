"""
src/recommend.py — Rule-based, personalized skincare recommendation engine.

recommend(class_name, confidence, profile=None) -> dict

1. Start from the rule of the predicted class (recommendation/rules.json).
2. Personalize with the optional user profile (skin type, age group, sensitive skin,
   time outdoors, recent change of the lesion). Personalization only ADDS general text
   (sun protection, self-checks, referral) or makes the general skincare items gentler.
3. Apply the safety rules LAST, so personalization can never weaken them:
   - High-risk classes (mel, bcc, akiec): no products / ingredients, dermatologist referral.
   - Confidence below 0.60: "Model is not sure. Please consult a dermatologist.", no products.
   - Lesion changed recently (profile): doctor referral for every class.
   Any referral removes product suggestions.
"""
import copy
import json

from src.config import CFG

with open(CFG["paths"]["rules_json"]) as f:
    RULES = json.load(f)

HIGH_RISK = set(CFG["recommendation"]["high_risk_classes"])
MIN_CONF = CFG["recommendation"]["min_confidence"]
PROFILE_KEYS = list(RULES["profile_options"].keys())


def clean_profile(profile):
    """Keep only known keys with allowed values; empty or unknown values are ignored."""
    out = {}
    for key, value in (profile or {}).items():
        if key in RULES["profile_options"] and value in RULES["profile_options"][key]["options"]:
            out[key] = value
    return out


def _personalize(out, profile):
    """Add profile-specific text. Never adds ingredients (it can only swap to gentler ones)."""
    P = RULES["personalization"]
    notes, sun = [], []
    for key, value in profile.items():
        rule = P.get(key, {}).get(value)
        if not rule:
            continue
        sun += rule.get("sun", [])
        if "note" in rule:
            notes.append(rule["note"])
            if rule.get("product_related"):
                out["_product_notes"].append(rule["note"])
        out["avoid"] = out["avoid"] + rule.get("avoid", [])
        for old, new in rule.get("ingredient_swap", {}).items():
            out["ingredients"] = [new if x == old else x for x in out["ingredients"]]
        if "referral" in rule:
            out["referral_advised"] = True
            out["see_doctor_if"] = [rule["referral"]] + out["see_doctor_if"]
            notes.insert(0, rule["referral"])
    if sun:
        out["sun_safety"] = sun + [s for s in out["sun_safety"] if s not in sun]
    out["personal_notes"] = notes
    return out


def recommend(class_name, confidence, profile=None):
    """Return the recommendation dictionary for one prediction (and optional user profile)."""
    if class_name not in RULES["rules"]:
        raise ValueError(f"Unknown class: {class_name}")
    if not 0.0 <= float(confidence) <= 1.0:
        raise ValueError("confidence must be between 0 and 1")
    profile = clean_profile(profile)

    rule = copy.deepcopy(RULES["rules"][class_name])
    out = {
        "class": class_name,
        "full_name": rule["full_name"],
        "risk": rule["risk"],
        "confidence": float(confidence),
        "low_confidence": False,
        "referral_advised": False,
        "summary": rule["summary"],
        "do": rule["do"],
        "avoid": rule["avoid"],
        "ingredients": rule["ingredients"],
        "see_doctor_if": rule["see_doctor_if"],
        "sun_safety": [],
        "personal_notes": [],
        "profile_used": profile,
        "personalized": bool(profile),
        "source": rule["source"],
        "disclaimer": RULES["disclaimer"],
        "benign_notice": RULES["benign_notice"],
        "warning_signs": RULES["warning_signs"],
    }

    # Step 2: personalization (general text only)
    out["_product_notes"] = []
    if profile:
        out = _personalize(out, profile)

    # Step 3: safety rules, applied last
    if class_name in HIGH_RISK:
        out["ingredients"] = []
        out["referral_advised"] = True
        out["sun_safety"] = out["sun_safety"] or RULES["general_sun_safety"]
    if float(confidence) < MIN_CONF:
        out["low_confidence"] = True
        out["referral_advised"] = True
        out["summary"] = RULES["low_confidence_message"]
        out["ingredients"] = []
        out["do"] = ["Consult a dermatologist for a proper examination."]
        out["sun_safety"] = out["sun_safety"] or RULES["general_sun_safety"]

    if out["referral_advised"]:  # high risk, low confidence or a reported change: no product advice
        out["ingredients"] = []
        out["personal_notes"] = [n for n in out["personal_notes"] if n not in out["_product_notes"]]
    del out["_product_notes"]

    out["routine"] = _routine(out["referral_advised"], profile)
    out["category"] = "referral" if out["referral_advised"] else "monitor"
    out["category_label"] = ("Dermatologist assessment advised" if out["referral_advised"]
                             else "General care and monitoring")
    return out


def _routine(referral, profile):
    """Morning/evening routine; referral cases get only the sun-protection / hands-off routine."""
    R = RULES["routines"]
    base = R["referral" if referral else "general"]
    routine = {"morning": list(base["morning"]), "evening": list(base["evening"])}
    if referral:
        return routine
    for key, value in profile.items():
        extra = R["profile"].get(key, {}).get(value, {})
        for part in ("morning", "evening"):
            routine[part] += extra.get(part, [])
    return routine


if __name__ == "__main__":
    # Small demo
    demo = {"skin_type": "burns_easily", "sensitive_skin": "yes", "lesion_changed": "yes"}
    for c, p, prof in [("mel", 0.91, demo), ("nv", 0.85, None), ("nv", 0.85, demo), ("nv", 0.40, demo)]:
        r = recommend(c, p, prof)
        print(c, p, prof is not None, "->", r["risk"], "| referral:", r["referral_advised"],
              "| ingredients:", r["ingredients"], "| notes:", len(r["personal_notes"]))
