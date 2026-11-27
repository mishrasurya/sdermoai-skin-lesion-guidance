"""Safety tests for the recommendation engine."""
import pytest

from src.recommend import recommend, RULES
from src.config import CLASSES

HIGH = ["mel", "bcc", "akiec"]


@pytest.mark.parametrize("c", HIGH)
@pytest.mark.parametrize("conf", [0.30, 0.61, 0.99])
def test_high_risk_never_gives_products(c, conf):
    r = recommend(c, conf)
    assert r["risk"] == "HIGH"
    assert r["ingredients"] == []
    assert "dermatologist" in r["summary"].lower()


@pytest.mark.parametrize("c", CLASSES)
def test_low_confidence_says_not_sure(c):
    r = recommend(c, 0.59)
    assert r["low_confidence"] is True
    assert r["summary"] == "Model is not sure. Please consult a dermatologist."
    assert r["ingredients"] == []


@pytest.mark.parametrize("c", ["nv", "bkl", "df", "vasc"])
def test_low_risk_has_monitoring_advice(c):
    r = recommend(c, 0.9)
    assert r["risk"] in ("LOW", "MODERATE")
    assert len(r["see_doctor_if"]) > 0


@pytest.mark.parametrize("c", CLASSES)
def test_every_rule_has_required_fields(c):
    rule = RULES["rules"][c]
    for key in ["class", "full_name", "risk", "summary", "do", "avoid", "ingredients", "see_doctor_if", "source"]:
        assert key in rule
    assert recommend(c, 0.9)["disclaimer"].startswith("This application is an academic research prototype")


def test_bad_inputs_raise():
    with pytest.raises(ValueError):
        recommend("acne", 0.9)
    with pytest.raises(ValueError):
        recommend("nv", 1.5)


FULL_PROFILE = {"skin_type": "burns_easily", "age_group": "over_60", "sensitive_skin": "yes",
                "sun_exposure": "high", "lesion_changed": "yes"}


@pytest.mark.parametrize("c", HIGH)
def test_profile_never_adds_products_to_high_risk(c):
    r = recommend(c, 0.95, FULL_PROFILE)
    assert r["ingredients"] == [] and r["referral_advised"]


@pytest.mark.parametrize("c", CLASSES)
def test_profile_never_adds_products_when_low_confidence(c):
    r = recommend(c, 0.4, FULL_PROFILE)
    assert r["ingredients"] == [] and r["low_confidence"]


@pytest.mark.parametrize("c", ["nv", "bkl", "df", "vasc"])
def test_changed_lesion_triggers_referral(c):
    assert not recommend(c, 0.9)["referral_advised"]
    r = recommend(c, 0.9, {"lesion_changed": "yes"})
    assert r["referral_advised"]
    assert "Evolving" in r["see_doctor_if"][0]


def test_profile_changes_the_advice():
    base = recommend("nv", 0.9)
    pers = recommend("nv", 0.9, dict(FULL_PROFILE, lesion_changed="no"))
    assert pers["personalized"] and not base["personalized"]
    assert pers["personal_notes"] and not base["personal_notes"]
    assert any("SPF 50" in s for s in pers["sun_safety"])
    assert any("Mineral" in i for i in pers["ingredients"])
    assert len(pers["avoid"]) > len(base["avoid"])


def test_profile_does_not_add_new_ingredients():
    profile = dict(FULL_PROFILE, lesion_changed="no")
    for c in CLASSES:
        assert len(recommend(c, 0.9, profile)["ingredients"]) == len(recommend(c, 0.9)["ingredients"])


@pytest.mark.parametrize("c", CLASSES)
def test_changed_lesion_removes_products(c):
    assert recommend(c, 0.9, {"lesion_changed": "yes", "sensitive_skin": "yes"})["ingredients"] == []


def test_unknown_profile_values_are_ignored():
    r = recommend("nv", 0.9, {"skin_type": "purple", "favourite_colour": "blue", "age_group": ""})
    assert r["profile_used"] == {} and not r["personalized"]


def test_every_profile_option_has_a_question():
    for key, q in RULES["profile_options"].items():
        assert q["question"] and q["options"]


@pytest.mark.parametrize("c, conf", [("mel", 0.95), ("bcc", 0.95), ("akiec", 0.95), ("nv", 0.4)])
def test_no_product_notes_or_routine_products_when_referral(c, conf):
    r = recommend(c, conf, FULL_PROFILE)
    assert not any("fragrance-free products" in n for n in r["personal_notes"])
    routine = " ".join(r["routine"]["morning"] + r["routine"]["evening"]).lower()
    assert "moisturiser" not in routine and "cleanser" not in routine
    assert r["category"] == "referral"


def test_routine_is_personalized_for_low_risk():
    base = recommend("nv", 0.9)
    pers = recommend("nv", 0.9, {"sensitive_skin": "yes", "skin_type": "burns_easily"})
    assert base["category"] == "monitor"
    assert len(pers["routine"]["morning"]) > len(base["routine"]["morning"])
    assert any("SPF 50" in s for s in pers["routine"]["morning"])


@pytest.mark.parametrize("c", ["nv", "bkl", "df", "vasc"])
def test_benign_classes_do_not_claim_harmless(c):
    r = recommend(c, 0.99)
    text = r["summary"].lower()
    assert "harmless" not in text or "not confirm" in text or "does not" in text
    assert "not confirm" in r["benign_notice"]
