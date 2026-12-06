"""
Feature definitions shared by TRAINING (src/prepare_data.py, src/train.py) and SERVING
(src/predictor.py: the app and the API).

Keeping them in one place prevents "training/serving skew": a feature computed one way when
the model learns and another way when it is used would silently make predictions worse.
"""
import re

# Category and number columns of the structured model (everything a user can type into a form)
CAT = ["property_type", "district", "location", "furnishing"]
NUM_BASE = ["bedrooms", "bathrooms", "size_sqft", "land_perches"]

# Amenities mentioned in the ad text (yes/no). Regexes run on lower-cased "title + description".
AMENITIES = {
    "has_ac":        r"\ba/?c\b|air[\s-]?condition",
    "has_parking":   r"parking|car\s*park|garage",
    "has_pool":      r"swimming|\bpool\b",
    "has_gym":       r"\bgym\b|fitness",
    "has_hot_water": r"hot\s*water|geyser",
    "has_garden":    r"garden",
}

# Model v2: 11 more keywords that landlords use to signal quality, layout or use.
KEYWORDS = {
    "kw_luxury":       r"luxur",
    "kw_sea_view":     r"sea\s*view|ocean\s*view|beach",
    "kw_brand_new":    r"brand\s*new|newly\s*built|newly\s*constructed",
    "kw_upstairs":     r"upstair|upper\s*floor|first\s*floor",
    "kw_ground_floor": r"ground\s*floor",
    "kw_servant_room": r"servant|maid|helper",
    "kw_office_use":   r"office|commercial|business\s*purpose",
    "kw_two_storey":   r"two\s*stor|2\s*stor|two\s*floor",
    "kw_annex":        r"\banne?x",
    "kw_security":     r"cctv|security|guard",
    "kw_lift":         r"\blift|elevator",
}
FLAGS = {**AMENITIES, **KEYWORDS}

NUM = NUM_BASE + list(FLAGS)
STRUCTURED = CAT + NUM                   # serving mode (a): form inputs only
TEXT_SCORE = "text_score"
FULL = STRUCTURED + [TEXT_SCORE]         # serving mode (b): form + pasted ad description

FURNISHING = ["Furnished", "Semi-furnished", "Unfurnished", "Not stated"]

LABELS = {                               # readable names for explanations
    "property_type": "Property type", "district": "District", "location": "Area",
    "furnishing": "Furnishing", "bedrooms": "Bedrooms", "bathrooms": "Bathrooms",
    "size_sqft": "Floor area", "land_perches": "Land size", "has_ac": "Air conditioning",
    "has_parking": "Parking", "has_pool": "Swimming pool", "has_gym": "Gym",
    "has_hot_water": "Hot water", "has_garden": "Garden", "kw_luxury": "'Luxury'",
    "kw_sea_view": "Sea view / beach", "kw_brand_new": "Brand new", "kw_upstairs": "Upstairs unit",
    "kw_ground_floor": "Ground floor", "kw_servant_room": "Servant / maid room",
    "kw_office_use": "Office / commercial use", "kw_two_storey": "Two-storey",
    "kw_annex": "Annex", "kw_security": "Security / CCTV", "kw_lift": "Lift",
    TEXT_SCORE: "Ad description (wording)",
}


# LEAKAGE GUARD: about 1 ad in 9 states its own rent in the text ("Rs. 75,000/=", "75k",
# "1.5 lakhs per month"). A text model could simply read the answer, which is impossible for a
# real user who wants the rent estimated. So every number and every price word is removed
# BEFORE any text feature (TF-IDF text score, keyword flags, furnishing) is computed.
PRICE_WORDS = re.compile(
    r"\b(?:rs|lkr|rupees?|lakhs?|lacs?|mn|millions?|thousands?|k|price|rent\s+is|rental\s+is"
    r"|per\s+month|monthly|months?|p\s*/\s*m|pm)\b|/\s*=|/\s*-")


def strip_prices(text: str) -> str:
    """Lower-cased text without numbers and price phrases. Idempotent (safe to apply twice).
    '2 storey' becomes 'two storey' first, so the two-storey keyword still works."""
    t = str(text).lower()
    t = re.sub(r"2\s*(?=stor)", "two ", t)          # same matches as the old "2\s*stor" rule
    t = re.sub(r"\d+(?:[.,]\d+)*", " ", t)          # every number, incl. 75,000 and 1.5
    t = PRICE_WORDS.sub(" ", t)
    return re.sub(r"\s+", " ", t).strip()


def ad_text(title, description) -> str:
    """The text every text feature is computed from: title + description, lower-cased,
    with numbers and price phrases removed (see strip_prices)."""
    parts = [x if isinstance(x, str) else "" for x in (title, description)]   # NaN/None -> ""
    return strip_prices(" ".join(parts))


def furnishing(text: str) -> str:
    t = str(text).lower()
    if re.search(r"un-?furnish|non[\s-]?furnish|without furniture", t):
        return "Unfurnished"
    if re.search(r"semi[\s-]?furnish|partly furnish|partially furnish", t):
        return "Semi-furnished"
    if re.search(r"fully[\s-]?furnish|furnished", t):
        return "Furnished"
    return "Not stated"


def text_flags(text: str) -> dict:
    """All amenity and keyword flags (0/1) for one ad text."""
    t = str(text).lower()
    return {col: int(re.search(pattern, t) is not None) for col, pattern in FLAGS.items()}
