"""
Statutory designation text -> area class.

Every district plan (תמ"מ) names its designations in its own words ("אזור פיתוח עירוני",
"פיתוח עירוני", "ישוב עירוני"...), so the class comes from keywords, checked IN ORDER -
first rule that matches wins. The order matters, e.g. "שטח ציבורי פתוח" (park) must hit
before "ציבור" (public buildings), and "מבני משק" (farm buildings) before "חקלא".

Two levels:
  zone          urban | green                      - the split asked for
  zone_detail   the reason, finer:
     urban:  urban, rural_settlement, industry, infrastructure, quarry, water_infra
     green:  natural, park, agriculture
"urban" means built or man-made, so quarries and reservoirs sit there. That is a
statement about the land, not about the pool: RTG's own reference layer has real vernal
pools in quarries (צפון גלילות, the Kedma pits) and inside towns, so no class here means
"false positive" on its own.
"""
import re

GREEN = {"natural", "park", "agriculture"}
URBAN = {"urban", "rural_settlement", "industry", "infrastructure", "quarry", "water_infra"}

# (detail, keywords) - first match wins
RULES = [
    # administrative lines and blanks carry no land use
    (None, ["תחום תמ", "גבול", "יעוד ריק", "שטח שנוסף לתחום"]),
    ("quarry", ["כרי", "חציב", "מחצב"]),
    ("urban", ["מלונאות", "ירידים", "מער "]),
    # buildings before anything that names what they serve ("מבני משק", "מבני מוסד בית הספר החקלאי")
    ("rural_settlement", ["מבני משק", "ישוב כפרי", "יישוב כפרי", "פיתוח כפרי", "פתוח כפרי", "כפרי מעל",
                          "קהילתי", "פיתוח פרברי", "ישוב פרברי"]),
    ("urban", ["מבני מוסד", "מבנה ציבור", "מבני ציבור", "בניני ציבור"]),
    ("park", ["שטח ציבורי פתוח", "שפפ", "פארק חקלאי", "שטח פתוח עירוני", "חוף רחצה"]),
    ("water_infra", ["איגום", "החדרה", "בריכת מים", "מאגר", "בריכות תעשייתיות"]),
    ("agriculture", ["חקלא", "נוף כפרי", "מקוה ישראל", "מקווה ישראל"]),
    ("natural", ["שמור", "גן לאומי", "גן-לאומי", "יער", "נחל", "חוף", "אגם", "אגן ירוק", "משאבי טבע",
                 "שיקום נופי", "פשט הצפה", "נטיעות", "שטח פתוח", "שטחים פתוחים", "נוף מדבר",
                 "פיתוח נוף", "אתר עתיקות"]),
    ("park", ["פארק", "נופש"]),
    ("industry", ["תעשי", "תעסוק", "מלאכה"]),
    ("infrastructure", ["מתקן", "מתקנ", "תשתית", "דרך", "רכבת", "תעופה", "דלק", "תחנת כוח", "פסולת", "בטחוני",
                        "תחזוקה", "עלמין", "בית קברות", "קבורה", "בית סוהר"]),
    ("urban", ["עירוני", "עירונית", "ישוב עירוני", "יישוב עירוני", "מגורים", "מוסד", "ציבור", "תיירות",
               "מטרופוליני משולב", "בינוי"]),
    # reserves for future planning: genuinely unknown, leave to the fallback
    (None, ["עתודה", "לתכנון בעתיד", "לפיתוח בעתיד", "פתוח מיוחד"]),
]


def normalize(text):
    if not isinstance(text, str):
        return ""
    t = re.sub(r"[\"'״׳`]", "", text)  # תמ"א / תמ''א / תמ״א -> תמא, שפ"פ -> שפפ
    t = re.sub(r"\s+", " ", t)
    return t.strip() + " "


def classify(text):
    """Designation text -> zone_detail, or None when it says nothing about land use."""
    t = normalize(text)
    if not t.strip():
        return None
    for detail, words in RULES:
        if any(w in t for w in words):
            return detail
    return None


def zone_of(detail):
    if detail in GREEN:
        return "green"
    if detail in URBAN:
        return "urban"
    return None


TEXTURE_TO_DETAIL = {  # TAMA 35 fallback, coarse
    "מרקם עירוני": "urban",
    "מרקם כפרי": "agriculture",
    "מרקם חופי": "natural",
    "מרקם שמור משולב": "natural",
    "מרקם שמור ארצי": "natural",
}
