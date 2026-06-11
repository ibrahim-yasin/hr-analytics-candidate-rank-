import re
from datetime import datetime
from typing import Optional
from hr_analytics.ner import extract_skills_ner

HR_BUSINESS_SKILLS = {
    # Networking
    "networking", "routing", "switching", "ospf", "eigrp", "bgp",
    "lan", "wan", "cisco", "firewall", "network security",
    "troubleshooting", "wireshark", "network engineer",

    # AI / ML / Data
    "artificial intelligence", "machine learning", "deep learning",
    "nlp", "data analytics", "python", "sql", "pandas", "numpy",
    "tensorflow", "pytorch", "scikit-learn", "computer vision",
    "rag", "llm", "hugging face", "spacy", "data science",

    # Engineering
    "electrical engineering", "power systems", "renewable energy",
    "solar", "pvt", "photovoltaic", "thermal energy",

    # HR & Business
    "recruitment", "talent acquisition", "performance management",
    "hr analytics", "people analytics", "communication",
    "problem solving", "leadership", "team management",

    # Tools
    "excel", "powerpoint", "git", "docker", "linux",
    "tableau", "power bi",
}

MONTH_MAP = {
    "january": 1, "february": 2, "march": 3, "april": 4,
    "may": 5, "june": 6, "july": 7, "august": 8,
    "september": 9, "october": 10, "november": 11, "december": 12,
}

EDUCATION_KEYWORDS = [
    "bachelor", "master", "phd", "mba", "degree",
    "بكالوريوس", "ماجستير", "دكتوراه",
]


def parse_cv(cv_data: dict) -> dict:
    text = cv_data["text"]
    text_lower = text.lower()

    # ← أضف try/except هون
    try:
        ner_result = extract_skills_ner(text)
    except Exception as e:
        print(f"⚠️ NER failed for {cv_data.get('file_name')}: {e}")
        ner_result = {
            "all_skills":   [],
            "categorized":  {},
            "skills_count": 0,
            "top_category": None,
        }

    return {
        **cv_data,
        "skills":             ner_result.get("all_skills", []),
        "skills_count":       ner_result.get("skills_count", 0),
        "skills_categorized": ner_result.get("categorized", {}),
        "top_category":       ner_result.get("top_category"),
        "experience_years":   extract_experience_years(text),
        "education_level":    extract_education(text_lower),
        "email":              extract_email(text),
    }


def extract_skills(text: str) -> list[str]:
    return sorted([s for s in HR_BUSINESS_SKILLS if s.lower() in text])


def extract_experience_years(text: str) -> Optional[float]:
    # الطريقة 1: رقم مباشر "3 years of experience"
    patterns = [
        r"(\d+)\+?\s*years?\s*of\s*experience",
        r"(\d+)\+?\s*years?\s*experience",
        r"experience\s*of\s*(\d+)\+?\s*years?",
        r"(\d+)\+?\s*سنوات?\s*خبرة",
    ]
    for p in patterns:
        m = re.search(p, text, re.IGNORECASE)
        if m:
            return float(m.group(1))

    # الطريقة 2: احسب من التواريخ "August 2025 – January 2026"
    date_pattern = r"(\w+)\s+(\d{4})\s*[–\-—]\s*(\w+)\s*(\d{4})"
    matches = re.findall(date_pattern, text, re.IGNORECASE)

    total_months = 0
    for start_m, start_y, end_m, end_y in matches:
        sm = MONTH_MAP.get(start_m.lower())
        em = MONTH_MAP.get(end_m.lower())
        if sm and em:
            months = (int(end_y) - int(start_y)) * 12 + (em - sm)
            total_months += max(months, 0)

    if total_months > 0:
        return round(total_months / 12, 1)

    return None


def extract_education(text: str) -> str:
    if any(k in text for k in ["phd", "دكتوراه"]):
        return "PhD"
    if any(k in text for k in ["master", "mba", "msc", "ماجستير"]):
        return "Master"
    if any(k in text for k in ["bachelor", "bsc", "بكالوريوس", "electrical engineering"]):
        return "Bachelor"
    if any(k in text for k in ["diploma", "دبلوم"]):
        return "Diploma"
    return "Unknown"


def extract_email(text: str) -> Optional[str]:
    m = re.search(r"[\w.+-]+@[\w-]+\.[a-z]{2,}", text)
    return m.group(0) if m else None