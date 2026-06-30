"""
Professional CV Parser

This module takes extracted CV text and enriches it with:
- Skills
- Skill scores
- Required skills match
- Experience years
- Education level
- Email
- Phone
- LinkedIn
- Top category
"""

from __future__ import annotations

import logging
import re
from datetime import datetime
from typing import Any

from hr_analytics.ner import extract_skills_ner


logger = logging.getLogger(__name__)


MONTH_MAP = {
    "january": 1,
    "jan": 1,
    "february": 2,
    "feb": 2,
    "march": 3,
    "mar": 3,
    "april": 4,
    "apr": 4,
    "may": 5,
    "june": 6,
    "jun": 6,
    "july": 7,
    "jul": 7,
    "august": 8,
    "aug": 8,
    "september": 9,
    "sep": 9,
    "sept": 9,
    "october": 10,
    "oct": 10,
    "november": 11,
    "nov": 11,
    "december": 12,
    "dec": 12,
}


EDUCATION_LEVELS = [
    {
        "level": "PhD",
        "keywords": [
            "phd",
            "ph.d",
            "doctorate",
            "doctoral",
            "دكتوراه",
        ],
    },
    {
        "level": "Master",
        "keywords": [
            "master",
            "msc",
            "m.sc",
            "mba",
            "ma ",
            "m.a",
            "ماجستير",
        ],
    },
    {
        "level": "Bachelor",
        "keywords": [
            "bachelor",
            "bsc",
            "b.sc",
            "ba ",
            "b.a",
            "degree",
            "بكالوريوس",
        ],
    },
    {
        "level": "Diploma",
        "keywords": [
            "diploma",
            "دبلوم",
        ],
    },
]

def extract_job_title(cv_data: dict, text: str) -> str | None:
    """
    Extract job title from CV text or fallback to file name.
    """
    lines = [
        line.strip()
        for line in text.splitlines()
        if line.strip()
    ]

    title_keywords = [
        "engineer",
        "developer",
        "designer",
        "accountant",
        "auditor",
        "analyst",
        "hr",
        "specialist",
        "coordinator",
        "manager",
        "officer",
        "generalist",
        "business partner",
    ]

    for line in lines[:10]:
        clean_line = line.strip()

        if 2 <= len(clean_line.split()) <= 6:
            lower_line = clean_line.lower()

            if any(keyword in lower_line for keyword in title_keywords):
                return clean_line

    file_name = str(cv_data.get("file_name", ""))
    stem = file_name.rsplit(".", 1)[0]

    parts = stem.split("_")

    if len(parts) >= 3:
        title_parts = parts[2:]
        return " ".join(title_parts).replace("-", " ").strip().title()

    return None


def parse_cv(
    cv_data: dict[str, Any],
    required_skills: list[str] | None = None,
) -> dict[str, Any]:
    """
    Parse one extracted CV dictionary.

    Args:
        cv_data:
            Dictionary returned from cv_extractor.extract_text().
        required_skills:
            Optional required skills from job description.

    Returns:
        Enriched CV dictionary.
    """
    text = str(cv_data.get("text") or "")
    clean_text = _clean_text(text)
    text_lower = clean_text.lower()

    ner_result = _safe_extract_skills(
        text=clean_text,
        required_skills=required_skills,
        file_name=cv_data.get("file_name"),
    )

    parsed_data = {
    **cv_data,
    "text": clean_text,
    "candidate_name": extract_candidate_name(clean_text),
    "job_title": extract_job_title(cv_data, clean_text),
    "email": extract_email(clean_text),
    "phone": extract_phone(clean_text),
    "linkedin": extract_linkedin(clean_text),
    "education_level": extract_education(text_lower),
    "experience_years": extract_experience_years(clean_text),
    "skills": ner_result.get("all_skills", []),
    "skills_count": ner_result.get("skills_count", 0),
    "skills_categorized": ner_result.get("categorized", {}),
    "skill_scores": ner_result.get("skill_scores", {}),
    "category_scores": ner_result.get("category_scores", {}),
    "overall_skill_score": ner_result.get("overall_skill_score", 0.0),
    "required_skills_score": ner_result.get("required_skills_score"),
    "matched_required_skills": ner_result.get("matched_required_skills", []),
    "missing_required_skills": ner_result.get("missing_required_skills", []),
    "top_category": ner_result.get("top_category", "unknown"),
}

    return parsed_data


def _safe_extract_skills(
    text: str,
    required_skills: list[str] | None = None,
    file_name: str | None = None,
) -> dict[str, Any]:
    """
    Run skill extraction safely.
    """
    try:
        return extract_skills_ner(
            text=text,
            required_skills=required_skills,
        )

    except TypeError:
        # Fallback لو نسخة extract_skills_ner القديمة ما بتقبل required_skills
        try:
            return extract_skills_ner(text)
        except Exception as exc:
            logger.exception("NER failed for %s: %s", file_name, exc)
            return _empty_ner_result()

    except Exception as exc:
        logger.exception("NER failed for %s: %s", file_name, exc)
        return _empty_ner_result()


def extract_candidate_name(text: str) -> str | None:
    """
    Try to extract candidate name from the first useful lines.

    This is heuristic, not perfect.
    """
    if not text:
        return None

    lines = [
        line.strip()
        for line in text.splitlines()
        if line.strip()
    ]

    ignored_keywords = {
        "cv",
        "resume",
        "curriculum vitae",
        "email",
        "phone",
        "mobile",
        "linkedin",
        "summary",
        "profile",
    }

    for line in lines[:8]:
        clean_line = re.sub(r"[^a-zA-Z\s.'-]", "", line).strip()
        words = clean_line.split()

        if not clean_line:
            continue

        if clean_line.lower() in ignored_keywords:
            continue

        if any(keyword in clean_line.lower() for keyword in ignored_keywords):
            continue

        if 2 <= len(words) <= 4 and all(len(word) > 1 for word in words):
            return clean_line

    return None


def extract_email(text: str) -> str | None:
    """
    Extract first email address.
    """
    match = re.search(
        r"\b[a-zA-Z0-9._%+-]+@[a-zA-Z0-9.-]+\.[a-zA-Z]{2,}\b",
        text,
    )

    return match.group(0) if match else None


def extract_phone(text: str) -> str | None:
    """
    Extract phone number.

    Supports international and local formats.
    """
    patterns = [
        r"(\+?\d{1,3}[\s.-]?)?\(?\d{2,4}\)?[\s.-]?\d{3,4}[\s.-]?\d{3,4}",
        r"\+962[\s.-]?\d[\s.-]?\d{3}[\s.-]?\d{4}",
        r"07\d{8}",
    ]

    for pattern in patterns:
        match = re.search(pattern, text)
        if match:
            phone = match.group(0).strip()
            phone = re.sub(r"\s+", " ", phone)
            return phone

    return None


def extract_linkedin(text: str) -> str | None:
    """
    Extract LinkedIn profile URL.
    """
    match = re.search(
        r"(https?://)?(www\.)?linkedin\.com/in/[a-zA-Z0-9\-_%]+/?",
        text,
        re.IGNORECASE,
    )

    if not match:
        return None

    url = match.group(0)

    if not url.startswith("http"):
        url = "https://" + url

    return url


def extract_experience_years(text: str) -> float:
    """
    Extract years of experience.

    Strategy:
    1. Direct mentions like:
       - 3 years of experience
       - 5+ years experience
       - over 4 years
       - 3 سنوات خبرة

    2. Date ranges like:
       - August 2020 - January 2024
       - Jan 2021 - Present
       - 2020 - 2024
    """
    direct_years = _extract_direct_experience_years(text)

    if direct_years is not None:
        return direct_years

    date_range_years = _extract_experience_from_date_ranges(text)

    if date_range_years is not None:
        return date_range_years

    return 0.0


def _extract_direct_experience_years(text: str) -> float | None:
    """
    Extract direct numeric experience mentions.
    """
    patterns = [
        r"(\d+(?:\.\d+)?)\+?\s*years?\s*of\s*experience",
        r"(\d+(?:\.\d+)?)\+?\s*years?\s*experience",
        r"experience\s*of\s*(\d+(?:\.\d+)?)\+?\s*years?",
        r"over\s*(\d+(?:\.\d+)?)\+?\s*years?",
        r"more\s*than\s*(\d+(?:\.\d+)?)\+?\s*years?",
        r"(\d+(?:\.\d+)?)\+?\s*سنوات?\s*خبرة",
        r"خبرة\s*(\d+(?:\.\d+)?)\+?\s*سنوات?",
    ]

    matches: list[float] = []

    for pattern in patterns:
        for match in re.findall(pattern, text, re.IGNORECASE):
            try:
                matches.append(float(match))
            except ValueError:
                continue

    if not matches:
        return None

    return max(matches)


def _extract_experience_from_date_ranges(text: str) -> float | None:
    """
    Estimate experience from date ranges.
    """
    total_months = 0

    total_months += _extract_month_year_ranges(text)
    total_months += _extract_year_only_ranges(text)

    if total_months <= 0:
        return None

    years = total_months / 12

    return round(years, 1)


def _extract_month_year_ranges(text: str) -> int:
    """
    Extract ranges like:
    January 2020 - March 2023
    Jan 2020 - Present
    """
    current_date = datetime.now()

    pattern = (
        r"\b("
        r"jan(?:uary)?|feb(?:ruary)?|mar(?:ch)?|apr(?:il)?|may|"
        r"jun(?:e)?|jul(?:y)?|aug(?:ust)?|sep(?:t|tember)?|"
        r"oct(?:ober)?|nov(?:ember)?|dec(?:ember)?"
        r")\s+(\d{4})\s*[-–—to]+\s*"
        r"("
        r"present|current|now|"
        r"jan(?:uary)?|feb(?:ruary)?|mar(?:ch)?|apr(?:il)?|may|"
        r"jun(?:e)?|jul(?:y)?|aug(?:ust)?|sep(?:t|tember)?|"
        r"oct(?:ober)?|nov(?:ember)?|dec(?:ember)?"
        r")?\s*(\d{4})?"
    )

    matches = re.findall(pattern, text, re.IGNORECASE)
    total_months = 0

    for start_month, start_year, end_month, end_year in matches:
        start_month_number = MONTH_MAP.get(start_month.lower())
        start_year_number = int(start_year)

        if not start_month_number:
            continue

        if end_month.lower() in {"present", "current", "now"}:
            end_month_number = current_date.month
            end_year_number = current_date.year
        else:
            end_month_number = MONTH_MAP.get(end_month.lower()) if end_month else None
            end_year_number = int(end_year) if end_year else None

        if not end_month_number or not end_year_number:
            continue

        months = (
            (end_year_number - start_year_number) * 12
            + (end_month_number - start_month_number)
        )

        if 0 <= months <= 600:
            total_months += months

    return total_months


def _extract_year_only_ranges(text: str) -> int:
    """
    Extract ranges like:
    2020 - 2024
    2021 - Present
    """
    current_year = datetime.now().year

    pattern = r"\b(19\d{2}|20\d{2})\s*[-–—to]+\s*(present|current|now|19\d{2}|20\d{2})\b"

    matches = re.findall(pattern, text, re.IGNORECASE)
    total_months = 0

    for start_year, end_year in matches:
        start_year_number = int(start_year)

        if end_year.lower() in {"present", "current", "now"}:
            end_year_number = current_year
        else:
            end_year_number = int(end_year)

        years = end_year_number - start_year_number

        if 0 <= years <= 50:
            total_months += years * 12

    return total_months


def extract_education(text: str) -> str:
    """
    Extract highest education level.
    """
    normalized_text = _normalize_text(text)

    for item in EDUCATION_LEVELS:
        for keyword in item["keywords"]:
            if keyword in normalized_text:
                return item["level"]

    engineering_degrees = [
        "electrical engineering",
        "mechanical engineering",
        "civil engineering",
        "software engineering",
        "computer engineering",
        "industrial engineering",
    ]

    if any(degree in normalized_text for degree in engineering_degrees):
        return "Bachelor"

    return "Unknown"


def _clean_text(text: str) -> str:
    """
    Basic text cleanup.
    """
    if not text:
        return ""

    text = text.replace("\r", "\n")
    text = re.sub(r"\n{3,}", "\n\n", text)
    text = re.sub(r"[ \t]+", " ", text)

    return text.strip()


def _normalize_text(text: str) -> str:
    """
    Normalize English and Arabic text.
    """
    text = str(text).lower()

    replacements = {
        "أ": "ا",
        "إ": "ا",
        "آ": "ا",
        "ة": "ه",
        "ى": "ي",
        "ؤ": "و",
        "ئ": "ي",
    }

    for old, new in replacements.items():
        text = text.replace(old, new)

    text = re.sub(r"\s+", " ", text)

    return text.strip()


def _empty_ner_result() -> dict[str, Any]:
    """
    Fallback result if NER fails.
    """
    return {
        "all_skills": [],
        "categorized": {},
        "skills_count": 0,
        "skill_scores": {},
        "category_scores": {},
        "overall_skill_score": 0.0,
        "required_skills_score": None,
        "matched_required_skills": [],
        "missing_required_skills": [],
        "top_category": "unknown",
    }