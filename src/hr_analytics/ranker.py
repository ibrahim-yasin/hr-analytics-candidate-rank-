"""
Professional Candidate Ranking Engine

Ranks candidates based on:
- Required skills match
- Job description skill overlap
- Experience years
- Education level
- Job title / category relevance
- Skill extraction confidence

Includes:
- Hard role filter: prevents unrelated professions from appearing
- Hard experience filter: excludes candidates below minimum experience
- Strict mismatch penalty as backup
"""

from __future__ import annotations

import json
import re
from typing import Any


WEIGHTS = {
    "required_skills": 50,
    "jd_skill_overlap": 20,
    "experience": 15,
    "education": 5,
    "category_title": 8,
    "skill_confidence": 2,
}


EDUCATION_SCORE = {
    "PhD": 100,
    "Master": 90,
    "Bachelor": 75,
    "Diploma": 55,
    "Unknown": 35,
    None: 35,
}


SKILL_ALIASES = {
    "excel": "microsoft excel",
    "ms excel": "microsoft excel",
    "powerbi": "power bi",

    "accountant": "accounting",
    "cost accountant": "cost accounting",
    "costing": "cost accounting",

    "ap": "accounts payable",
    "a/p": "accounts payable",
    "payables": "accounts payable",

    "ar": "accounts receivable",
    "a/r": "accounts receivable",
    "receivables": "accounts receivable",

    "gl": "general ledger",
    "ledger": "general ledger",

    "journal entry": "journal entries",
    "financial statement": "financial statements",
    "financial reports": "financial reporting",
    "bank rec": "bank reconciliation",

    "taxation": "tax",
    "tax prep": "tax preparation",

    "accounting system": "accounting software",
    "accounting systems": "accounting software",

    "payroll": "payroll processing",
    "payroll support": "payroll processing",
    "payroll coordination": "payroll processing",

    "labor law awareness": "labor law",
    "ats": "applicant tracking systems",
    "applicant tracking system": "applicant tracking systems",

    "problem-solving": "problem solving",

    "ml": "machine learning",
    "ai": "artificial intelligence",
    "sklearn": "scikit-learn",

    "tcp ip": "tcp/ip",
    "tcp-ip": "tcp/ip",
    "virtual private network": "vpn",
    "virtual private networks": "vpn",
    "vlans": "vlan",
    "firewalls": "firewall",
    "switches": "switching",
    "routers": "routing",
    "network troubleshooting": "troubleshooting",
}


STOP_WORDS = {
    "the", "and", "or", "to", "of", "in", "on", "for", "with", "a", "an",
    "is", "are", "as", "by", "from", "this", "that", "will", "be",
    "candidate", "candidates", "job", "role", "position", "required",
    "preferred", "must", "should", "years", "experience", "skills",
    "مهارات", "خبرة", "مطلوب", "وظيفة", "مرشح", "المرشح",
}


ROLE_KEYWORDS = {
    "accounting": {
        "accountant",
        "accounting",
        "bookkeeping",
        "financial reporting",
        "accounts payable",
        "accounts receivable",
        "tax",
        "tax preparation",
        "budgeting",
        "general ledger",
        "quickbooks",
        "erp",
        "auditor",
        "financial analyst",
        "cost accounting",
    },

    "hr": {
        "hr",
        "human resources",
        "recruitment",
        "talent acquisition",
        "onboarding",
        "employee relations",
        "payroll support",
        "hr documentation",
        "labor law",
    },

    "network": {
        "network",
        "networking",
        "network engineer",
        "routing",
        "switching",
        "lan",
        "wan",
        "tcp/ip",
        "vlan",
        "vpn",
        "cisco",
        "firewall",
        "network security",
        "wireshark",
        "technical support",
    },

    "software": {
        "software",
        "developer",
        "backend",
        "frontend",
        "full stack",
        "python",
        "fastapi",
        "django",
        "react",
        "javascript",
        "typescript",
        "sql",
        "api",
    },

    "design": {
        "designer",
        "design",
        "ui",
        "ux",
        "figma",
        "branding",
        "photoshop",
        "illustrator",
    },

    "engineering": {
        "engineer",
        "engineering",
        "civil",
        "mechanical",
        "electrical",
        "site engineer",
        "hvac",
        "autocad",
        "maintenance",
    },
}


ROLE_ALLOWED_KEYWORDS = {
    "accounting": {
        "accountant",
        "accounting",
        "tax accountant",
        "cost accountant",
        "senior accountant",
        "auditor",
        "financial analyst",
        "financial accounting",
        "cost accounting",
        "bookkeeping",
        "accounts payable",
        "accounts receivable",
        "financial reporting",
        "general ledger",
        "journal entries",
        "financial statements",
        "tax",
        "tax preparation",
        "budgeting",
        "bank reconciliation",
        "erp",
        "quickbooks",
        "accounting software",
        "payroll processing",
    },

    "hr": {
        "hr",
        "human resources",
        "recruitment",
        "talent acquisition",
        "onboarding",
        "employee relations",
        "hr generalist",
        "hr specialist",
        "recruitment coordinator",
        "hr business partner",
        "hr documentation",
        "labor law",
    },

    "network": {
        "network",
        "networking",
        "network engineer",
        "routing",
        "switching",
        "lan",
        "wan",
        "tcp/ip",
        "vlan",
        "vpn",
        "cisco",
        "firewall",
        "network security",
        "wireshark",
        "technical support",
        "network monitoring",
    },

    "software": {
        "software",
        "developer",
        "backend",
        "frontend",
        "full stack",
        "python",
        "fastapi",
        "django",
        "react",
        "javascript",
        "typescript",
        "api",
        "sql",
    },

    "design": {
        "designer",
        "design",
        "ui",
        "ux",
        "figma",
        "branding",
        "photoshop",
        "illustrator",
        "wireframing",
        "prototyping",
    },

    "engineering": {
        "engineer",
        "engineering",
        "civil",
        "mechanical",
        "electrical",
        "site engineer",
        "hvac",
        "autocad",
        "maintenance",
        "power systems",
    },
}


ROLE_STRONG_SIGNALS = {
    "accounting": {
        "accountant",
        "accounting",
        "tax accountant",
        "cost accountant",
        "senior accountant",
        "auditor",
        "financial analyst",
    },

    "hr": {
        "hr",
        "human resources",
        "hr specialist",
        "hr generalist",
        "recruitment coordinator",
        "talent acquisition",
        "hr business partner",
    },

    "network": {
        "network engineer",
        "networking",
        "network infrastructure",
        "cisco",
        "routing",
        "switching",
        "firewall",
        "network security",
    },

    "software": {
        "software engineer",
        "developer",
        "backend developer",
        "frontend developer",
        "full stack developer",
    },

    "design": {
        "designer",
        "ui designer",
        "ux designer",
        "product designer",
        "brand designer",
    },

    "engineering": {
        "engineer",
        "site engineer",
        "mechanical engineer",
        "civil engineer",
        "electrical engineer",
        "hvac engineer",
    },
}


UNRELATED_CATEGORIES_BY_ROLE = {
    "accounting": {
        "hr",
        "engineering",
        "design",
        "programming",
        "software",
        "it_networking",
        "networking",
    },

    "hr": {
        "accounting",
        "engineering",
        "design",
        "programming",
        "software",
        "it_networking",
        "networking",
    },

    "network": {
        "accounting",
        "hr",
        "design",
        "finance",
        "financial",
        "marketing",
        "sales",
    },

    "software": {
        "accounting",
        "hr",
        "design",
        "engineering",
    },

    "design": {
        "accounting",
        "hr",
        "engineering",
        "it_networking",
        "networking",
    },

    "engineering": {
        "accounting",
        "hr",
        "design",
        "programming",
        "software",
    },
}


def rank_candidates(
    candidates: list[dict[str, Any]],
    job_description: str,
    required_skills: list[str] | None = None,
    min_experience: int | float = 0,
) -> list[dict[str, Any]]:
    """
    Rank candidates against a job description.

    Hard filters:
    - Excludes candidates below minimum experience.
    - Excludes unrelated professions based on target role.
    """
    if not candidates:
        return []

    normalized_jd = normalize_text(job_description)
    jd_keywords = extract_keywords(normalized_jd)
    normalized_required_skills = normalize_skills(required_skills or [])

    target_role = detect_target_role(
        job_description=job_description,
        required_skills=normalized_required_skills,
    )

    scored_candidates: list[dict[str, Any]] = []

    for candidate in candidates:
        if not isinstance(candidate, dict):
            continue

        if not passes_min_experience(candidate, min_experience):
            continue

        if not is_candidate_allowed_for_role(candidate, target_role):
            continue

        score_result = calculate_candidate_score(
            candidate=candidate,
            normalized_jd=normalized_jd,
            jd_keywords=jd_keywords,
            required_skills=normalized_required_skills,
            min_experience=float(min_experience or 0),
            target_role=target_role,
        )

        scored_candidates.append({
            **candidate,
            **score_result,
        })

    ranked = sorted(
        scored_candidates,
        key=lambda item: (
            item.get("total_score", 0),
            item.get("required_skills_score", 0),
            item.get("skill_score", 0),
            item.get("category_title_score", 0),
        ),
        reverse=True,
    )

    for index, candidate in enumerate(ranked, start=1):
        candidate["rank"] = index

    return ranked


def calculate_candidate_score(
    candidate: dict[str, Any],
    normalized_jd: str,
    jd_keywords: set[str],
    required_skills: list[str],
    min_experience: float,
    target_role: str,
) -> dict[str, Any]:
    candidate_skills = normalize_skills(candidate.get("skills", []))
    job_title = normalize_text(candidate.get("job_title", ""))
    top_category = normalize_text(candidate.get("top_category", ""))

    required_result = score_required_skills(
        candidate_skills=candidate_skills,
        required_skills=required_skills,
    )

    jd_skill_score = score_jd_skill_overlap(
        candidate_skills=candidate_skills,
        normalized_jd=normalized_jd,
        jd_keywords=jd_keywords,
    )

    experience_score = score_experience(
        experience_years=safe_float(candidate.get("experience_years")),
        min_experience=min_experience,
    )

    education_score = score_education(candidate.get("education_level"))

    category_title_score = score_category_and_title(
        job_title=job_title,
        top_category=top_category,
        normalized_jd=normalized_jd,
        jd_keywords=jd_keywords,
    )

    skill_confidence_score = score_skill_confidence(candidate)

    total_score = weighted_total({
        "required_skills": required_result["score"],
        "jd_skill_overlap": jd_skill_score,
        "experience": experience_score,
        "education": education_score,
        "category_title": category_title_score,
        "skill_confidence": skill_confidence_score,
    })

    total_score, penalty_reason = apply_role_mismatch_penalty(
        total_score=total_score,
        target_role=target_role,
        candidate_skills=candidate_skills,
        job_title=job_title,
        top_category=top_category,
        required_skills_score=required_result["score"],
        jd_skill_score=jd_skill_score,
    )

    status = get_final_status(total_score)
    recommendation = get_recommendation(total_score)

    explanation = build_explanation(
        total_score=total_score,
        matched_required=required_result["matched"],
        missing_required=required_result["missing"],
        experience_years=safe_float(candidate.get("experience_years")),
        min_experience=min_experience,
        education_level=candidate.get("education_level", "Unknown"),
        job_title=candidate.get("job_title"),
        top_category=candidate.get("top_category"),
        penalty_reason=penalty_reason,
    )

    return {
        "skill_score": round(jd_skill_score, 2),
        "required_skills_score": round(required_result["score"], 2),
        "experience_score": round(experience_score, 2),
        "education_score": round(education_score, 2),
        "category_title_score": round(category_title_score, 2),
        "skill_confidence_score": round(skill_confidence_score, 2),
        "total_score": round(total_score, 2),
        "matched_required_skills": required_result["matched"],
        "missing_required_skills": required_result["missing"],
        "final_status": status,
        "recommendation": recommendation,
        "explanation": explanation,
    }


def detect_target_role(
    job_description: str,
    required_skills: list[str],
) -> str:
    text = normalize_text(job_description + " " + " ".join(required_skills))

    role_scores: dict[str, int] = {}

    for role, keywords in ROLE_KEYWORDS.items():
        role_scores[role] = sum(
            1 for keyword in keywords
            if contains_phrase(text, keyword)
        )

    accounting_signals = {
        "accountant",
        "accounting",
        "bookkeeping",
        "financial reporting",
        "accounts payable",
        "accounts receivable",
        "tax preparation",
        "budgeting",
        "general ledger",
        "quickbooks",
        "erp",
    }

    if any(contains_phrase(text, signal) for signal in accounting_signals):
        role_scores["accounting"] = role_scores.get("accounting", 0) + 10

    best_role = max(role_scores.items(), key=lambda item: item[1])

    if best_role[1] == 0:
        return "general"

    return best_role[0]


def passes_min_experience(
    candidate: dict[str, Any],
    min_experience: int | float,
) -> bool:
    """
    If min_experience is 3, candidates with 0, 1, or 2 years are excluded.
    """
    min_exp = safe_float(min_experience)

    if min_exp <= 0:
        return True

    candidate_exp = safe_float(candidate.get("experience_years"))

    return candidate_exp >= min_exp


def is_candidate_allowed_for_role(
    candidate: dict[str, Any],
    target_role: str,
) -> bool:
    """
    Hard role filter.
    """
    if target_role == "general":
        return True

    profile_text = build_candidate_profile_text(candidate)

    allowed_keywords = ROLE_ALLOWED_KEYWORDS.get(target_role, set())
    strong_signals = ROLE_STRONG_SIGNALS.get(target_role, set())

    if not allowed_keywords:
        return True

    strong_match_count = sum(
        1 for keyword in strong_signals
        if contains_phrase(profile_text, keyword)
    )

    allowed_match_count = sum(
        1 for keyword in allowed_keywords
        if contains_phrase(profile_text, keyword)
    )

    top_category = normalize_text(candidate.get("top_category", ""))
    unrelated_categories = UNRELATED_CATEGORIES_BY_ROLE.get(target_role, set())

    is_unrelated_category = any(
        contains_phrase(top_category, category)
        for category in unrelated_categories
    )

    if strong_match_count >= 1:
        return True

    if allowed_match_count >= 3:
        return True

    if is_unrelated_category:
        return False

    return allowed_match_count >= 2


def build_candidate_profile_text(candidate: dict[str, Any]) -> str:
    parts = [
        str(candidate.get("file_name", "")),
        str(candidate.get("candidate_name", "")),
        str(candidate.get("job_title", "")),
        str(candidate.get("top_category", "")),
        " ".join(safe_list(candidate.get("skills", []))),
        str(candidate.get("text", ""))[:1500],
    ]

    return normalize_text(" ".join(parts))


def apply_role_mismatch_penalty(
    total_score: float,
    target_role: str,
    candidate_skills: list[str],
    job_title: str,
    top_category: str,
    required_skills_score: float,
    jd_skill_score: float,
) -> tuple[float, str | None]:
    if target_role == "general":
        return total_score, None

    candidate_profile_text = normalize_text(
        " ".join(candidate_skills) + " " + job_title + " " + top_category
    )

    role_keywords = ROLE_KEYWORDS.get(target_role, set())
    role_match_count = sum(
        1 for keyword in role_keywords
        if contains_phrase(candidate_profile_text, keyword)
    )

    unrelated_categories = UNRELATED_CATEGORIES_BY_ROLE.get(target_role, set())
    is_unrelated_category = any(
        contains_phrase(top_category, category)
        for category in unrelated_categories
    )

    has_no_required_match = required_skills_score == 0
    has_weak_jd_match = jd_skill_score < 20
    has_weak_role_match = role_match_count == 0

    if has_no_required_match and has_weak_role_match:
        return min(total_score, 20.0), (
            f"Strong penalty applied: candidate has no required skills "
            f"and no clear match for target role '{target_role}'."
        )

    if has_no_required_match and has_weak_jd_match:
        return min(total_score, 30.0), (
            "Penalty applied: candidate has no required skills match "
            "and weak job description overlap."
        )

    if is_unrelated_category and required_skills_score < 30:
        return min(total_score, 35.0), (
            f"Penalty applied: detected category '{top_category}' is not aligned "
            f"with target role '{target_role}'."
        )

    return total_score, None


def score_required_skills(
    candidate_skills: list[str],
    required_skills: list[str],
) -> dict[str, Any]:
    if not required_skills:
        return {
            "score": 70.0 if candidate_skills else 0.0,
            "matched": [],
            "missing": [],
        }

    candidate_set = set(candidate_skills)
    matched = []
    missing = []

    for required_skill in required_skills:
        if skill_matches(required_skill, candidate_set):
            matched.append(required_skill)
        else:
            missing.append(required_skill)

    score = (len(matched) / len(required_skills)) * 100

    return {
        "score": round(score, 2),
        "matched": matched,
        "missing": missing,
    }


def score_jd_skill_overlap(
    candidate_skills: list[str],
    normalized_jd: str,
    jd_keywords: set[str],
) -> float:
    if not candidate_skills or not normalized_jd:
        return 0.0

    matched = 0

    for skill in candidate_skills:
        skill_tokens = set(skill.split())

        phrase_match = contains_phrase(normalized_jd, skill)
        token_match = (
            bool(skill_tokens & jd_keywords)
            if len(skill_tokens) > 1
            else skill in jd_keywords
        )

        if phrase_match or token_match:
            matched += 1

    denominator = min(max(len(candidate_skills), 1), 12)

    return round(min((matched / denominator) * 100, 100), 2)


def score_experience(
    experience_years: float,
    min_experience: float,
) -> float:
    experience_years = safe_float(experience_years)
    min_experience = safe_float(min_experience)

    if min_experience <= 0:
        if experience_years >= 5:
            return 100.0
        if experience_years >= 3:
            return 85.0
        if experience_years >= 1:
            return 65.0
        if experience_years > 0:
            return 45.0
        return 20.0

    if experience_years >= min_experience + 5:
        return 100.0

    if experience_years >= min_experience + 2:
        return 90.0

    if experience_years >= min_experience:
        return 80.0

    return 0.0


def score_education(education_level: str | None) -> float:
    if not education_level:
        return EDUCATION_SCORE["Unknown"]

    normalized = str(education_level).strip()

    return float(EDUCATION_SCORE.get(normalized, EDUCATION_SCORE["Unknown"]))


def score_category_and_title(
    job_title: str,
    top_category: str,
    normalized_jd: str,
    jd_keywords: set[str],
) -> float:
    score = 0.0

    if job_title:
        title_keywords = extract_keywords(job_title)
        title_overlap = title_keywords & jd_keywords

        if contains_phrase(normalized_jd, job_title):
            score += 60

        if title_keywords:
            score += min((len(title_overlap) / len(title_keywords)) * 40, 40)

    if top_category:
        category_keywords = extract_keywords(top_category)
        category_overlap = category_keywords & jd_keywords

        if contains_phrase(normalized_jd, top_category):
            score += 30

        if category_keywords:
            score += min((len(category_overlap) / len(category_keywords)) * 30, 30)

    return round(min(score, 100), 2)


def score_skill_confidence(candidate: dict[str, Any]) -> float:
    skill_scores = candidate.get("skill_scores")

    if isinstance(skill_scores, dict) and skill_scores:
        values = [safe_float(value) for value in skill_scores.values()]
        return round(sum(values) / len(values), 2)

    skills_count = safe_float(candidate.get("skills_count"))

    if skills_count >= 12:
        return 100.0

    return round(min((skills_count / 12) * 100, 100), 2)


def weighted_total(scores: dict[str, float]) -> float:
    total = 0.0

    for key, weight in WEIGHTS.items():
        component_score = safe_float(scores.get(key))
        total += component_score * (weight / 100)

    return round(total, 2)


def skill_matches(required_skill: str, candidate_skills: set[str]) -> bool:
    required_skill = canonicalize_skill(required_skill)

    if required_skill in candidate_skills:
        return True

    for candidate_skill in candidate_skills:
        if required_skill == candidate_skill:
            return True

        if contains_phrase(candidate_skill, required_skill):
            return True

        if contains_phrase(required_skill, candidate_skill) and len(candidate_skill) >= 4:
            return True

    return False


def normalize_skills(skills: Any) -> list[str]:
    raw_skills = safe_list(skills)
    normalized = []

    for skill in raw_skills:
        clean_skill = canonicalize_skill(skill)

        if clean_skill:
            normalized.append(clean_skill)

    return sorted(set(normalized))


def canonicalize_skill(skill: str) -> str:
    normalized = normalize_text(skill)

    if normalized in SKILL_ALIASES:
        return SKILL_ALIASES[normalized]

    return normalized


def contains_phrase(text: str, phrase: str) -> bool:
    text = normalize_text(text)
    phrase = normalize_text(phrase)

    if not text or not phrase:
        return False

    pattern = rf"(?<![a-z0-9+#./-]){re.escape(phrase)}(?![a-z0-9+#./-])"

    return bool(re.search(pattern, text))


def extract_keywords(text: str) -> set[str]:
    normalized = normalize_text(text)
    words = re.findall(r"[a-zA-Z0-9+#/.-]+|[\u0600-\u06FF]+", normalized)

    return {
        word
        for word in words
        if len(word) > 2 and word not in STOP_WORDS
    }


def normalize_text(text: Any) -> str:
    if text is None:
        return ""

    text = str(text).lower()

    arabic_replacements = {
        "أ": "ا",
        "إ": "ا",
        "آ": "ا",
        "ة": "ه",
        "ى": "ي",
        "ؤ": "و",
        "ئ": "ي",
    }

    for old, new in arabic_replacements.items():
        text = text.replace(old, new)

    replacements = {
        "c plus plus": "c++",
        "c sharp": "c#",
        "node js": "node.js",
        "next js": "next.js",
        "express js": "express.js",
        "powerbi": "power bi",
        "scikit learn": "scikit-learn",
        "tcp ip": "tcp/ip",
        "tcp-ip": "tcp/ip",
    }

    for old, new in replacements.items():
        text = text.replace(old, new)

    text = re.sub(r"[^a-z0-9\u0600-\u06FF\s+#/.\-]", " ", text)
    text = re.sub(r"\s+", " ", text)

    return text.strip()


def get_final_status(total_score: float) -> str:
    if total_score >= 85:
        return "Strong Match"

    if total_score >= 70:
        return "Good Match"

    if total_score >= 55:
        return "Potential Match"

    return "Weak Match"


def get_recommendation(total_score: float) -> str:
    if total_score >= 85:
        return "Shortlist for interview"

    if total_score >= 70:
        return "Consider for interview"

    if total_score >= 55:
        return "Review manually"

    return "Not recommended"


def build_explanation(
    total_score: float,
    matched_required: list[str],
    missing_required: list[str],
    experience_years: float,
    min_experience: float,
    education_level: str | None,
    job_title: str | None,
    top_category: str | None,
    penalty_reason: str | None = None,
) -> str:
    parts = []

    if matched_required:
        parts.append(f"Matched required skills: {', '.join(matched_required)}.")

    if missing_required:
        parts.append(f"Missing required skills: {', '.join(missing_required)}.")

    if min_experience > 0:
        parts.append(
            f"Experience meets requirement: {experience_years} years "
            f"against minimum {min_experience}."
        )
    else:
        parts.append(f"Detected experience: {experience_years} years.")

    parts.append(f"Education level: {education_level or 'Unknown'}.")

    if job_title:
        parts.append(f"Job title detected: {job_title}.")

    if top_category:
        parts.append(f"Top category: {top_category}.")

    if penalty_reason:
        parts.append(penalty_reason)

    parts.append(f"Final score: {round(total_score, 2)}/100.")

    return " ".join(parts)


def safe_float(value: Any, default: float = 0.0) -> float:
    try:
        if value is None or value == "":
            return default

        return float(value)

    except (TypeError, ValueError):
        return default


def safe_list(value: Any) -> list[str]:
    if value is None:
        return []

    if isinstance(value, list):
        return [
            str(item).strip()
            for item in value
            if str(item).strip()
        ]

    if isinstance(value, tuple | set):
        return [
            str(item).strip()
            for item in value
            if str(item).strip()
        ]

    if isinstance(value, str):
        value = value.strip()

        if not value:
            return []

        try:
            parsed = json.loads(value)
            if isinstance(parsed, list):
                return [
                    str(item).strip()
                    for item in parsed
                    if str(item).strip()
                ]
        except json.JSONDecodeError:
            pass

        return [
            item.strip()
            for item in value.split(",")
            if item.strip()
        ]

    return []
