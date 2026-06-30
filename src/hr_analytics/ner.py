"""
Professional Skill Extraction + Scoring

Features:
- spaCy PhraseMatcher
- Regex exact matching
- Synonyms / aliases normalization
- Category scoring
- Per-skill confidence score
- Required skills matching score
"""

from __future__ import annotations

import logging
import re
from collections import defaultdict
from typing import Any

import spacy
from spacy.language import Language
from spacy.matcher import PhraseMatcher


logger = logging.getLogger(__name__)


# ─── Load spaCy safely ─────────────────────────────────────
def load_spacy_model() -> Language | None:
    """
    Load the best available spaCy English model.
    """
    model_names = [
        "en_core_web_lg",
        "en_core_web_md",
        "en_core_web_sm",
    ]

    for model_name in model_names:
        try:
            nlp_model = spacy.load(model_name)
            logger.info("spaCy model loaded: %s", model_name)
            return nlp_model
        except OSError:
            continue

    logger.warning(
        "No spaCy English model found. Run: python -m spacy download en_core_web_lg"
    )
    return None


nlp = load_spacy_model()


# ─── Skill Knowledge Base ──────────────────────────────────
SKILLS_KB: dict[str, list[str]] = {
    "programming": [
        "python",
        "java",
        "javascript",
        "typescript",
        "sql",
        "c++",
        "c#",
        "php",
        "html",
        "css",
    ],
    "ai_ml": [
        "artificial intelligence",
        "machine learning",
        "deep learning",
        "natural language processing",
        "nlp",
        "large language models",
        "llm",
        "rag",
        "computer vision",
        "classification",
        "regression",
    ],
    "frameworks": [
        "pytorch",
        "tensorflow",
        "scikit-learn",
        "fastapi",
        "django",
        "flask",
        "react",
        "next.js",
        "node.js",
        "express.js",
    ],
    "data": [
        "pandas",
        "numpy",
        "data analysis",
        "data visualization",
        "power bi",
        "tableau",
        "excel",
        "microsoft excel",
        "etl",
        "dashboarding",
    ],
    "databases": [
        "mysql",
        "postgresql",
        "sqlite",
        "mongodb",
        "neo4j",
        "weaviate",
        "redis",
    ],
    "it_networking": [
        "technical support",
        "troubleshooting",
        "networking",
        "routing",
        "switching",
        "vlans",
        "vpn",
        "firewall",
        "windows server",
        "linux",
        "active directory",
    ],
    "engineering": [
        "electrical engineering",
        "mechanical engineering",
        "civil engineering",
        "power systems",
        "solar energy",
        "autocad",
        "matlab",
        "plc",
        "maintenance",
    ],
    "design": [
        "graphic design",
        "ui design",
        "ux design",
        "figma",
        "adobe photoshop",
        "adobe illustrator",
        "adobe xd",
        "branding",
        "wireframing",
        "prototyping",
    ],
    "accounting": [
        "accounting",
        "bookkeeping",
        "financial reporting",
        "accounts payable",
        "accounts receivable",
        "payroll",
        "tax",
        "budgeting",
        "quickbooks",
        "erp",
    ],
    "hr": [
        "recruitment",
        "cv screening",
        "interview coordination",
        "onboarding",
        "employee relations",
        "hr documentation",
        "attendance management",
        "payroll support",
        "payroll coordination",
        "labor law",
        "compensation and benefits",
        "applicant tracking systems",
        "ats",
        "employee engagement",
        "conflict resolution",
        "workforce planning",
        "hr policy development",
    ],
    "soft_skills": [
        "leadership",
        "communication",
        "problem solving",
        "teamwork",
        "time management",
        "critical thinking",
        "confidentiality",
        "attention to detail",
    ],
}


# ─── Aliases / Synonyms ────────────────────────────────────
ALIASES: dict[str, str] = {
    "ml": "machine learning",
    "ai": "artificial intelligence",
    "artificial intelligence ai": "artificial intelligence",
    "natural language processing": "nlp",
    "large language model": "llm",
    "large language models": "llm",
    "retrieval augmented generation": "rag",
    "sklearn": "scikit-learn",
    "scikit learn": "scikit-learn",
    "powerbi": "power bi",
    "ms excel": "microsoft excel",
    "excel": "microsoft excel",
    "applicant tracking system": "applicant tracking systems",
    "applicant tracking systems ats": "applicant tracking systems",
    "ats system": "applicant tracking systems",
    "payroll": "payroll support",
    "compensation benefits": "compensation and benefits",
    "employee engagement programs": "employee engagement",
    "hr policies": "hr policy development",
    "labor law awareness": "labor law",
    "problem-solving": "problem solving",
    "problem solving skills": "problem solving",
}


# ─── Flatten KB ────────────────────────────────────────────
ALL_SKILLS: dict[str, str] = {
    skill: category
    for category, skills in SKILLS_KB.items()
    for skill in skills
}

CANONICAL_SKILLS = set(ALL_SKILLS.keys())


# ─── Phrase Matcher ────────────────────────────────────────
matcher: PhraseMatcher | None = None

if nlp is not None:
    matcher = PhraseMatcher(nlp.vocab, attr="LOWER")
    patterns = [nlp.make_doc(skill) for skill in ALL_SKILLS.keys()]
    matcher.add("SKILLS", patterns)


# ─── Public Function ───────────────────────────────────────
def extract_skills_ner(
    text: str,
    required_skills: list[str] | None = None,
) -> dict[str, Any]:
    """
    Extract skills from CV text and calculate accurate scores.

    Args:
        text: CV text.
        required_skills: Optional list of required skills from job description.

    Returns:
        Dictionary with extracted skills and scoring.
    """
    normalized_text = normalize_text(text)

    if not normalized_text:
        return _empty_result(required_skills)

    skill_evidence: dict[str, dict[str, Any]] = defaultdict(
        lambda: {
            "category": None,
            "evidence": set(),
            "mentions": 0,
            "score": 0.0,
        }
    )

    # 1) Exact regex matching
    _extract_by_regex(normalized_text, skill_evidence)

    # 2) PhraseMatcher matching
    _extract_by_phrase_matcher(normalized_text, skill_evidence)

    # 3) Alias matching
    _extract_by_aliases(normalized_text, skill_evidence)

    # 4) Section boost
    _apply_section_boost(normalized_text, skill_evidence)

    # 5) Calculate final per-skill scores
    skill_scores = _calculate_skill_scores(skill_evidence)

    categorized = _categorize_skills(skill_evidence)
    category_scores = _calculate_category_scores(categorized, skill_scores)

    all_skills = sorted(skill_scores.keys())

    required_match = _calculate_required_skills_score(
        found_skills=all_skills,
        required_skills=required_skills,
    )

    extraction_confidence = _calculate_extraction_confidence(skill_scores)
    coverage_score = _calculate_coverage_score(len(all_skills))

    if required_skills:
        overall_skill_score = required_match["required_skills_score"]
    else:
        overall_skill_score = round((extraction_confidence * 0.7) + (coverage_score * 0.3), 2)

    return {
        "all_skills": all_skills,
        "categorized": categorized,
        "skills_count": len(all_skills),
        "skill_scores": skill_scores,
        "category_scores": category_scores,
        "extraction_confidence": extraction_confidence,
        "coverage_score": coverage_score,
        "overall_skill_score": overall_skill_score,
        "required_skills_score": required_match["required_skills_score"],
        "matched_required_skills": required_match["matched_required_skills"],
        "missing_required_skills": required_match["missing_required_skills"],
        "top_category": _get_top_category_by_score(category_scores),
    }


# ─── Extraction Methods ────────────────────────────────────
def _extract_by_regex(
    text: str,
    skill_evidence: dict[str, dict[str, Any]],
) -> None:
    """
    High precision exact matching using regex.
    """
    for skill, category in ALL_SKILLS.items():
        count = _count_phrase_occurrences(text, skill)

        if count > 0:
            _add_skill_evidence(
                skill_evidence=skill_evidence,
                skill=skill,
                category=category,
                evidence_type="exact_match",
                mentions=count,
            )


def _extract_by_phrase_matcher(
    text: str,
    skill_evidence: dict[str, dict[str, Any]],
) -> None:
    """
    spaCy PhraseMatcher matching.
    """
    if nlp is None or matcher is None:
        return

    doc = nlp(text)
    matches = matcher(doc)

    for _, start, end in matches:
        matched_text = doc[start:end].text.lower().strip()
        canonical_skill = canonicalize_skill(matched_text)

        if canonical_skill in ALL_SKILLS:
            _add_skill_evidence(
                skill_evidence=skill_evidence,
                skill=canonical_skill,
                category=ALL_SKILLS[canonical_skill],
                evidence_type="phrase_matcher",
                mentions=1,
            )


def _extract_by_aliases(
    text: str,
    skill_evidence: dict[str, dict[str, Any]],
) -> None:
    """
    Match aliases and map them to canonical skills.
    """
    for alias, canonical_skill in ALIASES.items():
        count = _count_phrase_occurrences(text, alias)

        if count > 0 and canonical_skill in ALL_SKILLS:
            _add_skill_evidence(
                skill_evidence=skill_evidence,
                skill=canonical_skill,
                category=ALL_SKILLS[canonical_skill],
                evidence_type="alias_match",
                mentions=count,
            )


def _apply_section_boost(
    text: str,
    skill_evidence: dict[str, dict[str, Any]],
) -> None:
    """
    Boost skills if they appear near strong CV sections.
    """
    skill_section_patterns = [
        r"\bskills\b",
        r"\btechnical skills\b",
        r"\bcore competencies\b",
        r"\bexpertise\b",
        r"\btools\b",
        r"\btechnologies\b",
    ]

    has_skill_section = any(re.search(pattern, text) for pattern in skill_section_patterns)

    if not has_skill_section:
        return

    for skill in skill_evidence:
        skill_evidence[skill]["evidence"].add("skill_section")


# ─── Scoring ───────────────────────────────────────────────
def _calculate_skill_scores(
    skill_evidence: dict[str, dict[str, Any]],
) -> dict[str, float]:
    """
    Calculate confidence score for each skill out of 100.

    Score logic:
    - exact_match: strong signal
    - phrase_matcher: strong NLP signal
    - alias_match: medium signal
    - repeated mentions: extra confidence
    - skill section: extra confidence
    """
    skill_scores: dict[str, float] = {}

    for skill, info in skill_evidence.items():
        evidence = info["evidence"]
        mentions = int(info["mentions"])

        score = 0.0

        if "exact_match" in evidence:
            score += 50

        if "phrase_matcher" in evidence:
            score += 30

        if "alias_match" in evidence:
            score += 20

        if "skill_section" in evidence:
            score += 10

        repeated_mentions_score = min(mentions * 3, 15)
        score += repeated_mentions_score

        skill_scores[skill] = round(min(score, 100), 2)

    return dict(sorted(skill_scores.items(), key=lambda item: item[1], reverse=True))


def _calculate_category_scores(
    categorized: dict[str, list[str]],
    skill_scores: dict[str, float],
) -> dict[str, float]:
    """
    Calculate category score based on skills inside each category.
    """
    category_scores: dict[str, float] = {}

    for category, skills in categorized.items():
        if not skills:
            category_scores[category] = 0.0
            continue

        total = sum(skill_scores.get(skill, 0.0) for skill in skills)
        coverage_bonus = min(len(skills) * 5, 25)

        category_scores[category] = round(min(total / len(skills) + coverage_bonus, 100), 2)

    return dict(
        sorted(category_scores.items(), key=lambda item: item[1], reverse=True)
    )


def _calculate_required_skills_score(
    found_skills: list[str],
    required_skills: list[str] | None,
) -> dict[str, Any]:
    """
    Calculate match score against required job skills.
    """
    if not required_skills:
        return {
            "required_skills_score": None,
            "matched_required_skills": [],
            "missing_required_skills": [],
        }

    normalized_required = [
        canonicalize_skill(skill)
        for skill in required_skills
        if skill and skill.strip()
    ]

    normalized_required = list(dict.fromkeys(normalized_required))
    found_set = set(found_skills)

    matched = []
    missing = []

    for required_skill in normalized_required:
        if required_skill in found_set:
            matched.append(required_skill)
        else:
            similar_skill = _find_similar_skill(required_skill, found_skills)

            if similar_skill:
                matched.append(required_skill)
            else:
                missing.append(required_skill)

    score = round((len(matched) / len(normalized_required)) * 100, 2) if normalized_required else 0

    return {
        "required_skills_score": score,
        "matched_required_skills": matched,
        "missing_required_skills": missing,
    }


def _calculate_extraction_confidence(skill_scores: dict[str, float]) -> float:
    """
    Average confidence of extracted skills.
    """
    if not skill_scores:
        return 0.0

    return round(sum(skill_scores.values()) / len(skill_scores), 2)


def _calculate_coverage_score(skills_count: int) -> float:
    """
    Reward CVs that contain a reasonable number of detected skills.

    12 skills or more = full coverage.
    """
    return round(min((skills_count / 12) * 100, 100), 2)


# ─── Helpers ───────────────────────────────────────────────
def _add_skill_evidence(
    skill_evidence: dict[str, dict[str, Any]],
    skill: str,
    category: str,
    evidence_type: str,
    mentions: int = 1,
) -> None:
    """
    Add evidence for one skill.
    """
    canonical_skill = canonicalize_skill(skill)

    skill_evidence[canonical_skill]["category"] = category
    skill_evidence[canonical_skill]["evidence"].add(evidence_type)
    skill_evidence[canonical_skill]["mentions"] += mentions


def _categorize_skills(
    skill_evidence: dict[str, dict[str, Any]],
) -> dict[str, list[str]]:
    """
    Group skills by category.
    """
    categorized: dict[str, list[str]] = defaultdict(list)

    for skill, info in skill_evidence.items():
        category = info["category"]

        if category:
            categorized[category].append(skill)

    return {
        category: sorted(list(set(skills)))
        for category, skills in categorized.items()
    }


def _get_top_category_by_score(category_scores: dict[str, float]) -> str:
    """
    Return category with highest score.
    """
    if not category_scores:
        return "unknown"

    return max(category_scores.items(), key=lambda item: item[1])[0]


def canonicalize_skill(skill: str) -> str:
    """
    Normalize skill name and map aliases to canonical skill.
    """
    normalized = normalize_text(skill)

    if normalized in ALIASES:
        return ALIASES[normalized]

    return normalized


def normalize_text(text: str) -> str:
    """
    Normalize text for skill matching.
    """
    if not text:
        return ""

    text = text.lower().strip()

    replacements = {
        "c plus plus": "c++",
        "c sharp": "c#",
        ". net": ".net",
        "node js": "node.js",
        "next js": "next.js",
        "express js": "express.js",
    }

    for old, new in replacements.items():
        text = text.replace(old, new)

    text = re.sub(r"[^a-z0-9\s\+/#.\-]", " ", text)
    text = re.sub(r"\s+", " ", text)

    return text.strip()


def _count_phrase_occurrences(text: str, phrase: str) -> int:
    """
    Count safe phrase occurrences.

    Avoids false matches like:
    - sql inside mysql
    - java inside javascript
    """
    phrase = normalize_text(phrase)

    if not phrase:
        return 0

    pattern = rf"(?<![a-z0-9+#.]){re.escape(phrase)}(?![a-z0-9+#.])"
    return len(re.findall(pattern, text))


def _find_similar_skill(
    required_skill: str,
    found_skills: list[str],
    threshold: float = 0.86,
) -> str | None:
    """
    Optional semantic fallback using spaCy vectors.

    If the loaded model has no vectors, skip similarity to avoid warnings.
    """
    if nlp is None or not found_skills:
        return None

    vectors_info = nlp.meta.get("vectors", {})
    vector_width = vectors_info.get("width", 0)

    if vector_width == 0:
        return None

    required_doc = nlp(required_skill)

    if not required_doc.has_vector:
        return None

    best_skill = None
    best_score = 0.0

    for skill in found_skills:
        skill_doc = nlp(skill)

        if not skill_doc.has_vector:
            continue

        similarity = required_doc.similarity(skill_doc)

        if similarity > best_score:
            best_score = similarity
            best_skill = skill

    if best_score >= threshold:
        return best_skill

    return None


def _empty_result(required_skills: list[str] | None = None) -> dict[str, Any]:
    """
    Empty result shape.
    """
    required_match = _calculate_required_skills_score([], required_skills)

    return {
        "all_skills": [],
        "categorized": {},
        "skills_count": 0,
        "skill_scores": {},
        "category_scores": {},
        "extraction_confidence": 0.0,
        "coverage_score": 0.0,
        "overall_skill_score": 0.0,
        "required_skills_score": required_match["required_skills_score"],
        "matched_required_skills": required_match["matched_required_skills"],
        "missing_required_skills": required_match["missing_required_skills"],
        "top_category": "unknown",
    }


# ─── Quick Test ────────────────────────────────────────────
if __name__ == "__main__":
    sample_text = """
    HR Specialist with experience in recruitment, onboarding, ATS,
    payroll coordination, employee relations, conflict resolution,
    workforce planning, Microsoft Excel, and HR documentation.
    """

    required = [
        "Recruitment",
        "Onboarding",
        "Applicant Tracking Systems",
        "Payroll Support",
        "Employee Relations",
        "Microsoft Excel",
    ]

    result = extract_skills_ner(sample_text, required_skills=required)

    from pprint import pprint

    pprint(result)