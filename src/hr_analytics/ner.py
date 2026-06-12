import spacy
from spacy.matcher import PhraseMatcher
import re
from collections import defaultdict

from ner import _get_top_category

# ─── Load spaCy ─────────────────────────────
try:
    nlp = spacy.load("en_core_web_lg")
    print("✅ spaCy model loaded")
except OSError:
    print("❌ Run: python -m spacy download en_core_web_lg")
    nlp = None


# ─── Skill KB ───────────────────────────────
SKILLS_KB = {
    "programming": ["python", "java", "javascript", "sql", "c++"],
    "ai_ml": ["machine learning", "deep learning", "nlp", "llm", "rag"],
    "frameworks": ["pytorch", "tensorflow", "scikit-learn", "fastapi", "django"],
    "data": ["pandas", "numpy", "data analysis", "power bi", "excel"],
    "engineering": ["electrical engineering", "power systems", "solar energy"],
    "soft_skills": ["leadership", "communication", "problem solving"],
}

# ─── Synonyms Normalization ────────────────
SYNONYMS = {
    "ml": "machine learning",
    "ai": "artificial intelligence",
    "nlp": "nlp",
    "pytorch framework": "pytorch",
    "sklearn": "scikit-learn",
    "powerbi": "power bi",
}

# flatten KB
ALL_SKILLS = {
    skill: cat
    for cat, skills in SKILLS_KB.items()
    for skill in skills
}


# ─── Normalize text ─────────────────────────
def normalize(text: str) -> str:
    text = text.lower().strip()
    text = re.sub(r"[^a-z0-9\s\+/#.-]", " ", text)
    text = re.sub(r"\s+", " ", text)
    return text


def apply_synonyms(text: str) -> str:
    for k, v in SYNONYMS.items():
        text = re.sub(rf"\b{k}\b", v, text)
    return text


# ─── Phrase Matcher (FAST + ACCURATE) ───────
matcher = None
if nlp:
    matcher = PhraseMatcher(nlp.vocab, attr="LOWER")

    patterns = [
        nlp.make_doc(skill) for skill in ALL_SKILLS.keys()
    ]
    matcher.add("SKILLS", patterns)


# ─── Main Extractor ─────────────────────────
def extract_skills_ner(text: str) -> dict:
    text = apply_synonyms(normalize(text))

    found_skills = {}
    scores = defaultdict(float)

    # ── 1. Exact KB matching (high precision) ──
    for skill, category in ALL_SKILLS.items():
        if re.search(rf"\b{re.escape(skill)}\b", text):
            found_skills[skill] = category
            scores[skill] += 1.0

    # ── 2. PhraseMatcher (BEST PART) ──
    if nlp and matcher:
        doc = nlp(text)
        matches = matcher(doc)

        for _, start, end in matches:
            span = doc[start:end].text.lower()
            if span in ALL_SKILLS:
                found_skills[span] = ALL_SKILLS[span]
                scores[span] += 1.5  # stronger signal

    # ── 3. spaCy fallback (noun chunks) ──
    if nlp:
        doc = nlp(text)
        for chunk in doc.noun_chunks:
            chunk_text = chunk.text.lower().strip()

            if chunk_text in ALL_SKILLS:
                found_skills[chunk_text] = ALL_SKILLS[chunk_text]
                scores[chunk_text] += 1.0

    # ── organize results ──
    categorized = defaultdict(list)
    for skill, cat in found_skills.items():
        categorized[cat].append(skill)

    # remove duplicates inside categories
    for k in categorized:
        categorized[k] = list(set(categorized[k]))

    return {
        "all_skills": sorted(found_skills.keys()),
        "categorized": dict(categorized),
        "skills_count": len(found_skills),
        "scores": dict(scores),
        "top_category": _get_top_category(categorized),
    }