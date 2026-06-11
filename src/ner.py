"""
NER Pipeline — استخراج مهارات ذكي بـ spaCy
بدل keyword matching → AI-based extraction
"""
import spacy
import re
from typing import Optional

# ─── Load Model ────────────────────────────────────────────
try:
    nlp = spacy.load("en_core_web_lg")
    print("✅ spaCy model loaded")
except OSError:
    print("❌ Run: python -m spacy download en_core_web_lg")
    nlp = None


# ─── Skills Knowledge Base ─────────────────────────────────
# هاد بيخلي الـ NER أذكى — بيعرف ايش يدور عليه
SKILLS_KB = {
    "programming": [
        "python", "java", "javascript", "typescript", "c++", "c#",
        "r", "scala", "go", "rust", "sql", "bash", "matlab",
    ],
    "ai_ml": [
        "machine learning", "deep learning", "neural networks",
        "natural language processing", "nlp", "computer vision",
        "reinforcement learning", "transfer learning", "llm",
        "large language models", "generative ai", "rag",
        "retrieval augmented generation", "fine-tuning",
    ],
    "frameworks": [
        "tensorflow", "pytorch", "keras", "scikit-learn", "hugging face",
        "spacy", "nltk", "opencv", "fastapi", "flask", "django",
        "streamlit", "langchain", "llamaindex",
    ],
    "data": [
        "pandas", "numpy", "matplotlib", "seaborn", "plotly",
        "tableau", "power bi", "excel", "data analysis",
        "data science", "data engineering", "etl", "sql",
        "postgresql", "mysql", "mongodb", "elasticsearch",
    ],
    "networking": [
        "networking", "routing", "switching", "ospf", "eigrp", "bgp",
        "lan", "wan", "cisco", "firewall", "network security",
        "wireshark", "tcp/ip", "dns", "dhcp", "vpn",
    ],
    "cloud_devops": [
        "aws", "azure", "gcp", "docker", "kubernetes", "git",
        "ci/cd", "linux", "bash", "terraform", "mlops",
    ],
    "hr_business": [
        "recruitment", "talent acquisition", "performance management",
        "hr analytics", "people analytics", "onboarding", "payroll",
        "compensation", "benefits", "workforce planning", "hris",
        "workday", "sap hr", "change management", "kpi",
    ],
    "soft_skills": [
        "leadership", "communication", "problem solving",
        "team management", "project management", "negotiation",
        "critical thinking", "time management", "collaboration",
    ],
    "engineering": [
        "electrical engineering", "power systems", "renewable energy",
        "solar", "photovoltaic", "pvt", "thermal energy",
        "mechanical engineering", "civil engineering",
    ],
}

# flatten لـ lookup سريع
ALL_SKILLS = {
    skill: category
    for category, skills in SKILLS_KB.items()
    for skill in skills
}


# ─── Main Extractor ────────────────────────────────────────
def extract_skills_ner(text: str) -> dict:
    """
    استخرج المهارات بطريقتين:
    1. spaCy NER — للكيانات المعروفة
    2. KB Matching — للمهارات التقنية

    Returns:
        dict يحتوي على المهارات مع تصنيفاتها
    """
    text_lower = text.lower()
    found_skills = {}

    # ── الطريقة 1: KB Matching (دقيق للمهارات التقنية) ──
    for skill, category in ALL_SKILLS.items():
        # دور على المهارة كـ word boundary
        pattern = r'\b' + re.escape(skill) + r'\b'
        if re.search(pattern, text_lower):
            found_skills[skill] = category

    # ── الطريقة 2: spaCy NER (للكيانات الجديدة) ──
    if nlp:
        doc = nlp(text[:10000])  # spaCy بيشتغل أحسن على نص محدود

        for ent in doc.ents:
            ent_text = ent.text.lower().strip()
            # ORG entities غالباً تقنيات أو شركات
            if ent.label_ in ("ORG", "PRODUCT") and len(ent_text) > 2:
                if ent_text not in found_skills:
                    found_skills[ent_text] = "detected_entity"

        # استخرج noun chunks اللي تشبه مهارات
        for chunk in doc.noun_chunks:
            chunk_text = chunk.text.lower().strip()
            if chunk_text in ALL_SKILLS:
                found_skills[chunk_text] = ALL_SKILLS[chunk_text]

    # ── تنظيم النتائج ──
    categorized = {}
    for skill, category in found_skills.items():
        if category not in categorized:
            categorized[category] = []
        categorized[category].append(skill)

    return {
        "all_skills":   sorted(found_skills.keys()),
        "categorized":  categorized,
        "skills_count": len(found_skills),
        "top_category": _get_top_category(categorized),
    }


def _get_top_category(categorized: dict) -> Optional[str]:
    """ايش أكثر تصنيف مهارات عند المرشح"""
    if not categorized:
        return None
    return max(categorized, key=lambda k: len(categorized[k]))


def get_skill_match_score(
    candidate_skills: list[str],
    job_skills: list[str],
) -> dict:
    """
    احسب نسبة تطابق المهارات بين المرشح والوظيفة.

    Returns:
        dict يحتوي على الـ score والمهارات المطابقة والناقصة
    """
    candidate_set = set(s.lower() for s in candidate_skills)
    job_set = set(s.lower() for s in job_skills)

    matched = candidate_set & job_set
    missing = job_set - candidate_set
    extra   = candidate_set - job_set

    score = (len(matched) / len(job_set) * 100) if job_set else 0

    return {
        "score":   round(score, 1),
        "matched": sorted(matched),
        "missing": sorted(missing),
        "extra":   sorted(extra),
    }