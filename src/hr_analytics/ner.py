"""
NER Pipeline — استخراج مهارات ذكي بـ spaCy
بدل keyword matching → AI-based extraction
"""
import spacy
import re
from typing import Optional

from ner import _get_top_category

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
    text_lower = text.lower()
    found_skills = {}

    # ── الطريقة 1: KB Matching ──
    for skill, category in ALL_SKILLS.items():
        pattern = r'\b' + re.escape(skill) + r'\b'
        if re.search(pattern, text_lower):
            found_skills[skill] = category

    # ── الطريقة 2: spaCy NER ──
    if nlp:
        try:
            doc = nlp(text[:10000])
            for ent in doc.ents:
                ent_text = ent.text.lower().strip()
                if ent.label_ in ("ORG", "PRODUCT") and len(ent_text) > 2:
                    if ent_text not in found_skills:
                        found_skills[ent_text] = "detected_entity"

            for chunk in doc.noun_chunks:
                chunk_text = chunk.text.lower().strip()
                if chunk_text in ALL_SKILLS:
                    found_skills[chunk_text] = ALL_SKILLS[chunk_text]
        except Exception as e:
            print(f"⚠️ spaCy error: {e}")

    # ── تنظيم النتائج ──
    categorized = {}
    for skill, category in found_skills.items():
        if category not in categorized:
            categorized[category] = []
        categorized[category].append(skill)

    # ← لازم دايماً يرجع dict مش None
    return {
        "all_skills":   sorted(found_skills.keys()),
        "categorized":  categorized,
        "skills_count": len(found_skills),
        "top_category": _get_top_category(categorized),
    }   