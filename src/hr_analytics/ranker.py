"""
Candidate Ranking Engine — يرتب المرشحين بناءً على Job Description
"""
from typing import Optional


EDUCATION_SCORE = {
    "PhD": 100,
    "Master": 85,
    "Bachelor": 70,
    "Diploma": 50,
    "Unknown": 30,
}


def rank_candidates(
    candidates: list[dict],
    job_description: str,
    required_skills: Optional[list[str]] = None,
    min_experience: int = 0,
) -> list[dict]:
    """
    رتب المرشحين بناءً على Job Description.

    Args:
        candidates: قائمة المرشحين المحللين
        job_description: نص الوظيفة
        required_skills: مهارات مطلوبة (اختياري)
        min_experience: سنوات الخبرة المطلوبة

    Returns:
        قائمة مرتبة مع scores
    """
    jd_lower = job_description.lower()

    # استخرج الكلمات المهمة من الـ JD
    jd_keywords = set(jd_lower.split())

    scored = []
    for candidate in candidates:
        score = _calculate_score(
            candidate, jd_keywords, required_skills, min_experience
        )
        scored.append({**candidate, **score})

    # رتب تنازلياً
    ranked = sorted(scored, key=lambda x: x["total_score"], reverse=True)

    # أضف الترتيب
    for i, c in enumerate(ranked):
        c["rank"] = i + 1

    return ranked


def _calculate_score(
    candidate: dict,
    jd_keywords: set,
    required_skills: Optional[list],
    min_experience: int,
) -> dict:

    # 1. Skill Match Score (40%)
    candidate_skills = set(s.lower() for s in candidate.get("skills", []))
    jd_skill_overlap = candidate_skills & jd_keywords
    skill_score = min(len(jd_skill_overlap) * 10, 40)

    # 2. Required Skills Score (25%)
    req_score = 0
    if required_skills:
        matched = sum(
            1 for s in required_skills
            if s.lower() in candidate_skills
        )
        req_score = (matched / len(required_skills)) * 25

    # 3. Experience Score (20%)
    exp_years = candidate.get("experience_years") or 0
    if exp_years >= min_experience + 5:
        exp_score = 20
    elif exp_years >= min_experience:
        exp_score = 15
    elif exp_years > 0:
        exp_score = 8
    else:
        exp_score = 0

    # 4. Education Score (15%)
    edu_level = candidate.get("education_level", "Unknown")
    edu_score = EDUCATION_SCORE.get(edu_level, 30) * 0.15

    total = skill_score + req_score + exp_score + edu_score

    return {
        "skill_score": round(skill_score, 1),
        "required_skills_score": round(req_score, 1),
        "experience_score": round(exp_score, 1),
        "education_score": round(edu_score, 1),
        "total_score": round(total, 1),
    }