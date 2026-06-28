import re
import pandas as pd
from pathlib import Path
from typing import Optional

from hr_analytics.pipeline import run_pipeline
from hr_analytics.rag import search_candidates


RESULTS_CSV = "data/processed/results.csv"


def _detect_intent(question: str) -> str:
    q = question.lower()

    best_words = [
        "افضل", "أفضل", "احسن", "أحسن", "انسب", "أنسب",
        "اقوى", "أقوى", "best", "top", "most suitable"
    ]

    worst_words = [
        "اسوء", "أسوأ", "اسوء", "أضعف", "اضعف",
        "اقل", "أقل", "worst", "weakest", "least suitable"
    ]

    skill_words = [
        "مهارة", "مهارات", "skill", "skills",
        "عنده", "عندها", "يعرف", "بتعرف", "has", "know"
    ]

    if any(w in q for w in worst_words):
        return "worst_candidate"

    if any(w in q for w in best_words):
        return "best_candidate"

    if any(w in q for w in skill_words):
        return "skill_search"

    return "general_search"


def _safe_value(row, key, default="N/A"):
    value = row.get(key, default)
    if pd.isna(value):
        return default
    return value


def _format_candidate(row, rank_label: str = "Candidate") -> str:
    file_name = _safe_value(row, "file_name")
    job_title = _safe_value(row, "job_title", "Unknown job title")

    category = (
        _safe_value(row, "label", None)
        or _safe_value(row, "source_label", None)
        or _safe_value(row, "top_category", None)
        or _safe_value(row, "category", "N/A")
    )

    total_score = _safe_value(row, "total_score", 0)
    final_status = _safe_value(row, "final_status", "N/A")
    experience = _safe_value(row, "experience_years", 0)
    education = _safe_value(row, "education_level", "N/A")
    recommendation = _safe_value(row, "recommendation", "N/A")
    explanation = _safe_value(row, "explanation", "")

    return (
        f"{rank_label}: {file_name}\n"
        f"Job title: {job_title}\n"
        f"Category: {category}\n"
        f"Score: {total_score}\n"
        f"Status: {final_status}\n"
        f"Experience: {experience} years\n"
        f"Education: {education}\n"
        f"Recommendation: {recommendation}\n"
        f"Reason: {explanation}"
    )


def answer_best_or_worst_candidate(
    question: str,
    cv_folder: str = "data/raw",
    mode: str = "best",
    rebuild_vector_index: bool = False,
) -> dict:
    """
    يستخدم الـ pipeline لأنه أفضل/أسوأ مرشح لازم يعتمد على job description كامل،
    مش بس semantic search.
    """

    df = run_pipeline(
        cv_folder=cv_folder,
        job_description=question,
        required_skills=None,
        min_experience=0,
        output_csv=RESULTS_CSV,
        rebuild_vector_index=rebuild_vector_index,
    )

    if df.empty:
        return {
            "intent": f"{mode}_candidate",
            "answer": "No candidates found.",
            "results": [],
        }

    if "total_score" not in df.columns:
        return {
            "intent": f"{mode}_candidate",
            "answer": "Ranking failed because total_score column is missing.",
            "results": [],
        }

    ascending = True if mode == "worst" else False
    ranked_df = df.sort_values("total_score", ascending=ascending)

    selected = ranked_df.iloc[0]

    if mode == "best":
        answer = _format_candidate(selected, "Best candidate")
    else:
        answer = _format_candidate(selected, "Worst candidate")

    return {
        "intent": f"{mode}_candidate",
        "answer": answer,
        "results": ranked_df.head(5).to_dict(orient="records"),
    }


def answer_skill_question(question: str, top_k: int = 5) -> dict:
    """
    يستخدم Weaviate search لأنه سؤال المهارة هدفه:
    مين أقرب مرشحين عندهم هاي المهارة؟
    """

    results = search_candidates(
        query=question,
        top_k=top_k,
        candidate_k=50,
        min_score=0.0,
    )

    if not results:
        return {
            "intent": "skill_search",
            "answer": "No candidates found with this skill.",
            "results": [],
        }

    lines = ["Candidates matching this skill:"]
    for i, r in enumerate(results, start=1):
        skills = r.get("skills", [])
        skills_text = ", ".join(skills[:10]) if skills else "No skills detected"

        lines.append(
            f"{i}. {r.get('file_name')} | "
            f"Job title: {r.get('job_title') or 'Unknown'} | "
            f"Similarity: {r.get('similarity_score')}% | "
            f"Skills: {skills_text}"
        )

    return {
        "intent": "skill_search",
        "answer": "\n".join(lines),
        "results": results,
    }


def answer_hr_question(
    question: str,
    cv_folder: str = "data/raw",
    top_k: int = 5,
    rebuild_vector_index: bool = False,
) -> dict:
    """
    Main HR question answering function.
    """

    intent = _detect_intent(question)

    if intent == "best_candidate":
        return answer_best_or_worst_candidate(
            question=question,
            cv_folder=cv_folder,
            mode="best",
            rebuild_vector_index=rebuild_vector_index,
        )

    if intent == "worst_candidate":
        return answer_best_or_worst_candidate(
            question=question,
            cv_folder=cv_folder,
            mode="worst",
            rebuild_vector_index=rebuild_vector_index,
        )

    if intent == "skill_search":
        return answer_skill_question(
            question=question,
            top_k=top_k,
        )

    return answer_skill_question(
        question=question,
        top_k=top_k,
    )