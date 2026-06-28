import sys
import math
import logging
from pathlib import Path
from typing import Any, Optional

import pandas as pd
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field


# ─────────────────────────────────────────────
# Paths
# ─────────────────────────────────────────────
ROOT_DIR = Path(__file__).resolve().parents[1]
SRC_DIR = ROOT_DIR / "src"
RESULTS_CSV = ROOT_DIR / "data" / "processed" / "results.csv"

sys.path.insert(0, str(SRC_DIR))

from hr_analytics.pipeline import run_pipeline
from hr_analytics.rag import search_candidates, get_indexed_count
from hr_analytics.jd_parser import parse_job_description


logger = logging.getLogger(__name__)


# ─────────────────────────────────────────────
# App
# ─────────────────────────────────────────────
app = FastAPI(title="HR Rank API", version="1.0.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "http://localhost:3000",
        "http://127.0.0.1:3000",
    ],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# ─────────────────────────────────────────────
# Request Models
# ─────────────────────────────────────────────
class RankRequest(BaseModel):
    job_description: str = Field(..., min_length=1, max_length=5000)
    cv_folder: str = "data/raw"
    required_skills: Optional[list[str]] = None
    min_experience: int = Field(0, ge=0, le=40)
    rebuild_vector_index: bool = False


class SearchRequest(BaseModel):
    query: str = Field(..., min_length=1, max_length=500)
    top_k: int = Field(5, ge=1, le=20)
    candidate_k: int = Field(50, ge=1, le=100)
    min_score: float = Field(0.0, ge=0.0, le=1.0)


class AskRequest(BaseModel):
    question: str = Field(..., min_length=1, max_length=1000)
    cv_folder: str = "data/raw"
    top_k: int = Field(5, ge=1, le=20)
    rebuild_vector_index: bool = False


class JDPreviewRequest(BaseModel):
    job_description: str = Field(..., min_length=1, max_length=5000)


# ─────────────────────────────────────────────
# Helpers
# ─────────────────────────────────────────────
def _json_safe(value: Any) -> Any:
    """Convert pandas/numpy/NaN values into JSON-safe values."""
    if value is None:
        return None

    if isinstance(value, float) and math.isnan(value):
        return None

    try:
        if pd.isna(value):
            return None
    except Exception:
        pass

    if hasattr(value, "item"):
        try:
            return value.item()
        except Exception:
            pass

    if isinstance(value, dict):
        return {str(k): _json_safe(v) for k, v in value.items()}

    if isinstance(value, list):
        return [_json_safe(v) for v in value]

    if isinstance(value, tuple):
        return [_json_safe(v) for v in value]

    return value


def _df_to_records(df: pd.DataFrame) -> list[dict[str, Any]]:
    records = df.to_dict(orient="records")
    return [_json_safe(record) for record in records]


def _ensure_processed_dir() -> None:
    RESULTS_CSV.parent.mkdir(parents=True, exist_ok=True)


def _detect_intent(question: str) -> str:
    q = question.lower().strip()

    best_words = [
        "افضل", "أفضل", "احسن", "أحسن", "انسب", "أنسب",
        "اقوى", "أقوى", "best", "top", "most suitable",
        "strongest", "recommended",
    ]

    worst_words = [
        "اسوء", "أسوء", "اسوأ", "أسوأ", "اضعف", "أضعف",
        "اقل", "أقل", "worst", "weakest", "least suitable",
    ]

    skill_words = [
        "مهارة", "مهارات", "skill", "skills",
        "عنده", "عندها", "يعرف", "بتعرف", "has", "know",
        "python", "java", "sql", "excel", "communication",
        "leadership", "recruitment", "hr", "nlp", "machine learning",
    ]

    if any(word in q for word in worst_words):
        return "worst_candidate"

    if any(word in q for word in best_words):
        return "best_candidate"

    if any(word in q for word in skill_words):
        return "skill_search"

    return "general_search"


def _format_candidate(candidate: dict[str, Any], label: str) -> str:
    file_name = candidate.get("file_name") or "Unknown file"
    job_title = candidate.get("job_title") or "Unknown job title"
    total_score = candidate.get("total_score", "N/A")
    status = candidate.get("final_status") or "N/A"
    experience = candidate.get("experience_years", "N/A")
    education = candidate.get("education_level") or "N/A"
    recommendation = candidate.get("recommendation") or "N/A"
    explanation = candidate.get("explanation") or "No explanation available."

    return (
        f"{label}: {file_name}\n"
        f"Job title: {job_title}\n"
        f"Total score: {total_score}\n"
        f"Status: {status}\n"
        f"Experience: {experience} years\n"
        f"Education: {education}\n"
        f"Recommendation: {recommendation}\n"
        f"Reason: {explanation}"
    )


def _run_ranking(
    job_description: str,
    cv_folder: str,
    required_skills: Optional[list[str]] = None,
    min_experience: int = 0,
    rebuild_vector_index: bool = False,
) -> pd.DataFrame:
    _ensure_processed_dir()

    return run_pipeline(
        cv_folder=cv_folder,
        job_description=job_description,
        required_skills=required_skills,
        min_experience=min_experience,
        output_csv=str(RESULTS_CSV),
        rebuild_vector_index=rebuild_vector_index,
    )


def _answer_best_or_worst(req: AskRequest, mode: str) -> dict[str, Any]:
    df = _run_ranking(
        job_description=req.question,
        cv_folder=req.cv_folder,
        required_skills=None,
        min_experience=0,
        rebuild_vector_index=req.rebuild_vector_index,
    )

    if df.empty:
        return {
            "intent": mode,
            "answer": "No candidates found.",
            "count": 0,
            "results": [],
        }

    if "total_score" not in df.columns:
        raise HTTPException(
            status_code=500,
            detail="Ranking output is missing total_score column.",
        )

    ascending = mode == "worst_candidate"
    ranked_df = df.sort_values("total_score", ascending=ascending)
    records = _df_to_records(ranked_df)

    selected = records[0]
    label = "Worst candidate" if mode == "worst_candidate" else "Best candidate"

    return {
        "intent": mode,
        "answer": _format_candidate(selected, label),
        "count": len(records),
        "results": records[: req.top_k],
    }


def _answer_skill_question(req: AskRequest) -> dict[str, Any]:
    results = search_candidates(
        query=req.question,
        top_k=req.top_k,
        candidate_k=50,
        min_score=0.0,
    )

    results = [_json_safe(r) for r in results]

    if not results:
        return {
            "intent": "skill_search",
            "answer": "No candidates found for this skill/query.",
            "count": 0,
            "results": [],
        }

    lines = ["Candidates matching your question:"]

    for i, candidate in enumerate(results, start=1):
        file_name = candidate.get("file_name") or "Unknown file"
        job_title = candidate.get("job_title") or "Unknown job title"
        similarity = candidate.get("similarity_score", "N/A")
        skills = candidate.get("skills") or []

        if isinstance(skills, list):
            skills_text = ", ".join(skills[:10]) if skills else "No skills detected"
        else:
            skills_text = str(skills)

        lines.append(
            f"{i}. {file_name} | "
            f"Job title: {job_title} | "
            f"Similarity: {similarity}% | "
            f"Skills: {skills_text}"
        )

    return {
        "intent": "skill_search",
        "answer": "\n".join(lines),
        "count": len(results),
        "results": results,
    }


# ─────────────────────────────────────────────
# Endpoints
# ─────────────────────────────────────────────
@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok"}


@app.get("/indexed-count")
def indexed_count() -> dict[str, int]:
    return {"count": get_indexed_count()}


@app.post("/jd/preview")
def jd_preview(req: JDPreviewRequest) -> dict[str, Any]:
    try:
        return parse_job_description(req.job_description)
    except Exception as e:
        logger.exception("JD parser failed")
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/rank")
def rank_candidates(req: RankRequest) -> dict[str, Any]:
    try:
        df = _run_ranking(
            job_description=req.job_description,
            cv_folder=req.cv_folder,
            required_skills=req.required_skills,
            min_experience=req.min_experience,
            rebuild_vector_index=req.rebuild_vector_index,
        )

        records = _df_to_records(df)

        return {
            "count": len(records),
            "results": records,
        }

    except Exception as e:
        logger.exception("Ranking failed")
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/search")
def search(req: SearchRequest) -> dict[str, Any]:
    try:
        results = search_candidates(
            query=req.query,
            top_k=req.top_k,
            candidate_k=req.candidate_k,
            min_score=req.min_score,
        )

        results = [_json_safe(r) for r in results]

        return {
            "query": req.query,
            "count": len(results),
            "results": results,
        }

    except Exception as e:
        logger.exception("Search failed")
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/ask")
def ask_hr(req: AskRequest) -> dict[str, Any]:
    try:
        intent = _detect_intent(req.question)

        if intent == "best_candidate":
            return _answer_best_or_worst(req, mode="best_candidate")

        if intent == "worst_candidate":
            return _answer_best_or_worst(req, mode="worst_candidate")

        return _answer_skill_question(req)

    except HTTPException:
        raise
    except Exception as e:
        logger.exception("Ask endpoint failed")
        raise HTTPException(status_code=500, detail=str(e))