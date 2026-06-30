"""
Professional Main Pipeline

Runs the full CV analytics workflow:

1. Load CVs from PDF / DOCX / TXT
2. Parse CVs and extract:
   - skills
   - experience
   - education
   - email
   - phone
   - LinkedIn
   - category
3. Rank candidates against any job description
4. Save results to CSV
5. Optionally save run to SQLite database
6. Optionally index candidates in Weaviate for RAG search

Works for:
- HR
- IT
- Software
- Data
- Engineering
- Design
- Accounting
- Business
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

import pandas as pd

from hr_analytics.cv_extractor import load_all_cvs
from hr_analytics.parser import parse_cv
from hr_analytics.ranker import rank_candidates


logger = logging.getLogger(__name__)


DEFAULT_OUTPUT_CSV = "data/processed/results.csv"


EXPORT_COLUMNS = [
    "rank",
    "file_name",
    "candidate_name",
    "job_title",
    "language",
    "email",
    "phone",
    "linkedin",
    "education_level",
    "experience_years",
    "skills_count",
    "skills",
    "top_category",
    "skill_score",
    "required_skills_score",
    "experience_score",
    "education_score",
    "category_title_score",
    "skill_confidence_score",
    "total_score",
    "final_status",
    "recommendation",
    "matched_required_skills",
    "missing_required_skills",
    "explanation",
]


def run_pipeline(
    cv_folder: str,
    job_description: str,
    required_skills: list[str] | None = None,
    min_experience: int | float = 0,
    job_title: str = "General Role",
    output_csv: str = DEFAULT_OUTPUT_CSV,
    recursive: bool = False,
    save_to_db: bool = True,
    index_to_weaviate: bool = False,
    rebuild_vector_index: bool = False,
    print_top_n: int = 5,
) -> pd.DataFrame:
    """
    Run the full CV ranking pipeline.

    Args:
        cv_folder:
            Folder containing CV files.
        job_description:
            Full job description.
        required_skills:
            Required skills from the job description.
        min_experience:
            Minimum required years of experience.
        job_title:
            Target job title for this ranking run.
        output_csv:
            Path where results CSV will be saved.
        recursive:
            If True, load CVs from subfolders too.
        save_to_db:
            If True, save ranking run to SQLite.
        index_to_weaviate:
            If True, index ranked candidates in Weaviate.
        rebuild_vector_index:
            If True, reset Weaviate schema before indexing.
        print_top_n:
            Number of top candidates to print.

    Returns:
        pandas DataFrame containing ranked candidates.
    """
    required_skills = required_skills or []

    _validate_inputs(
        cv_folder=cv_folder,
        job_description=job_description,
        min_experience=min_experience,
    )

    print("\n" + "=" * 80)
    print("🚀 CV ANALYTICS PIPELINE STARTED")
    print("=" * 80)

    print("\n📂 Step 1: Loading CVs...")
    raw_cvs = load_all_cvs(
        folder_path=cv_folder,
        recursive=recursive,
        print_summary=True,
    )

    if not raw_cvs:
        print("❌ No CVs were loaded. Check the folder path or supported file types.")
        return pd.DataFrame()

    print(f"✅ Loaded {len(raw_cvs)} CV(s)")

    print("\n🔍 Step 2: Parsing CVs...")
    parsed_candidates = []

    for cv in raw_cvs:
        try:
            parsed_cv = parse_cv(
                cv_data=cv,
                required_skills=required_skills,
            )
            parsed_candidates.append(parsed_cv)

            print(
                f"✅ Parsed: {parsed_cv.get('file_name')} | "
                f"skills={parsed_cv.get('skills_count', 0)} | "
                f"category={parsed_cv.get('top_category', 'unknown')} | "
                f"exp={parsed_cv.get('experience_years', 0)}"
            )

        except Exception as exc:
            logger.exception("Failed to parse CV: %s", cv.get("file_name"))
            print(f"❌ Failed to parse {cv.get('file_name')}: {exc}")

    if not parsed_candidates:
        print("❌ No CVs were parsed successfully.")
        return pd.DataFrame()

    print(f"✅ Parsed {len(parsed_candidates)} CV(s) successfully")

    print("\n🏆 Step 3: Ranking candidates...")
    ranked_candidates = rank_candidates(
        candidates=parsed_candidates,
        job_description=job_description,
        required_skills=required_skills,
        min_experience=min_experience,
    )

    if not ranked_candidates:
        print("❌ Ranking returned no results.")
        return pd.DataFrame()

    print(f"✅ Ranked {len(ranked_candidates)} candidate(s)")

    print("\n💾 Step 4: Saving CSV results...")
    df = build_results_dataframe(ranked_candidates)
    save_results_csv(df=df, output_csv=output_csv)

    if save_to_db:
        print("\n🗄️ Step 5: Saving run to database...")
        _save_run_to_database(
            job_title=job_title,
            job_description=job_description,
            required_skills=required_skills,
            min_experience=min_experience,
            ranked_candidates=ranked_candidates,
        )

    if index_to_weaviate:
        print("\n🧠 Step 6: Indexing candidates to Weaviate...")
        _index_candidates_to_weaviate(
            ranked_candidates=ranked_candidates,
            rebuild_vector_index=rebuild_vector_index,
        )

    print_top_candidates(df=df, top_n=print_top_n)

    print("\n" + "=" * 80)
    print("✅ CV ANALYTICS PIPELINE FINISHED")
    print("=" * 80)

    return df


def build_results_dataframe(ranked_candidates: list[dict[str, Any]]) -> pd.DataFrame:
    """
    Convert ranked candidates to clean DataFrame.
    """
    df = pd.DataFrame(ranked_candidates)

    if df.empty:
        return df

    df = _serialize_complex_columns(df)

    for column in EXPORT_COLUMNS:
        if column not in df.columns:
            df[column] = None

    df = df[EXPORT_COLUMNS]

    numeric_columns = [
        "rank",
        "experience_years",
        "skills_count",
        "skill_score",
        "required_skills_score",
        "experience_score",
        "education_score",
        "category_title_score",
        "skill_confidence_score",
        "total_score",
    ]

    for column in numeric_columns:
        if column in df.columns:
            df[column] = pd.to_numeric(df[column], errors="coerce").fillna(0)

    df = df.sort_values("rank", ascending=True)

    return df


def save_results_csv(df: pd.DataFrame, output_csv: str) -> None:
    """
    Save DataFrame to CSV.
    """
    output_path = Path(output_csv)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    df.to_csv(output_path, index=False, encoding="utf-8-sig")

    print(f"✅ Results saved to: {output_path}")


def print_top_candidates(df: pd.DataFrame, top_n: int = 5) -> None:
    """
    Print top ranked candidates.
    """
    if df.empty:
        print("\n📊 No candidates to display.")
        return

    display_columns = [
        "rank",
        "file_name",
        "candidate_name",
        "job_title",
        "top_category",
        "experience_years",
        "education_level",
        "total_score",
        "final_status",
        "recommendation",
    ]

    available_columns = [
        column for column in display_columns if column in df.columns
    ]

    print(f"\n📊 Top {min(top_n, len(df))} Candidates:")
    print("-" * 80)
    print(df[available_columns].head(top_n).to_string(index=False))
    print("-" * 80)


def _save_run_to_database(
    job_title: str,
    job_description: str,
    required_skills: list[str],
    min_experience: int | float,
    ranked_candidates: list[dict[str, Any]],
) -> None:
    """
    Save ranking run to SQLite database.
    """
    try:
        from hr_analytics.database import init_db, save_run

        init_db()

        run_id = save_run(
            job_title=job_title,
            job_description=job_description,
            required_skills=required_skills,
            min_experience=int(min_experience or 0),
            ranked_candidates=ranked_candidates,
        )

        print(f"✅ Saved ranking run to database. Run ID: {run_id}")

    except Exception as exc:
        logger.exception("Failed to save run to database")
        print(f"⚠️ Database save skipped because of error: {exc}")


def _index_candidates_to_weaviate(
    ranked_candidates: list[dict[str, Any]],
    rebuild_vector_index: bool = False,
) -> None:
    """
    Index ranked candidates in Weaviate for semantic search.
    """
    try:
        from hr_analytics.rag import index_candidates

        count = index_candidates(
            candidates=ranked_candidates,
            reset_first=rebuild_vector_index,
        )

        print(f"✅ Indexed {count} candidate(s) to Weaviate")

    except Exception as exc:
        logger.exception("Failed to index candidates to Weaviate")
        print(f"⚠️ Weaviate indexing skipped because of error: {exc}")


def _serialize_complex_columns(df: pd.DataFrame) -> pd.DataFrame:
    """
    Convert list/dict columns to readable strings for CSV export.
    """
    df = df.copy()

    list_as_comma_columns = [
        "skills",
        "matched_required_skills",
        "missing_required_skills",
    ]

    dict_as_json_columns = [
        "skills_categorized",
        "skill_scores",
        "category_scores",
    ]

    for column in list_as_comma_columns:
        if column in df.columns:
            df[column] = df[column].apply(_list_to_string)

    for column in dict_as_json_columns:
        if column in df.columns:
            df[column] = df[column].apply(_dict_to_json_string)

    return df


def _list_to_string(value: Any) -> str:
    """
    Convert list-like value to comma-separated string.
    """
    if value is None:
        return ""

    if isinstance(value, list):
        return ", ".join(str(item) for item in value)

    if isinstance(value, tuple | set):
        return ", ".join(str(item) for item in value)

    return str(value)


def _dict_to_json_string(value: Any) -> str:
    """
    Convert dictionary to JSON string.
    """
    if value is None:
        return ""

    if isinstance(value, dict):
        import json

        return json.dumps(value, ensure_ascii=False)

    return str(value)


def _validate_inputs(
    cv_folder: str,
    job_description: str,
    min_experience: int | float,
) -> None:
    """
    Validate pipeline inputs before running.
    """
    folder = Path(cv_folder)

    if not folder.exists():
        raise FileNotFoundError(f"CV folder does not exist: {cv_folder}")

    if not folder.is_dir():
        raise NotADirectoryError(f"CV path is not a folder: {cv_folder}")

    if not job_description or not job_description.strip():
        raise ValueError("job_description cannot be empty.")

    if min_experience < 0:
        raise ValueError("min_experience cannot be negative.")


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)

    JOB_TITLE = "HR Officer"

    JOB_DESCRIPTION = """
    We are looking for an HR Officer to support recruitment, CV screening,
    interview coordination, onboarding, employee relations, HR documentation,
    attendance management, payroll support, labor law compliance, and Microsoft Excel reporting.
    The ideal candidate should have strong communication skills, confidentiality,
    teamwork, and problem-solving ability.
    """

    REQUIRED_SKILLS = [
        "Recruitment",
        "CV Screening",
        "Interview Coordination",
        "Employee Relations",
        "HR Documentation",
        "Onboarding",
        "Attendance Management",
        "Payroll Support",
        "Labor Law",
        "Microsoft Excel",
        "Communication",
        "Problem Solving",
        "Confidentiality",
        "Teamwork",
    ]

    run_pipeline(
        cv_folder="data/raw",
        job_title=JOB_TITLE,
        job_description=JOB_DESCRIPTION,
        required_skills=REQUIRED_SKILLS,
        min_experience=1,
        output_csv="data/processed/results.csv",
        recursive=False,
        save_to_db=True,
        index_to_weaviate=False,
        rebuild_vector_index=False,
        print_top_n=5,
    )