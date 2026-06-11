"""
Main Pipeline — شغّل كل شي بأمر واحد
"""
import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', '..', 'src'))

from hr_analytics.ingestion import load_all_cvs
from hr_analytics.parser import parse_cv
from hr_analytics.ranker import rank_candidates
import pandas as pd
from hr_analytics.ingestion import load_all_cvs
from hr_analytics.parser import parse_cv
from hr_analytics.ranker import rank_candidates


def run_pipeline(
    cv_folder: str,
    job_description: str,
    required_skills: list[str] = None,
    min_experience: int = 0,
    output_csv: str = "data/processed/results.csv",
) -> pd.DataFrame:

    print("\n📂 Step 1: Loading CVs...")
    raw_cvs = load_all_cvs(cv_folder)
    print(f"   Loaded {len(raw_cvs)} CVs")

    print("\n🔍 Step 2: Parsing CVs...")
    parsed = [parse_cv(cv) for cv in raw_cvs]

    print("\n🏆 Step 3: Ranking candidates...")
    ranked = rank_candidates(
        parsed, job_description, required_skills, min_experience
    )

    df = pd.DataFrame(ranked)[
        ["rank", "file_name", "language", "skills_count",
         "experience_years", "education_level",
         "skill_score", "experience_score", "education_score",
         "total_score", "email", "skills"]
    ]

    df.to_csv(output_csv, index=False)
    print(f"\n✅ Results saved to {output_csv}")
    print("\n📊 Top 5 Candidates:")
    print(df.head().to_string(index=False))

    return df


if __name__ == "__main__":
    JOB_DESCRIPTION = """
    We are looking for an HR Manager with experience in recruitment,
    talent acquisition, performance management, and HR analytics.
    Must have strong communication and leadership skills.
    """

    REQUIRED_SKILLS = [
        "recruitment", "talent acquisition",
        "performance management", "leadership"
    ]

    run_pipeline(
        cv_folder="data/raw",
        job_description=JOB_DESCRIPTION,
        required_skills=REQUIRED_SKILLS,
        min_experience=3,
    )