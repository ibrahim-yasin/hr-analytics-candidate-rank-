"""
Database Layer — SQLite مع SQLAlchemy
يحفظ كل ranking run ونتائجه
"""
import json
from datetime import datetime
from pathlib import Path
from typing import Optional

from sqlalchemy import (
    create_engine, Column, Integer, Float,
    String, DateTime, Text, ForeignKey
)
from sqlalchemy.orm import declarative_base, sessionmaker, relationship

# ─── Setup ─────────────────────────────────────────────────
DB_PATH = "data/hr_analytics.db"
Path("data").mkdir(exist_ok=True)

engine = create_engine(f"sqlite:///{DB_PATH}", echo=False)
SessionLocal = sessionmaker(bind=engine)
Base = declarative_base()


# ─── Models ────────────────────────────────────────────────
class RankingRun(Base):
    """كل مرة بتشغل ranking = run واحد"""
    __tablename__ = "ranking_runs"

    id              = Column(Integer, primary_key=True, autoincrement=True)
    job_title       = Column(String(200), nullable=False)
    job_description = Column(Text)
    required_skills = Column(Text)        # JSON list
    min_experience  = Column(Integer, default=0)
    total_candidates= Column(Integer)
    created_at      = Column(DateTime, default=datetime.utcnow)

    # العلاقة مع النتائج
    results = relationship("CandidateResult", back_populates="run",
                           cascade="all, delete-orphan")

    def __repr__(self):
        return f"<Run #{self.id} — {self.job_title} ({self.created_at})>"


class CandidateResult(Base):
    """نتيجة كل مرشح في run معين"""
    __tablename__ = "candidate_results"

    id               = Column(Integer, primary_key=True, autoincrement=True)
    run_id           = Column(Integer, ForeignKey("ranking_runs.id"))
    rank             = Column(Integer)
    file_name        = Column(String(300))
    language         = Column(String(10))
    email            = Column(String(200))
    education_level  = Column(String(50))
    experience_years = Column(Float)
    skills_count     = Column(Integer)
    skills           = Column(Text)       # JSON list
    skill_score      = Column(Float)
    experience_score = Column(Float)
    education_score  = Column(Float)
    required_skills_score = Column(Float)
    total_score      = Column(Float)

    run = relationship("RankingRun", back_populates="results")


# ─── Init DB ───────────────────────────────────────────────
def init_db():
    """أنشئ الجداول لو ما موجودة"""
    Base.metadata.create_all(engine)
    print(f"✅ Database ready: {DB_PATH}")


# ─── Save Run ──────────────────────────────────────────────
def save_run(
    job_title: str,
    job_description: str,
    required_skills: list[str],
    min_experience: int,
    ranked_candidates: list[dict],
) -> int:
    """
    احفظ run كامل مع نتائجه.
    Returns: run_id
    """
    session = SessionLocal()
    try:
        # أنشئ الـ run
        run = RankingRun(
            job_title        = job_title,
            job_description  = job_description,
            required_skills  = json.dumps(required_skills),
            min_experience   = min_experience,
            total_candidates = len(ranked_candidates),
        )
        session.add(run)
        session.flush()  # عشان نحصل على الـ id

        # احفظ نتائج كل مرشح
        for c in ranked_candidates:
            skills = c.get("skills", [])
            result = CandidateResult(
                run_id               = run.id,
                rank                 = c.get("rank"),
                file_name            = c.get("file_name"),
                language             = c.get("language"),
                email                = c.get("email"),
                education_level      = c.get("education_level"),
                experience_years     = c.get("experience_years"),
                skills_count         = c.get("skills_count"),
                skills               = json.dumps(skills if isinstance(skills, list) else list(skills)),
                skill_score          = c.get("skill_score"),
                experience_score     = c.get("experience_score"),
                education_score      = c.get("education_score"),
                required_skills_score= c.get("required_skills_score"),
                total_score          = c.get("total_score"),
            )
            session.add(result)

        session.commit()
        print(f"✅ Saved Run #{run.id} — {job_title} ({len(ranked_candidates)} candidates)")
        return run.id

    except Exception as e:
        session.rollback()
        print(f"❌ DB Error: {e}")
        raise
    finally:
        session.close()


# ─── Load Runs ─────────────────────────────────────────────
def get_all_runs() -> list[dict]:
    """اجلب كل الـ runs السابقة"""
    session = SessionLocal()
    try:
        runs = session.query(RankingRun).order_by(RankingRun.created_at.desc()).all()
        return [
            {
                "id":               r.id,
                "job_title":        r.job_title,
                "total_candidates": r.total_candidates,
                "min_experience":   r.min_experience,
                "created_at":       r.created_at.strftime("%Y-%m-%d %H:%M"),
                "required_skills":  json.loads(r.required_skills or "[]"),
            }
            for r in runs
        ]
    finally:
        session.close()


def get_run_results(run_id: int) -> list[dict]:
    """اجلب نتائج run معين"""
    session = SessionLocal()
    try:
        results = (
            session.query(CandidateResult)
            .filter(CandidateResult.run_id == run_id)
            .order_by(CandidateResult.rank)
            .all()
        )
        return [
            {
                "rank":                 r.rank,
                "file_name":            r.file_name,
                "language":             r.language,
                "email":                r.email,
                "education_level":      r.education_level,
                "experience_years":     r.experience_years,
                "skills_count":         r.skills_count,
                "skills":               json.loads(r.skills or "[]"),
                "skill_score":          r.skill_score,
                "experience_score":     r.experience_score,
                "education_score":      r.education_score,
                "required_skills_score":r.required_skills_score,
                "total_score":          r.total_score,
            }
            for r in results
        ]
    finally:
        session.close()


def compare_runs(run_ids: list[int]) -> dict:
    """قارن عدة runs مع بعض"""
    session = SessionLocal()
    try:
        comparison = {}
        for run_id in run_ids:
            run = session.query(RankingRun).filter(RankingRun.id == run_id).first()
            if not run:
                continue
            results = get_run_results(run_id)
            comparison[run_id] = {
                "job_title":     run.job_title,
                "created_at":    run.created_at.strftime("%Y-%m-%d %H:%M"),
                "top_candidate": results[0]["file_name"] if results else None,
                "top_score":     results[0]["total_score"] if results else 0,
                "avg_score":     sum(r["total_score"] for r in results) / len(results) if results else 0,
                "candidates":    results,
            }
        return comparison
    finally:
        session.close()


# ─── Run directly ──────────────────────────────────────────
if __name__ == "__main__":
    init_db()