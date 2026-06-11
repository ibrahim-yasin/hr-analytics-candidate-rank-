"""
RAG System — بحث دلالي عن المرشحين
بيستخدم Weaviate + Sentence Transformers
"""
import weaviate
import json
from sentence_transformers import SentenceTransformer
from typing import Optional
import logging

logger = logging.getLogger(__name__)

# ─── Model ─────────────────────────────────────────────────
# بيدعم العربي والإنجليزي
MODEL_NAME = "paraphrase-multilingual-MiniLM-L12-v2"
embedder = SentenceTransformer(MODEL_NAME)
print(f"✅ Embedding model loaded: {MODEL_NAME}")

# ─── Weaviate Client ───────────────────────────────────────
def get_client() -> weaviate.Client:
    return weaviate.Client("http://localhost:8080")

# ─── Schema ────────────────────────────────────────────────
SCHEMA = {
    "class": "Candidate",
    "description": "CV data for candidate ranking",
    "vectorizer": "none",  # إحنا بنعمل الـ vectors بأنفسنا
    "properties": [
        {"name": "file_name",        "dataType": ["text"]},
        {"name": "full_text",        "dataType": ["text"]},
        {"name": "skills",           "dataType": ["text"]},
        {"name": "top_category",     "dataType": ["text"]},
        {"name": "education_level",  "dataType": ["text"]},
        {"name": "experience_years", "dataType": ["number"]},
        {"name": "email",            "dataType": ["text"]},
        {"name": "language",         "dataType": ["text"]},
        {"name": "total_score",      "dataType": ["number"]},
    ],
}


def init_schema():
    """أنشئ الـ schema في Weaviate"""
    client = get_client()
    try:
        existing = client.schema.get()
        classes = [c["class"] for c in existing.get("classes", [])]
        if "Candidate" not in classes:
            client.schema.create_class(SCHEMA)
            print("✅ Weaviate schema created")
        else:
            print("✅ Weaviate schema already exists")
    except Exception as e:
        logger.error(f"Schema error: {e}")
        raise


def reset_schema():
    """امسح وأعد إنشاء الـ schema"""
    client = get_client()
    try:
        client.schema.delete_class("Candidate")
        print("🗑️ Old schema deleted")
    except Exception:
        pass
    init_schema()


# ─── Index Candidates ──────────────────────────────────────
def index_candidates(candidates: list[dict]) -> int:
    """
    خزّن المرشحين في Weaviate مع vectors.

    Args:
        candidates: قائمة المرشحين المحللين

    Returns:
        عدد المرشحين المخزنين
    """
    client = get_client()
    init_schema()

    count = 0
    with client.batch as batch:
        batch.batch_size = 10

        for c in candidates:
            # أنشئ نص شامل للـ embedding
            embedding_text = _build_embedding_text(c)

            # احسب الـ vector
            vector = embedder.encode(embedding_text).tolist()

            # جهّز البيانات
            skills = c.get("skills", [])
            properties = {
                "file_name":        c.get("file_name", ""),
                "full_text":        c.get("text", "")[:2000],
                "skills":           json.dumps(skills if isinstance(skills, list) else list(skills)),
                "top_category":     c.get("top_category", "") or "",
                "education_level":  c.get("education_level", "") or "",
                "experience_years": float(c.get("experience_years") or 0),
                "email":            c.get("email", "") or "",
                "language":         c.get("language", "") or "",
                "total_score":      float(c.get("total_score") or 0),
            }

            batch.add_data_object(
                data_object=properties,
                class_name="Candidate",
                vector=vector,
            )
            count += 1
            print(f"  📥 Indexed: {c.get('file_name')}")

    print(f"✅ Indexed {count} candidates in Weaviate")
    return count


def _build_embedding_text(candidate: dict) -> str:
    """
    بنشئ نص مركّز للـ embedding
    بيجمع أهم المعلومات عن المرشح
    """
    parts = []

    skills = candidate.get("skills", [])
    if isinstance(skills, list) and skills:
        parts.append("Skills: " + ", ".join(skills))

    if candidate.get("top_category"):
        parts.append(f"Domain: {candidate['top_category']}")

    if candidate.get("education_level"):
        parts.append(f"Education: {candidate['education_level']}")

    if candidate.get("experience_years"):
        parts.append(f"Experience: {candidate['experience_years']} years")

    # أضف جزء من النص الأصلي
    text = candidate.get("text", "")
    if text:
        parts.append(text[:500])

    return " | ".join(parts)


# ─── Search ────────────────────────────────────────────────
def search_candidates(
    query: str,
    top_k: int = 5,
    min_score: float = 0.0,
) -> list[dict]:
    """
    ابحث عن مرشحين بالسؤال الطبيعي.

    Args:
        query: السؤال بالعربي أو الإنجليزي
        top_k: عدد النتائج
        min_score: الحد الأدنى للـ similarity

    Returns:
        قائمة المرشحين المطابقين مع scores
    """
    client = get_client()

    # احسب vector للسؤال
    query_vector = embedder.encode(query).tolist()

    try:
        result = (
            client.query
            .get("Candidate", [
                "file_name", "skills", "education_level",
                "experience_years", "email", "top_category",
                "total_score", "language"
            ])
            .with_near_vector({"vector": query_vector})
            .with_limit(top_k)
            .with_additional(["certainty", "distance"])
            .do()
        )

        candidates = result.get("data", {}).get("Get", {}).get("Candidate", [])

        # نظّف النتائج
        output = []
        for c in candidates:
            certainty = c.get("_additional", {}).get("certainty", 0)
            if certainty >= min_score:
                skills = c.get("skills", "[]")
                try:
                    skills = json.loads(skills)
                except Exception:
                    skills = []

                output.append({
                    "file_name":        c.get("file_name"),
                    "skills":           skills,
                    "education_level":  c.get("education_level"),
                    "experience_years": c.get("experience_years"),
                    "email":            c.get("email"),
                    "top_category":     c.get("top_category"),
                    "total_score":      c.get("total_score"),
                    "language":         c.get("language"),
                    "similarity":       round(certainty * 100, 1),
                })

        return output

    except Exception as e:
        logger.error(f"Search error: {e}")
        return []


def get_indexed_count() -> int:
    """كم مرشح مخزن في Weaviate"""
    try:
        client = get_client()
        result = client.query.aggregate("Candidate").with_meta_count().do()
        return result["data"]["Aggregate"]["Candidate"][0]["meta"]["count"]
    except Exception:
        return 0