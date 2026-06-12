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
        # ✅ إضافة جديدة: المسمى الوظيفي
        {"name": "job_title",        "dataType": ["text"]},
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
            # ✅ إصلاح 1: نص embedding أغنى بالمعلومات
            embedding_text = _build_embedding_text(c)

            # احسب الـ vector
            vector = embedder.encode(embedding_text).tolist()

            # جهّز البيانات
            skills = c.get("skills", [])
            properties = {
                "file_name":        c.get("file_name", ""),
                # ✅ إصلاح 2: زيادة حد النص من 2000 إلى 5000 حرف
                "full_text":        c.get("text", "")[:5000],
                "skills":           json.dumps(skills if isinstance(skills, list) else list(skills)),
                "top_category":     c.get("top_category", "") or "",
                "education_level":  c.get("education_level", "") or "",
                "experience_years": float(c.get("experience_years") or 0),
                "email":            c.get("email", "") or "",
                "language":         c.get("language", "") or "",
                "total_score":      float(c.get("total_score") or 0),
                # ✅ إصلاح 3: إضافة المسمى الوظيفي
                "job_title":        c.get("job_title", "") or "",
            }

            batch.add_data_object(
                data_object=properties,
                class_name="Candidate",
                vector=vector,
            )
            count += 1
            print(f"  📥 Indexed: {c.get('file_name')} | score={c.get('total_score')} | text_len={len(c.get('text',''))}")

    print(f"✅ Indexed {count} candidates in Weaviate")
    return count


def _build_embedding_text(candidate: dict) -> str:
    """
    بنشئ نص مركّز للـ embedding
    بيجمع أهم المعلومات عن المرشح

    ✅ التحسينات:
    - أضفنا المسمى الوظيفي job_title
    - زيادة حد النص من 500 إلى 1000 حرف
    - تكرار المهارات والتخصص لتقوية وزنهم في الـ vector
    """
    parts = []

    # ✅ المسمى الوظيفي له وزن عالي — نضيفه أول
    if candidate.get("job_title"):
        parts.append(f"Job title: {candidate['job_title']}")

    skills = candidate.get("skills", [])
    if isinstance(skills, list) and skills:
        skills_str = ", ".join(skills)
        # ✅ تكرار المهارات مرتين يزيد وزنها في الـ embedding
        parts.append(f"Skills: {skills_str}")
        parts.append(f"Technical expertise: {skills_str}")

    if candidate.get("top_category"):
        # ✅ تكرار التخصص أيضاً
        parts.append(f"Domain: {candidate['top_category']}")
        parts.append(f"Specialization: {candidate['top_category']}")

    if candidate.get("education_level"):
        parts.append(f"Education: {candidate['education_level']}")

    if candidate.get("experience_years"):
        parts.append(f"Experience: {candidate['experience_years']} years")

    # ✅ إصلاح 2: زيادة حد النص من 500 إلى 1000 حرف
    text = candidate.get("text", "")
    if text:
        parts.append(text[:1000])

    return " | ".join(parts)


# ─── Search ────────────────────────────────────────────────
def search_candidates(
    query: str,
    top_k: int = 5,
    # ✅ إصلاح 4: رفع الحد الأدنى من 0.0 إلى 0.5 لضمان جودة النتائج
    min_score: float = 0.5,
) -> list[dict]:
    """
    ابحث عن مرشحين بالسؤال الطبيعي.

    Args:
        query: السؤال بالعربي أو الإنجليزي
        top_k: عدد النتائج
        min_score: الحد الأدنى للـ similarity (0.5 = 50% تشابه كحد أدنى)

    Returns:
        قائمة المرشحين المطابقين مع scores مرتبة تنازلياً
    """
    client = get_client()

    # ✅ إصلاح 5: تحسين نص الاستعلام قبل التحويل لـ vector
    enhanced_query = _enhance_query(query)
    query_vector = embedder.encode(enhanced_query).tolist()

    try:
        result = (
            client.query
            .get("Candidate", [
                "file_name", "skills", "education_level",
                "experience_years", "email", "top_category",
                "total_score", "language", "job_title",
            ])
            .with_near_vector({"vector": query_vector})
            # ✅ إصلاح 6: نجيب ضعف top_k ونفلتر بعدين، بدل ما نقطع النتائج مبكراً
            .with_limit(top_k * 2)
            .with_additional(["certainty", "distance"])
            .do()
        )

        candidates = result.get("data", {}).get("Get", {}).get("Candidate", [])

        # نظّف النتائج وفلتر بالـ min_score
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
                    "job_title":        c.get("job_title"),
                    "similarity":       round(certainty * 100, 1),
                })

        # ✅ إصلاح 7: ترتيب النتائج بالـ similarity تنازلياً وإرجاع top_k فقط
        output.sort(key=lambda x: x["similarity"], reverse=True)
        return output[:top_k]

    except Exception as e:
        logger.error(f"Search error: {e}")
        return []


def _enhance_query(query: str) -> str:
    """
    ✅ جديد: تحسين نص الاستعلام قبل تحويله لـ vector
    بيساعد على مطابقة أفضل مع نصوص الـ CV
    """
    # لو السؤال قصير جداً، نضيف سياق
    if len(query.split()) < 4:
        return f"Candidate with skills and experience in: {query}"
    return query


def get_indexed_count() -> int:
    """كم مرشح مخزن في Weaviate"""
    try:
        client = get_client()
        result = client.query.aggregate("Candidate").with_meta_count().do()
        return result["data"]["Aggregate"]["Candidate"][0]["meta"]["count"]
    except Exception:
        return 0


# ─── Debug Helper ──────────────────────────────────────────
def debug_search(query: str, top_k: int = 10) -> None:
    """
    ✅ جديد: أداة تشخيص لمعرفة scores الكاملة بدون فلتر
    استخدمها لو النتائج مش صح عشان تشوف الأرقام
    """
    print(f"\n🔍 Debug search: '{query}'")
    print("-" * 50)
    results = search_candidates(query, top_k=top_k, min_score=0.0)
    if not results:
        print("❌ لا توجد نتائج أبداً — تحقق من Weaviate")
        return
    for r in results:
        status = "✅" if r["similarity"] >= 50 else "⚠️"
        print(f"{status} {r['file_name']}: {r['similarity']}% | {r.get('job_title','N/A')} | {r.get('top_category','N/A')}")
    print("-" * 50)
    print(f"💡 نصيحة: لو كل النتائج أقل من 50% → embedding text فقير")
    print(f"💡 نصيحة: لو النتائج عالية بس مش الشخص الصح → مشكلة في البيانات المخزنة\n")