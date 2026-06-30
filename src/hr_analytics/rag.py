"""
Professional RAG Search Layer for Candidate CVs

Uses:
- Weaviate for vector storage/search
- SentenceTransformers for multilingual embeddings

Supports:
- Arabic and English queries
- Candidate indexing
- Semantic search
- Score filtering
- Final re-ranking using semantic similarity + pipeline total_score
"""

from __future__ import annotations

import json
import logging
import os
import uuid
from functools import lru_cache
from typing import Any

import weaviate
from sentence_transformers import SentenceTransformer


logger = logging.getLogger(__name__)


# ─── Configuration ─────────────────────────────────────────
WEAVIATE_URL = os.getenv("WEAVIATE_URL", "http://localhost:8080")
CLASS_NAME = os.getenv("WEAVIATE_CLASS_NAME", "Candidate")

MODEL_NAME = os.getenv(
    "EMBEDDING_MODEL_NAME",
    "paraphrase-multilingual-MiniLM-L12-v2",
)

DEFAULT_TEXT_LIMIT = int(os.getenv("RAG_FULL_TEXT_LIMIT", "5000"))
DEFAULT_EMBEDDING_TEXT_LIMIT = int(os.getenv("RAG_EMBEDDING_TEXT_LIMIT", "1500"))


# ─── Schema ────────────────────────────────────────────────
SCHEMA: dict[str, Any] = {
    "class": CLASS_NAME,
    "description": "CV data for candidate semantic search and ranking",
    "vectorizer": "none",
    "properties": [
        {"name": "file_name", "dataType": ["text"]},
        {"name": "file_path", "dataType": ["text"]},
        {"name": "candidate_name", "dataType": ["text"]},
        {"name": "job_title", "dataType": ["text"]},
        {"name": "full_text", "dataType": ["text"]},
        {"name": "skills", "dataType": ["text"]},
        {"name": "top_category", "dataType": ["text"]},
        {"name": "education_level", "dataType": ["text"]},
        {"name": "experience_years", "dataType": ["number"]},
        {"name": "email", "dataType": ["text"]},
        {"name": "phone", "dataType": ["text"]},
        {"name": "language", "dataType": ["text"]},
        {"name": "total_score", "dataType": ["number"]},
        {"name": "required_skills_score", "dataType": ["number"]},
        {"name": "matched_required_skills", "dataType": ["text"]},
        {"name": "missing_required_skills", "dataType": ["text"]},
    ],
}


# ─── Lazy Load Model ───────────────────────────────────────
@lru_cache(maxsize=1)
def get_embedder() -> SentenceTransformer:
    """
    Load embedding model once only.

    Lazy loading keeps app startup cleaner and avoids loading the model
    before it is actually needed.
    """
    logger.info("Loading embedding model: %s", MODEL_NAME)
    model = SentenceTransformer(MODEL_NAME)
    logger.info("Embedding model loaded successfully")
    return model


# ─── Weaviate Client ───────────────────────────────────────
def get_client() -> weaviate.Client:
    """
    Create Weaviate client.

    This version matches weaviate-client v3 style.
    """
    return weaviate.Client(WEAVIATE_URL)


def check_weaviate_ready() -> bool:
    """
    Check if Weaviate is running and reachable.
    """
    try:
        client = get_client()
        return bool(client.is_ready())
    except Exception as exc:
        logger.error("Weaviate is not reachable at %s: %s", WEAVIATE_URL, exc)
        return False


# ─── Schema Management ─────────────────────────────────────
def init_schema() -> None:
    """
    Create Weaviate schema if it does not exist.
    """
    client = get_client()

    if not check_weaviate_ready():
        raise ConnectionError(f"Weaviate is not ready at {WEAVIATE_URL}")

    try:
        existing_schema = client.schema.get()
        existing_classes = [
            item.get("class")
            for item in existing_schema.get("classes", [])
        ]

        if CLASS_NAME not in existing_classes:
            client.schema.create_class(SCHEMA)
            logger.info("Weaviate schema created: %s", CLASS_NAME)
            print(f"✅ Weaviate schema created: {CLASS_NAME}")
        else:
            logger.info("Weaviate schema already exists: %s", CLASS_NAME)
            print(f"✅ Weaviate schema already exists: {CLASS_NAME}")

    except Exception as exc:
        logger.exception("Failed to initialize Weaviate schema")
        raise RuntimeError(f"Weaviate schema initialization failed: {exc}") from exc


def reset_schema() -> None:
    """
    Delete and recreate Candidate schema.

    Warning:
        This deletes all indexed candidates.
    """
    client = get_client()

    try:
        client.schema.delete_class(CLASS_NAME)
        print(f"🗑️ Old schema deleted: {CLASS_NAME}")
    except Exception:
        logger.warning("Schema did not exist or could not be deleted: %s", CLASS_NAME)

    init_schema()


# ─── Indexing ──────────────────────────────────────────────
def index_candidates(
    candidates: list[dict[str, Any]],
    reset_first: bool = False,
    batch_size: int = 10,
) -> int:
    """
    Index parsed candidates in Weaviate.

    Args:
        candidates:
            List of parsed candidate dictionaries.
        reset_first:
            If True, delete old schema and recreate it before indexing.
        batch_size:
            Number of objects per Weaviate batch.

    Returns:
        Number of successfully submitted candidates.
    """
    if reset_first:
        reset_schema()
    else:
        init_schema()

    if not candidates:
        logger.warning("No candidates provided for indexing")
        return 0

    client = get_client()
    embedder = get_embedder()

    indexed_count = 0

    try:
        with client.batch as batch:
            batch.batch_size = batch_size

            for candidate in candidates:
                embedding_text = build_embedding_text(candidate)

                if not embedding_text.strip():
                    logger.warning(
                        "Skipping candidate with empty embedding text: %s",
                        candidate.get("file_name"),
                    )
                    continue

                vector = embedder.encode(embedding_text).tolist()
                properties = build_candidate_properties(candidate)

                object_uuid = _build_candidate_uuid(candidate)

                batch.add_data_object(
                    data_object=properties,
                    class_name=CLASS_NAME,
                    vector=vector,
                    uuid=object_uuid,
                )

                indexed_count += 1

                logger.info(
                    "Indexed candidate: %s | total_score=%s | text_len=%s",
                    candidate.get("file_name"),
                    candidate.get("total_score"),
                    len(str(candidate.get("text") or "")),
                )

        print(f"✅ Indexed {indexed_count} candidates in Weaviate")
        return indexed_count

    except Exception as exc:
        logger.exception("Failed to index candidates")
        raise RuntimeError(f"Candidate indexing failed: {exc}") from exc


def build_candidate_properties(candidate: dict[str, Any]) -> dict[str, Any]:
    """
    Convert candidate dictionary into Weaviate properties.
    """
    skills = _safe_list(candidate.get("skills"))
    matched_required = _safe_list(candidate.get("matched_required_skills"))
    missing_required = _safe_list(candidate.get("missing_required_skills"))

    return {
        "file_name": _safe_text(candidate.get("file_name")),
        "file_path": _safe_text(candidate.get("file_path")),
        "candidate_name": _safe_text(candidate.get("candidate_name")),
        "job_title": _safe_text(candidate.get("job_title")),
        "full_text": _safe_text(candidate.get("text"))[:DEFAULT_TEXT_LIMIT],
        "skills": _to_json(skills),
        "top_category": _safe_text(candidate.get("top_category")),
        "education_level": _safe_text(candidate.get("education_level")),
        "experience_years": _safe_float(candidate.get("experience_years")),
        "email": _safe_text(candidate.get("email")),
        "phone": _safe_text(candidate.get("phone")),
        "language": _safe_text(candidate.get("language")),
        "total_score": _safe_float(candidate.get("total_score")),
        "required_skills_score": _safe_float(candidate.get("required_skills_score")),
        "matched_required_skills": _to_json(matched_required),
        "missing_required_skills": _to_json(missing_required),
    }


def build_embedding_text(candidate: dict[str, Any]) -> str:
    """
    Build a focused text representation for embeddings.

    The order matters:
    important fields like job title, skills, and category are placed first.
    """
    parts: list[str] = []

    candidate_name = _safe_text(candidate.get("candidate_name"))
    job_title = _safe_text(candidate.get("job_title"))
    top_category = _safe_text(candidate.get("top_category"))
    education = _safe_text(candidate.get("education_level"))
    experience = _safe_float(candidate.get("experience_years"))
    text = _safe_text(candidate.get("text"))
    skills = _safe_list(candidate.get("skills"))
    matched_required = _safe_list(candidate.get("matched_required_skills"))

    if candidate_name:
        parts.append(f"Candidate name: {candidate_name}")

    if job_title:
        parts.append(f"Job title: {job_title}")

    if skills:
        skills_text = ", ".join(skills)
        parts.append(f"Skills: {skills_text}")
        parts.append(f"Technical expertise: {skills_text}")

    if matched_required:
        parts.append(f"Matched job requirements: {', '.join(matched_required)}")

    if top_category:
        parts.append(f"Domain: {top_category}")
        parts.append(f"Specialization: {top_category}")

    if education:
        parts.append(f"Education: {education}")

    if experience:
        parts.append(f"Experience: {experience} years")

    if text:
        parts.append(text[:DEFAULT_EMBEDDING_TEXT_LIMIT])

    return " | ".join(parts).strip()


# ─── Search ────────────────────────────────────────────────
def search_candidates(
    query: str,
    top_k: int = 5,
    candidate_k: int = 50,
    min_score: float = 0.50,
    semantic_weight: float = 0.80,
    ranking_weight: float = 0.20,
) -> list[dict[str, Any]]:
    """
    Search candidates using natural language query.

    Args:
        query:
            Arabic or English search question.
        top_k:
            Final number of returned candidates.
        candidate_k:
            Number of candidates retrieved from Weaviate before filtering/reranking.
        min_score:
            Minimum semantic similarity as 0-1.
            Example: 0.50 means 50%.
        semantic_weight:
            Weight of vector similarity in final score.
        ranking_weight:
            Weight of existing pipeline total_score in final score.

    Returns:
        List of candidates sorted by final_score.
    """
    query = _safe_text(query)

    if not query:
        return []

    if not check_weaviate_ready():
        logger.error("Cannot search because Weaviate is not ready")
        return []

    try:
        client = get_client()
        embedder = get_embedder()

        enhanced_query = enhance_query(query)
        query_vector = embedder.encode(enhanced_query).tolist()

        result = (
            client.query
            .get(
                CLASS_NAME,
                [
                    "file_name",
                    "file_path",
                    "candidate_name",
                    "job_title",
                    "skills",
                    "top_category",
                    "education_level",
                    "experience_years",
                    "email",
                    "phone",
                    "language",
                    "total_score",
                    "required_skills_score",
                    "matched_required_skills",
                    "missing_required_skills",
                ],
            )
            .with_near_vector({"vector": query_vector})
            .with_limit(max(candidate_k, top_k))
            .with_additional(["certainty", "distance"])
            .do()
        )

        raw_candidates = (
            result.get("data", {})
            .get("Get", {})
            .get(CLASS_NAME, [])
        )

        output: list[dict[str, Any]] = []

        for candidate in raw_candidates:
            similarity = _extract_similarity(candidate)

            if similarity < min_score * 100:
                continue

            total_score = _safe_float(candidate.get("total_score"))
            final_score = _calculate_final_score(
                semantic_similarity=similarity,
                total_score=total_score,
                semantic_weight=semantic_weight,
                ranking_weight=ranking_weight,
            )

            output.append(
                {
                    "file_name": candidate.get("file_name"),
                    "file_path": candidate.get("file_path"),
                    "candidate_name": candidate.get("candidate_name"),
                    "job_title": candidate.get("job_title"),
                    "skills": _from_json(candidate.get("skills"), []),
                    "top_category": candidate.get("top_category"),
                    "education_level": candidate.get("education_level"),
                    "experience_years": candidate.get("experience_years"),
                    "email": candidate.get("email"),
                    "phone": candidate.get("phone"),
                    "language": candidate.get("language"),
                    "total_score": total_score,
                    "required_skills_score": _safe_float(
                        candidate.get("required_skills_score")
                    ),
                    "matched_required_skills": _from_json(
                        candidate.get("matched_required_skills"),
                        [],
                    ),
                    "missing_required_skills": _from_json(
                        candidate.get("missing_required_skills"),
                        [],
                    ),
                    "similarity_score": round(similarity, 2),
                    "final_score": final_score,
                }
            )

        output.sort(
            key=lambda item: (
                item["final_score"],
                item["similarity_score"],
                item["total_score"],
            ),
            reverse=True,
        )

        return output[:top_k]

    except Exception as exc:
        logger.exception("Candidate search failed: %s", exc)
        return []


def enhance_query(query: str) -> str:
    """
    Improve short or vague queries before embedding.

    Example:
        "python" becomes:
        "Candidate with skills, experience, and projects related to python"
    """
    normalized = query.strip()

    if len(normalized.split()) <= 3:
        return (
            "Candidate with relevant job title, skills, experience, "
            f"projects, and education related to: {normalized}"
        )

    return normalized


# ─── Stats / Debug ─────────────────────────────────────────
def get_indexed_count() -> int:
    """
    Return number of indexed candidates in Weaviate.
    """
    try:
        client = get_client()
        result = client.query.aggregate(CLASS_NAME).with_meta_count().do()

        return int(
            result["data"]["Aggregate"][CLASS_NAME][0]["meta"]["count"]
        )

    except Exception as exc:
        logger.warning("Could not get indexed count: %s", exc)
        return 0


def debug_search(
    query: str,
    top_k: int = 10,
    min_score: float = 0.0,
) -> None:
    """
    Print search results with scores for debugging.
    """
    print(f"\n🔍 Debug search: {query}")
    print("-" * 80)

    results = search_candidates(
        query=query,
        top_k=top_k,
        candidate_k=max(top_k * 3, 30),
        min_score=min_score,
    )

    if not results:
        print("❌ No results found.")
        print("Check:")
        print("1. Is Weaviate running?")
        print("2. Did you index candidates?")
        print("3. Is the query related to the CV content?")
        return

    for index, result in enumerate(results, start=1):
        print(
            f"{index}. {result.get('file_name')} | "
            f"semantic={result.get('similarity_score')} | "
            f"pipeline={result.get('total_score')} | "
            f"final={result.get('final_score')} | "
            f"title={result.get('job_title') or 'N/A'} | "
            f"category={result.get('top_category') or 'N/A'}"
        )

    print("-" * 80)


# ─── Internal Helpers ──────────────────────────────────────
def _extract_similarity(candidate: dict[str, Any]) -> float:
    """
    Extract similarity score from Weaviate additional fields.

    Returns:
        Similarity as percentage from 0 to 100.
    """
    additional = candidate.get("_additional", {}) or {}

    certainty = additional.get("certainty")
    if certainty is not None:
        return round(float(certainty) * 100, 2)

    distance = additional.get("distance")
    if distance is not None:
        distance = float(distance)
        similarity = max(0.0, min(100.0, (1.0 - distance) * 100))
        return round(similarity, 2)

    return 0.0


def _calculate_final_score(
    semantic_similarity: float,
    total_score: float,
    semantic_weight: float = 0.80,
    ranking_weight: float = 0.20,
) -> float:
    """
    Combine semantic similarity with existing ranking score.

    Both scores are expected to be 0-100.
    """
    semantic_weight = _clamp(semantic_weight, 0.0, 1.0)
    ranking_weight = _clamp(ranking_weight, 0.0, 1.0)

    weight_sum = semantic_weight + ranking_weight

    if weight_sum == 0:
        return round(semantic_similarity, 2)

    semantic_weight = semantic_weight / weight_sum
    ranking_weight = ranking_weight / weight_sum

    final_score = (
        semantic_similarity * semantic_weight
        + _clamp(total_score, 0.0, 100.0) * ranking_weight
    )

    return round(final_score, 2)


def _build_candidate_uuid(candidate: dict[str, Any]) -> str:
    """
    Build deterministic UUID to prevent duplicate candidates.

    Same file_name + email/file_path will update the same object UUID.
    """
    unique_key = "|".join(
        [
            _safe_text(candidate.get("file_name")),
            _safe_text(candidate.get("email")),
            _safe_text(candidate.get("file_path")),
        ]
    )

    if not unique_key.strip("|"):
        unique_key = json.dumps(candidate, ensure_ascii=False, sort_keys=True)[:500]

    return str(uuid.uuid5(uuid.NAMESPACE_DNS, unique_key))


def _safe_text(value: Any) -> str:
    """
    Convert value to safe string.
    """
    if value is None:
        return ""

    return str(value).strip()


def _safe_float(value: Any, default: float = 0.0) -> float:
    """
    Convert value to float safely.
    """
    try:
        if value is None or value == "":
            return default

        return float(value)

    except (TypeError, ValueError):
        return default


def _safe_list(value: Any) -> list[str]:
    """
    Convert value to clean list of strings.
    """
    if value is None:
        return []

    if isinstance(value, list):
        return [str(item).strip() for item in value if str(item).strip()]

    if isinstance(value, tuple | set):
        return [str(item).strip() for item in value if str(item).strip()]

    if isinstance(value, str):
        value = value.strip()

        if not value:
            return []

        try:
            loaded = json.loads(value)
            if isinstance(loaded, list):
                return [
                    str(item).strip()
                    for item in loaded
                    if str(item).strip()
                ]
        except json.JSONDecodeError:
            pass

        return [
            item.strip()
            for item in value.split(",")
            if item.strip()
        ]

    return []


def _to_json(value: Any) -> str:
    """
    Convert value to JSON string safely.
    """
    return json.dumps(value, ensure_ascii=False)


def _from_json(value: str | None, default: Any) -> Any:
    """
    Parse JSON safely.
    """
    if not value:
        return default

    try:
        return json.loads(value)
    except json.JSONDecodeError:
        return default
    except TypeError:
        return default


def _clamp(value: float, minimum: float, maximum: float) -> float:
    """
    Clamp value between minimum and maximum.
    """
    return max(minimum, min(maximum, value))


# ─── Quick Manual Test ─────────────────────────────────────
if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)

    print(f"Weaviate URL: {WEAVIATE_URL}")
    print(f"Class name: {CLASS_NAME}")
    print(f"Indexed candidates: {get_indexed_count()}")

    debug_search("HR candidate with onboarding payroll and employee relations")