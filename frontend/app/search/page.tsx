"use client";

import { useState } from "react";

type Candidate = {
  file_name?: string;
  job_title?: string;
  skills?: string[];

  similarity_score?: number;
  skill_match_percent?: number;
  semantic_score?: number;

  matched_skills_count?: number;
  required_skills_count?: number;
  missing_skills_count?: number;

  matched_query_skills?: string[];
  missing_query_skills?: string[];

  experience_years?: number;
  education_level?: string;
  email?: string;
};

type SearchResponse = {
  query: string;
  count: number;
  results: Candidate[];
};

type ApiErrorResponse = {
  detail?: unknown;
};

const API_URL = "http://localhost:8000";

function formatErrorDetail(detail: unknown): string {
  if (!detail) {
    return "Search request failed";
  }

  if (typeof detail === "string") {
    return detail;
  }

  try {
    return JSON.stringify(detail, null, 2);
  } catch {
    return String(detail);
  }
}

export default function SearchPage() {
  const [query, setQuery] = useState("Python");
  const [data, setData] = useState<SearchResponse | null>(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState("");

  async function runSearch() {
    setLoading(true);
    setError("");
    setData(null);

    try {
      const res = await fetch(`${API_URL}/search`, {
        method: "POST",
        headers: {
          "Content-Type": "application/json",
        },
        body: JSON.stringify({
          query,
          top_k: 10,
          candidate_k: 100,
          min_score: 0.0,
        }),
      });

      const text = await res.text();

      let json: SearchResponse | ApiErrorResponse;

      try {
        json = JSON.parse(text);
      } catch {
        throw new Error(
          `Backend did not return JSON. Make sure FastAPI is running on ${API_URL}. Response starts with: ${text.slice(
            0,
            120
          )}`
        );
      }

      if (!res.ok) {
        const errJson = json as ApiErrorResponse;
        throw new Error(formatErrorDetail(errJson.detail));
      }

      setData(json as SearchResponse);
    } catch (err) {
      setError(err instanceof Error ? err.message : String(err));
    } finally {
      setLoading(false);
    }
  }

  function getDisplayScore(candidate: Candidate) {
    if (candidate.skill_match_percent !== undefined) {
      return `${candidate.skill_match_percent}%`;
    }

    if (candidate.similarity_score !== undefined) {
      return `${candidate.similarity_score}%`;
    }

    return "N/A";
  }

  function getMatchedRatio(candidate: Candidate) {
    if (
      candidate.matched_skills_count !== undefined &&
      candidate.required_skills_count !== undefined
    ) {
      return `${candidate.matched_skills_count}/${candidate.required_skills_count}`;
    }

    return "-";
  }

  return (
    <main className="min-h-screen bg-slate-950 text-white p-8">
      <div className="mx-auto max-w-7xl">
        <h1 className="text-4xl font-bold mb-2">Candidate Search</h1>

        <p className="text-slate-400 mb-2">
          ابحث عن مرشحين حسب مهارة أو وصف.
        </p>

        <p className="text-sm text-slate-500 mb-6">
          مثال: C++, java, sql, python, excel, leadership
        </p>

        <input
          value={query}
          onChange={(e) => setQuery(e.target.value)}
          placeholder="Python, Java, HR, Excel..."
          className="w-full rounded-xl bg-slate-900 border border-slate-700 p-4 outline-none"
        />

        <button
          onClick={runSearch}
          disabled={loading || !query.trim()}
          className="mt-4 rounded-xl bg-purple-600 px-6 py-3 font-semibold disabled:opacity-50"
        >
          {loading ? "Searching..." : "Search"}
        </button>

        {error && (
          <pre className="mt-4 whitespace-pre-wrap rounded-xl border border-red-500 bg-red-950 p-4 text-red-200">
            {error}
          </pre>
        )}

        {data && (
          <section className="mt-8">
            <h2 className="text-2xl font-bold mb-3">
              Results: {data.count}
            </h2>

            {data.results.length === 0 ? (
              <div className="rounded-xl border border-yellow-500 bg-yellow-950 p-4 text-yellow-200">
                No candidates found.
              </div>
            ) : (
              <div className="overflow-x-auto rounded-xl border border-slate-700">
                <table className="w-full border-collapse">
                  <thead className="bg-slate-900">
                    <tr>
                      <th className="p-3 text-left">File</th>
                      <th className="p-3 text-left">Job Title</th>
                      <th className="p-3 text-left">Score</th>
                      <th className="p-3 text-left">Matched</th>
                      <th className="p-3 text-left">Experience</th>
                      <th className="p-3 text-left">Detected Skills</th>
                      <th className="p-3 text-left">Matched Skills</th>
                      <th className="p-3 text-left">Missing Skills</th>
                    </tr>
                  </thead>

                  <tbody>
                    {data.results.map((c, i) => (
                      <tr key={i} className="border-t border-slate-800 align-top">
                        <td className="p-3">{c.file_name || "N/A"}</td>

                        <td className="p-3">{c.job_title || "N/A"}</td>

                        <td className="p-3 font-bold text-purple-300">
                          {getDisplayScore(c)}
                        </td>

                        <td className="p-3">{getMatchedRatio(c)}</td>

                        <td className="p-3">
                          {c.experience_years !== undefined
                            ? c.experience_years
                            : "N/A"}
                        </td>

                        <td className="p-3">
                          {Array.isArray(c.skills) && c.skills.length > 0
                            ? c.skills.slice(0, 10).join(", ")
                            : "No skills detected"}
                        </td>

                        <td className="p-3 text-green-300">
                          {Array.isArray(c.matched_query_skills) &&
                          c.matched_query_skills.length > 0
                            ? c.matched_query_skills.join(", ")
                            : "-"}
                        </td>

                        <td className="p-3 text-red-300">
                          {Array.isArray(c.missing_query_skills) &&
                          c.missing_query_skills.length > 0
                            ? c.missing_query_skills.join(", ")
                            : "-"}
                        </td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            )}
          </section>
        )}
      </div>
    </main>
  );
}