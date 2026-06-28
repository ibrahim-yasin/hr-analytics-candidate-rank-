"use client";

import { useState } from "react";

type Candidate = {
  file_name?: string;
  job_title?: string;
  total_score?: number;
  final_status?: string;
  experience_years?: number;
  education_level?: string;
  recommendation?: string;
};

type RankResponse = {
  count: number;
  results: Candidate[];
};

// مؤقتًا خليه مباشر عشان نتأكد إنه يضرب FastAPI مش Next.js
const API_URL = "http://localhost:8000";

export default function RankPage() {
  const [jobDescription, setJobDescription] = useState(
    "We are looking for a Python Developer with SQL and communication skills."
  );

  const [data, setData] = useState<RankResponse | null>(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState("");

  async function runRanking() {
    setLoading(true);
    setError("");
    setData(null);

    try {
      const res = await fetch(`${API_URL}/rank`, {
        method: "POST",
        headers: {
          "Content-Type": "application/json",
        },
        body: JSON.stringify({
          job_description: jobDescription,
          cv_folder: "data/raw",
          required_skills: null,
          min_experience: 0,
          rebuild_vector_index: false,
        }),
      });

      const text = await res.text();

      let json;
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
        throw new Error(json.detail || "Ranking request failed");
      }

      setData(json);
    } catch (err) {
      setError(err instanceof Error ? err.message : "Unknown error");
    } finally {
      setLoading(false);
    }
  }

  return (
    <main className="min-h-screen bg-slate-950 text-white p-8">
      <div className="mx-auto max-w-6xl">
        <h1 className="text-4xl font-bold mb-2">Candidate Ranking</h1>

        <p className="text-slate-400 mb-2">
          رتّب المرشحين حسب وصف الوظيفة.
        </p>

        <p className="text-sm text-slate-500 mb-6">
          Backend API: {API_URL}
        </p>

        <textarea
          value={jobDescription}
          onChange={(e) => setJobDescription(e.target.value)}
          className="w-full min-h-44 rounded-xl bg-slate-900 border border-slate-700 p-4 outline-none"
        />

        <button
          onClick={runRanking}
          disabled={loading || !jobDescription.trim()}
          className="mt-4 rounded-xl bg-purple-600 px-6 py-3 font-semibold disabled:opacity-50"
        >
          {loading ? "Running..." : "Run Ranking"}
        </button>

        {error && (
          <div className="mt-4 rounded-xl border border-red-500 bg-red-950 p-4 text-red-200 whitespace-pre-wrap">
            {error}
          </div>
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
                      <th className="p-3 text-left">Status</th>
                      <th className="p-3 text-left">Experience</th>
                      <th className="p-3 text-left">Recommendation</th>
                    </tr>
                  </thead>

                  <tbody>
                    {data.results.map((c, i) => (
                      <tr key={i} className="border-t border-slate-800">
                        <td className="p-3">{c.file_name || "N/A"}</td>
                        <td className="p-3">{c.job_title || "N/A"}</td>
                        <td className="p-3">
                          {c.total_score !== undefined ? c.total_score : "N/A"}
                        </td>
                        <td className="p-3">{c.final_status || "N/A"}</td>
                        <td className="p-3">
                          {c.experience_years !== undefined
                            ? c.experience_years
                            : "N/A"}
                        </td>
                        <td className="p-3">{c.recommendation || "N/A"}</td>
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