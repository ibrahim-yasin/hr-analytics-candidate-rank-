import Link from "next/link";

export default function HomePage() {
  return (
    <main className="min-h-screen bg-slate-950 text-white p-8">
      <div className="mx-auto max-w-4xl">
        <h1 className="text-5xl font-bold mb-4">TalentMatch AI</h1>

        <p className="text-slate-400 text-lg mb-8">
          HR Candidate Ranking System powered by FastAPI, Weaviate, and Next.js.
        </p>

        <div className="grid gap-4 md:grid-cols-3">
          <Link
            href="/ask"
            className="block rounded-2xl border border-slate-700 bg-slate-900 p-6 hover:bg-slate-800 transition"
          >
            <h2 className="text-2xl font-bold mb-2">Ask HR AI</h2>
            <p className="text-slate-400">
              اسأل مين أفضل مرشح، مين عنده مهارة، أو مين أسوأ مرشح.
            </p>
          </Link>

          <Link
            href="/rank"
            className="block rounded-2xl border border-slate-700 bg-slate-900 p-6 hover:bg-slate-800 transition"
          >
            <h2 className="text-2xl font-bold mb-2">Ranking</h2>
            <p className="text-slate-400">
              رتّب المرشحين حسب وصف الوظيفة.
            </p>
          </Link>

          <Link
            href="/search"
            className="block rounded-2xl border border-slate-700 bg-slate-900 p-6 hover:bg-slate-800 transition"
          >
            <h2 className="text-2xl font-bold mb-2">Search</h2>
            <p className="text-slate-400">
              ابحث عن مرشحين حسب المهارات.
            </p>
          </Link>
        </div>
      </div>
    </main>
  );
}