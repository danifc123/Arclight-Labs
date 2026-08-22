export default function Home() {
  return (
    <div className="flex flex-1 flex-col items-center justify-center bg-zinc-50 font-sans dark:bg-black">
      <main className="flex w-full max-w-2xl flex-col items-center gap-6 px-8 py-32 text-center">
        <span className="rounded-full border border-zinc-200 px-3 py-1 text-xs font-medium tracking-wide text-zinc-500 dark:border-zinc-800 dark:text-zinc-400">
          ARCLIGHT LABS
        </span>
        <h1 className="text-4xl font-semibold tracking-tight text-black dark:text-zinc-50">
          Compass
        </h1>
        <p className="max-w-md text-lg leading-8 text-zinc-600 dark:text-zinc-400">
          The research copilot Arclight Labs scientists use to query the AI/ML
          literature in natural language, with answers grounded in the source
          papers.
        </p>
        <p className="text-sm text-zinc-400 dark:text-zinc-600">
          Chat UI under construction — the backend ingestion + retrieval
          pipeline is live; see the repository README for current status.
        </p>
      </main>
    </div>
  );
}
