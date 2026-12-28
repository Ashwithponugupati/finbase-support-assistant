import { pdfUrl } from "../api.js";

export default function Sources({ sources }) {
  return (
    <div className="sources">
      <h3>{sources.length === 1 ? "Source" : "Sources"}</h3>
      {sources.map((s) => (
        <details key={s.id}>
          <summary>
            [{s.id}] {s.category}: {s.section}, page {s.page}
          </summary>
          <blockquote>{s.excerpt}</blockquote>
          <p>
            <a href={pdfUrl(s)} target="_blank" rel="noreferrer">Open {s.document}</a>
            <span> Match {Math.round(s.similarity * 100)}%</span>
          </p>
        </details>
      ))}
    </div>
  );
}
