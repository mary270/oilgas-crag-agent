import { useState } from 'react'

// Color-codes each correction_path_taken line by its leading [tag] so the CRAG
// pipeline's node-by-node execution reads as a visual timeline instead of a wall
// of log text — this is the brief's "make the correction visible, not a black box"
// goal, now in the UI rather than just server logs.
const TAG_STYLES = {
  retrieve: 'bg-sky-100 text-sky-700',
  grade: 'bg-purple-100 text-purple-700',
  correct: 'bg-emerald-100 text-emerald-700',
  incorrect: 'bg-amber-100 text-amber-700',
  ambiguous: 'bg-violet-100 text-violet-700',
  synthesize: 'bg-indigo-100 text-indigo-700',
  verify_citations: 'bg-teal-100 text-teal-700',
}

function parseLine(line) {
  const match = line.match(/^\s*\[([a-z_]+)\]\s*(.*)$/i)
  if (!match) return { tag: null, text: line }
  return { tag: match[1], text: match[2] }
}

export default function TraceView({ steps }) {
  const [expanded, setExpanded] = useState(true)

  return (
    <div className="border border-gray-200 rounded-lg">
      <button
        type="button"
        onClick={() => setExpanded((v) => !v)}
        className="w-full flex items-center justify-between px-4 py-2 text-sm font-semibold text-gray-700"
      >
        <span>Correction trace ({steps.length} steps)</span>
        <span className="text-gray-400">{expanded ? '▲' : '▼'}</span>
      </button>
      {expanded && (
        <ol className="border-t border-gray-200 divide-y divide-gray-100">
          {steps.map((line, i) => {
            const { tag, text } = parseLine(line)
            const tagClass = TAG_STYLES[tag] || 'bg-gray-100 text-gray-600'
            return (
              <li key={i} className="px-4 py-2 flex items-start gap-2 text-sm">
                <span className="text-gray-400 font-mono text-xs pt-0.5 w-5 shrink-0">{i + 1}</span>
                {tag && (
                  <span className={`shrink-0 px-1.5 py-0.5 rounded text-xs font-mono font-medium ${tagClass}`}>
                    {tag}
                  </span>
                )}
                <span className="text-gray-700 break-words">{text}</span>
              </li>
            )
          })}
        </ol>
      )}
    </div>
  )
}
