// Splits the synthesized answer on inline [Supplier, Section X] citations and
// renders each one as a color-coded pill: green if it passed the Phase 5 entailment
// check, red if it was flagged as unsupported, gray if the model produced a
// citation format we didn't expect. Makes the citation-verification step visible in
// the UI, not just in the API trace.
function AnswerText({ answer, citations, unsupportedClaims }) {
  const verified = new Set(citations)
  const unsupported = new Set(unsupportedClaims.map((c) => c.citation))
  const parts = answer.split(/(\[[^\]]+\])/g)

  return (
    <p className="leading-relaxed text-gray-800">
      {parts.map((part, i) => {
        const match = part.match(/^\[([^\]]+)\]$/)
        if (!match) return <span key={i}>{part}</span>

        const citation = match[1]
        const isUnsupported = unsupported.has(citation)
        const isVerified = verified.has(citation)
        const className = isUnsupported
          ? 'bg-red-100 text-red-800 border-red-300'
          : isVerified
            ? 'bg-emerald-100 text-emerald-800 border-emerald-300'
            : 'bg-gray-100 text-gray-600 border-gray-300'
        const title = isUnsupported
          ? 'Flagged: entailment check failed for this citation'
          : isVerified
            ? 'Verified: cited clause text supports this claim'
            : 'Citation not matched to a retrieved chunk'

        return (
          <span
            key={i}
            title={title}
            className={`inline-block mx-0.5 px-1.5 py-0.5 rounded border text-xs font-medium align-middle ${className}`}
          >
            {citation}
          </span>
        )
      })}
    </p>
  )
}

export default function AnswerView({ answer, citations, unsupportedClaims }) {
  return (
    <div className="space-y-3">
      <AnswerText answer={answer} citations={citations} unsupportedClaims={unsupportedClaims} />

      {unsupportedClaims.length > 0 && (
        <div className="border border-red-300 bg-red-50 rounded-lg p-3 space-y-2">
          <p className="text-sm font-semibold text-red-800">
            {unsupportedClaims.length} claim{unsupportedClaims.length > 1 ? 's' : ''} flagged as unsupported
          </p>
          {unsupportedClaims.map((claim, i) => (
            <div key={i} className="text-sm text-red-700">
              <span className="font-medium">&ldquo;{claim.claim}&rdquo;</span> cited against{' '}
              <span className="font-mono text-xs">[{claim.citation}]</span> — {claim.reason}
            </div>
          ))}
        </div>
      )}
    </div>
  )
}
