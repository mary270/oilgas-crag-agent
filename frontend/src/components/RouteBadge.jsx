const ROUTE_STYLES = {
  correct: {
    label: 'Correct',
    className: 'bg-emerald-100 text-emerald-800 border-emerald-300',
    description: 'Retrieved clauses directly answered the question — no correction needed.',
  },
  incorrect: {
    label: 'Incorrect → corrected',
    className: 'bg-amber-100 text-amber-800 border-amber-300',
    description: 'Retrieved clauses did not address the question — query was rewritten and re-retrieved.',
  },
  ambiguous: {
    label: 'Ambiguous → combined',
    className: 'bg-violet-100 text-violet-800 border-violet-300',
    description: 'Retrieved clauses were on-topic but inconclusive — refined and corrective results were combined.',
  },
}

export default function RouteBadge({ route }) {
  const style = ROUTE_STYLES[route]
  if (!style) return null
  return (
    <div className="flex items-center gap-3">
      <span className={`inline-flex items-center px-3 py-1 rounded-full border text-sm font-semibold ${style.className}`}>
        {style.label}
      </span>
      <span className="text-sm text-gray-500">{style.description}</span>
    </div>
  )
}
