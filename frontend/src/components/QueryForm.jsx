import { useState } from 'react'

const EXAMPLE_QUERIES = [
  {
    label: 'Correct',
    question: 'What is the liability cap in the Falcon Well Services well intervention agreement?',
    supplier: 'Falcon Well Services',
  },
  {
    label: 'Incorrect',
    question: 'Does the Vantage Energy Logistics transport agreement cover pandemics under force majeure?',
    supplier: 'Vantage Energy Logistics LLC',
  },
  {
    label: 'Ambiguous',
    question: 'What is the liability cap in this agreement?',
    supplier: 'Petrotech Equipment Co.',
  },
]

export default function QueryForm({ suppliers, contractTypes, onSubmit, loading }) {
  const [question, setQuestion] = useState('')
  const [supplier, setSupplier] = useState('')
  const [contractType, setContractType] = useState('')

  function handleSubmit(e) {
    e.preventDefault()
    if (!question.trim()) return
    onSubmit({
      question: question.trim(),
      filters: {
        ...(supplier ? { supplier } : {}),
        ...(contractType ? { contract_type: contractType } : {}),
      },
    })
  }

  function applyExample(example) {
    setQuestion(example.question)
    setSupplier(example.supplier)
    setContractType('')
  }

  return (
    <form onSubmit={handleSubmit} className="space-y-4">
      <div className="flex flex-wrap gap-2">
        {EXAMPLE_QUERIES.map((example) => (
          <button
            key={example.label}
            type="button"
            onClick={() => applyExample(example)}
            className="text-xs px-2.5 py-1 rounded-full border border-gray-300 text-gray-600 hover:bg-gray-50"
          >
            Try: {example.label} branch
          </button>
        ))}
      </div>

      <textarea
        value={question}
        onChange={(e) => setQuestion(e.target.value)}
        placeholder="What is the liability cap in the Falcon Well Services well intervention agreement?"
        rows={3}
        className="w-full rounded-lg border border-gray-300 px-3 py-2 text-sm focus:outline-none focus:ring-2 focus:ring-indigo-400"
      />

      <div className="flex flex-wrap gap-3">
        <select
          value={supplier}
          onChange={(e) => setSupplier(e.target.value)}
          className="rounded-lg border border-gray-300 px-3 py-2 text-sm"
        >
          <option value="">Any supplier</option>
          {suppliers.map((s) => (
            <option key={s} value={s}>{s}</option>
          ))}
        </select>

        <select
          value={contractType}
          onChange={(e) => setContractType(e.target.value)}
          className="rounded-lg border border-gray-300 px-3 py-2 text-sm"
        >
          <option value="">Any contract type</option>
          {contractTypes.map((c) => (
            <option key={c} value={c}>{c}</option>
          ))}
        </select>

        <button
          type="submit"
          disabled={loading || !question.trim()}
          className="ml-auto rounded-lg bg-indigo-600 px-4 py-2 text-sm font-semibold text-white disabled:opacity-50 hover:bg-indigo-700"
        >
          {loading ? 'Running CRAG pipeline…' : 'Ask'}
        </button>
      </div>
    </form>
  )
}
