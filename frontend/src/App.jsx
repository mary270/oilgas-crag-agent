import { useEffect, useState } from 'react'
import { getFilters, postQuery } from './api'
import QueryForm from './components/QueryForm'
import RouteBadge from './components/RouteBadge'
import AnswerView from './components/AnswerView'
import TraceView from './components/TraceView'

function App() {
  const [suppliers, setSuppliers] = useState([])
  const [contractTypes, setContractTypes] = useState([])
  const [filtersError, setFiltersError] = useState(null)

  const [result, setResult] = useState(null)
  const [loading, setLoading] = useState(false)
  const [error, setError] = useState(null)

  useEffect(() => {
    getFilters()
      .then((data) => {
        setSuppliers(data.suppliers)
        setContractTypes(data.contract_types)
      })
      .catch((e) => setFiltersError(e.message))
  }, [])

  async function handleSubmit({ question, filters }) {
    setLoading(true)
    setError(null)
    setResult(null)
    try {
      const data = await postQuery(question, filters)
      setResult(data)
    } catch (e) {
      setError(e.message)
    } finally {
      setLoading(false)
    }
  }

  return (
    <div className="min-h-screen bg-gray-50">
      <header className="border-b border-gray-200 bg-white">
        <div className="max-w-3xl mx-auto px-6 py-5">
          <h1 className="text-xl font-bold text-gray-900">Oil &amp; Gas Contract CRAG Agent</h1>
          <p className="text-sm text-gray-500 mt-1">
            Corrective RAG over a synthetic corpus of 18 procurement contracts — grades
            every retrieved clause, self-corrects on incorrect or ambiguous retrieval,
            and verifies its own citations before answering.
          </p>
        </div>
      </header>

      <main className="max-w-3xl mx-auto px-6 py-8 space-y-6">
        {filtersError && (
          <div className="rounded-lg border border-amber-300 bg-amber-50 px-4 py-3 text-sm text-amber-800">
            Could not load supplier/contract-type filters ({filtersError}). Is the API
            running at the configured VITE_API_BASE_URL?
          </div>
        )}

        <div className="bg-white rounded-xl border border-gray-200 p-5">
          <QueryForm
            suppliers={suppliers}
            contractTypes={contractTypes}
            onSubmit={handleSubmit}
            loading={loading}
          />
        </div>

        {error && (
          <div className="rounded-lg border border-red-300 bg-red-50 px-4 py-3 text-sm text-red-800">
            {error}
          </div>
        )}

        {result && (
          <div className="bg-white rounded-xl border border-gray-200 p-5 space-y-4">
            <RouteBadge route={result.route} />
            <AnswerView
              answer={result.answer}
              citations={result.citations}
              unsupportedClaims={result.unsupported_claims}
            />
            <TraceView steps={result.correction_path_taken} />
          </div>
        )}
      </main>
    </div>
  )
}

export default App
