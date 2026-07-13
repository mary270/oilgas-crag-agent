const API_BASE_URL = import.meta.env.VITE_API_BASE_URL || 'http://127.0.0.1:8000'

async function request(path, options) {
  const response = await fetch(`${API_BASE_URL}${path}`, {
    headers: { 'Content-Type': 'application/json' },
    ...options,
  })
  if (!response.ok) {
    const body = await response.text()
    throw new Error(`${response.status} ${response.statusText}: ${body}`)
  }
  return response.json()
}

export function getFilters() {
  return request('/filters')
}

export function postQuery(question, filters) {
  return request('/query', {
    method: 'POST',
    body: JSON.stringify({ question, filters }),
  })
}
