async function request(path, options) {
  let response
  try {
    response = await fetch(`/api/${path}`, options)
  } catch {
    throw new Error('Backend unreachable. Try again once it is back.')
  }
  const body = await response.json().catch(() => null)
  if (!response.ok) throw new Error(body?.error ?? `Request failed (${response.status})`)
  return body
}

export const get = (path, options) => request(path, options)

export const post = (path, body = {}) =>
  request(path, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(body),
  })

export function upload(file) {
  const body = new FormData()
  body.append('file', file)
  return request('upload', { method: 'POST', body })
}
