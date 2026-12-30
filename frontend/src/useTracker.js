import { useCallback, useEffect, useRef, useState } from 'react'
import { get, post } from './api'

const POLL_MS = 300
const TIMEOUT_MS = 5000
const MISSES_ALLOWED = 1

export function useTracker() {
  const [state, setState] = useState(null)
  const [reachable, setReachable] = useState(true)
  const [error, setError] = useState(null)

  const asked = useRef(0)
  const shown = useRef(0)
  const misses = useRef(0)

  const refresh = useCallback(async () => {
    const turn = ++asked.current
    try {
      const next = await get('state', { signal: AbortSignal.timeout(TIMEOUT_MS) })
      misses.current = 0
      setReachable(true)
      if (turn < shown.current) return
      shown.current = turn
      setState(next)
    } catch {
      misses.current += 1
      if (misses.current > MISSES_ALLOWED) setReachable(false)
    }
  }, [])

  useEffect(() => {
    let timer
    let stopped = false
    const poll = async () => {
      await refresh()
      if (!stopped) timer = setTimeout(poll, POLL_MS)
    }
    poll()
    return () => {
      stopped = true
      clearTimeout(timer)
    }
  }, [refresh])

  const run = useCallback(
    async (task) => {
      setError(null)
      try {
        const result = await task()
        await refresh()
        return result
      } catch (e) {
        setError(e.message)
      }
    },
    [refresh],
  )

  const send = useCallback((path, body) => run(() => post(path, body)), [run])

  const dismiss = useCallback(() => setError(null), [])

  return { state, reachable, error, dismiss, run, send }
}
