import { useEffect, useRef, useState } from 'react'

const RETRY_MS = 1000

// Browsers show an MJPEG frame only once the next one arrives, so a still picture is fetched on its own.
// It is fetched again whenever still changes. A live view has no still.
export default function Stream({ still }) {
  const image = useRef(null)
  const [attempt, setAttempt] = useState(0)
  const [hidden, setHidden] = useState(document.hidden)

  // Browsers allow six connections per site. Tabs in the background must not hold one each.
  useEffect(() => {
    const update = () => setHidden(document.hidden)
    document.addEventListener('visibilitychange', update)
    return () => document.removeEventListener('visibilitychange', update)
  }, [])

  useEffect(() => {
    const element = image.current
    if (hidden) {
      element.removeAttribute('src')
      return
    }
    element.src = `/api/${still ? 'frame' : 'stream'}?t=${Date.now()}`
    let timer
    element.onerror = () => {
      timer = setTimeout(() => setAttempt((n) => n + 1), RETRY_MS)
    }
    return () => {
      clearTimeout(timer)
      element.onerror = null
    }
  }, [still, attempt, hidden])

  // The browser keeps an MJPEG request open until src is removed.
  useEffect(() => {
    const element = image.current
    return () => element.removeAttribute('src')
  }, [])

  return <img ref={image} alt="Counter seen from above, with tracked objects outlined" className="block size-full text-paper" />
}
