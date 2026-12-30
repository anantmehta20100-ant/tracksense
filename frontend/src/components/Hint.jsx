const NO_SOURCE = {
  paused: 'No source marked. Select the object that holds the allergen, then press Play.',
  running: 'No source marked. Select the object that holds the allergen.',
  ended: 'The video ended with no source marked. Press Restart, mark the source, then press Play.',
}

function hintFor({ status, objects, message }) {
  if (!['paused', 'running', 'ended'].includes(status)) return null
  if (message) return message
  if (!objects.length) {
    return 'No objects found yet. Check that the counter is well lit and that each dish is fully in view.'
  }
  if (objects.every((o) => o.state === 'none')) return NO_SOURCE[status]
  if (!objects.some((o) => o.state === 'source')) {
    return 'The source can no longer be told apart from a similar object. If you know which one it is, mark it again.'
  }
  if (status === 'ended') return 'The video has ended. These are the final states.'
  return null
}

export default function Hint({ state, reachable }) {
  const hint = reachable && state && hintFor(state)
  return hint ? <p className="mt-4 border-t border-ink/30 pt-3 text-lg leading-snug">{hint}</p> : null
}
