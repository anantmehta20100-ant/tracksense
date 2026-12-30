import Button from './Button'

function describe(state, reachable) {
  if (!reachable) {
    return {
      title: 'Backend unreachable',
      lines: ['This page cannot reach TrackSense on this computer. Start it with run.ps1.', 'The page reconnects by itself.'],
    }
  }
  const { status, message } = state ?? {}
  if (status === 'idle') {
    return {
      title: 'Choose an input',
      lines: ['Pick a camera or a video file above, then press Open.', 'The camera should look straight down at the counter.'],
    }
  }
  if (status === 'camera_missing') {
    return {
      title: 'Camera missing',
      lines: [
        message,
        'Check that the camera is plugged in and that no other program is using it. TrackSense reconnects by itself. You can also open a video file instead.',
      ],
      // Opening the camera again clears every state, so it is not offered while there are states to keep.
      retry: !state.objects.length,
    }
  }
  if (status === 'error') {
    const advice = state.source ? 'Try again, or choose another input.' : 'Close TrackSense and start it again with run.ps1.'
    return { title: 'This did not work', lines: [message, advice], retry: true }
  }
  return { title: 'Loading', lines: [message ?? 'Connecting to TrackSense'] }
}

export default function FeedMessage({ state, reachable, send }) {
  const { title, lines, retry } = describe(state, reachable)
  const source = state?.source
  return (
    <div className="flex min-h-72 flex-col justify-end border border-ink p-5 sm:p-8 lg:aspect-video lg:max-h-[76vh] lg:w-full">
      <div role="status" className="max-w-xl">
        <h2 className="mb-3 font-serif text-4xl leading-tight sm:text-6xl">{title}</h2>
        {lines.filter(Boolean).map((line) => (
          <p key={line} className="mt-2 text-lg leading-snug wrap-anywhere">{line}</p>
        ))}
      </div>
      {retry && source && (
        <div className="mt-6">
          <Button primary onClick={() => send('input', { type: source.type, id: source.id })}>
            Try again
          </Button>
        </div>
      )}
    </div>
  )
}
