const STATUS = {
  idle: 'No input',
  loading: 'Loading',
  paused: 'Paused',
  running: 'Running',
  ended: 'Ended',
  camera_missing: 'Camera missing',
  error: 'Error',
}

function Reading({ label, children }) {
  return (
    <div className="flex gap-2">
      <dt className="text-ink/70">{label}</dt>
      <dd>{children}</dd>
    </div>
  )
}

export default function Header({ state, reachable }) {
  const status = reachable ? (STATUS[state?.status] ?? 'Connecting') : 'Backend unreachable'
  return (
    <header className="border-b border-ink">
      <div className="mx-auto flex max-w-[1600px] flex-wrap items-baseline justify-between gap-x-10 gap-y-1 px-4 py-3 sm:px-8">
        <h1 className="font-serif text-4xl leading-none sm:text-[2.75rem]">TrackSense</h1>
        <dl className="flex flex-wrap gap-x-6 gap-y-1 font-mono text-[0.8125rem]">
          <Reading label="Status">
            <span role="status">{status}</span>
          </Reading>
          {reachable && state?.device && <Reading label="Device">{state.device}</Reading>}
          {reachable && state?.status === 'running' && <Reading label="FPS">{state.fps.toFixed(1)}</Reading>}
        </dl>
      </div>
    </header>
  )
}
