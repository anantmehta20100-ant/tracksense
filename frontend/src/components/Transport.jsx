import { clock } from '../format'
import Button from './Button'
import Timeline from './Timeline'

export default function Transport({ state, reachable, send }) {
  if (!state) return null
  const { source, status, time, duration, hands, events } = state
  const isFile = source?.type === 'file'
  const playing = status === 'running'
  const playable = playing || status === 'paused'

  return (
    <fieldset disabled={!reachable} className="min-w-0">
      {isFile && duration > 0 && <Timeline time={time} duration={duration} events={events} />}
      <div className="flex flex-wrap items-center gap-3 pt-3">
        {isFile && playable && (
          <Button primary onClick={() => send('play', { playing: !playing })}>
            {playing ? 'Pause' : 'Play'}
          </Button>
        )}
        {isFile && status !== 'error' && (
          <Button primary={status === 'ended'} disabled={status === 'loading'} onClick={() => send('restart')}>
            Restart
          </Button>
        )}
        <Button disabled={!source} onClick={() => send('reset')}>
          Reset
        </Button>
        {source && (
          <p className="font-mono text-[0.8125rem]">
            {clock(time)}
            {isFile && duration > 0 && <span className="text-ink/70"> of {clock(duration)}</span>}
          </p>
        )}
        <label className="flex min-h-10 cursor-pointer items-center gap-3 sm:ml-auto">
          <input
            type="checkbox"
            checked={hands}
            onChange={(e) => send('hands', { enabled: e.target.checked })}
            className="size-5 cursor-pointer appearance-none border border-ink bg-clip-content p-[3px] outline-offset-2 outline-ink checked:bg-ink focus-visible:outline-2"
          />
          Hands carry contamination
          <span aria-hidden="true" className="w-7 font-mono text-[0.8125rem]">{hands ? 'On' : 'Off'}</span>
        </label>
      </div>
    </fieldset>
  )
}
