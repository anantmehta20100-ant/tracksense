import FeedMessage from './FeedMessage'
import Outlines from './Outlines'
import Stream from './Stream'

const SHOWS_VIDEO = ['paused', 'running', 'ended']

const drawn = ({ time, objects }) => [time, ...objects.map((o) => `${o.id} ${o.state} ${o.uncertain}`)].join()

export default function Feed({ state, reachable, selected, onMark, send }) {
  if (!reachable || !SHOWS_VIDEO.includes(state?.status)) {
    return <FeedMessage state={state} reachable={reachable} send={send} />
  }
  const { status, source, size, objects } = state
  return (
    <div className="flex justify-center border border-ink bg-ink">
      <div
        style={{ '--ratio': size[0] / size[1] }}
        className="relative aspect-(--ratio) w-[min(100%,calc(76vh*var(--ratio)))]"
      >
        <Stream key={`${source?.type}:${source?.id}`} still={status === 'running' ? null : drawn(state)} />
        <Outlines objects={objects} selected={selected} onMark={onMark} />
      </div>
    </div>
  )
}
