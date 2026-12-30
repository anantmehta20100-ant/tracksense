const MARKS = { source: 'stroke-accent', contaminated: 'stroke-accent', possible: 'stroke-ink', uncertain: 'stroke-ink', gap: 'stroke-ink' }

export default function Timeline({ time, duration, events }) {
  const at = (t) => `${Math.min(100, (t / duration) * 100)}%`
  return (
    <svg aria-hidden="true" className="block h-4 w-full border-x border-b border-ink">
      <rect width={at(time)} height="100%" className="fill-ink/15" />
      {events
        .filter((e) => MARKS[e.kind])
        .map((e) => (
          <line key={e.seq} x1={at(e.time)} x2={at(e.time)} y1="0" y2="100%" strokeWidth="3" className={MARKS[e.kind]} />
        ))}
    </svg>
  )
}
