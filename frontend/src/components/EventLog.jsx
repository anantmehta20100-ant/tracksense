import { clock, percent } from '../format'

const KINDS = {
  source: ['Source', 'border-accent'],
  contaminated: ['Contaminated', 'border-accent'],
  possible: ['Possible', 'border-accent border-dashed'],
  uncertain: ['Uncertain', 'border-ink'],
  gap: ['No picture', 'border-ink'],
  contact: ['Contact', 'border-transparent'],
}

export default function EventLog({ events }) {
  return (
    <section aria-labelledby="events" className="min-w-0">
      <div className="flex items-baseline justify-between border-b border-ink pb-2">
        <h2 id="events" className="font-serif text-3xl leading-none">Event log</h2>
        <p className="font-mono text-[0.8125rem] text-ink/70">Newest first</p>
      </div>
      {!events.length && <p className="py-3 text-ink/70">Contacts and contamination are recorded here as they happen.</p>}
      <ol>
        {events.toReversed().map(({ seq, time, kind, text, confidence }) => {
          const [name, border] = KINDS[kind] ?? [kind, 'border-transparent']
          return (
            <li key={seq} className="border-b border-ink/30 py-2">
              <div className={`grid grid-cols-[4.5rem_minmax(0,1fr)] gap-x-3 border-l-4 pl-3 sm:grid-cols-[4.5rem_7.5rem_minmax(0,1fr)_auto] ${border}`}>
                <span className="font-mono text-[0.8125rem] leading-6">{clock(time)}</span>
                <span className="font-mono text-[0.8125rem] leading-6">{name}</span>
                <span className="col-start-2 sm:col-start-auto">{text}</span>
                {confidence != null && (
                  <span className="col-start-2 font-mono text-[0.8125rem] leading-6 text-ink/70 sm:col-start-auto">
                    Confidence {percent(confidence)}
                  </span>
                )}
              </div>
            </li>
          )
        })}
      </ol>
    </section>
  )
}
