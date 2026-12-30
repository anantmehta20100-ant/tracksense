import { clock, percent } from '../format'

function reason({ how }, previous) {
  const other = previous?.label ?? 'another object'
  if (how === 'source') return 'Marked as the allergen source'
  if (how === 'identity') return `May have been mixed up with ${other}`
  return `Touched ${other}`
}

export default function Chain({ id, chain }) {
  if (!chain.length) {
    return (
      <p id={id} className="mt-3 ml-5 text-ink/70">
        No contact with a source has been seen. A touch can be missed.
      </p>
    )
  }
  return (
    <ol id={id} aria-label="Contamination chain, oldest first" className="mt-4 ml-5">
      {chain.map((step, i) => (
        <li key={step.id} className="grid grid-cols-[4.5rem_minmax(0,1fr)] gap-x-3">
          <span className="font-mono text-[0.8125rem] leading-6">{clock(step.time)}</span>
          <div className={`relative border-l pl-4 ${i === chain.length - 1 ? 'border-transparent' : 'border-ink pb-4'}`}>
            <span aria-hidden="true" className="absolute top-2 -left-[5px] size-[9px] border border-accent bg-accent" />
            <p className="font-medium">{step.label}</p>
            <p className="leading-snug">{reason(step, chain[i - 1])}</p>
            {step.how !== 'source' && (
              <p className="mt-0.5 font-mono text-[0.8125rem] text-ink/70">Confidence {percent(step.confidence)}</p>
            )}
          </div>
        </li>
      ))}
    </ol>
  )
}
