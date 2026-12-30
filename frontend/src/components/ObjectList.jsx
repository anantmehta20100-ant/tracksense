import { useRef } from 'react'
import Button from './Button'
import Chain from './Chain'
import { StateTag, UncertainTag } from './StateTag'

function ObjectRow({ object, open, disabled, onToggle, onMark }) {
  const { id, label, visible, state, state_label, uncertain, chain } = object
  const toggle = useRef(null)
  // This button goes away once the object is the source, so keep keyboard focus in the row.
  const mark = () => {
    toggle.current.focus()
    onMark()
  }
  return (
    <li className="border-b border-ink/30 py-3">
      <div className="flex items-center gap-3">
        <button
          ref={toggle}
          type="button"
          aria-expanded={open}
          aria-controls={`chain-${id}`}
          onClick={onToggle}
          className="grid min-w-0 grow cursor-pointer grid-cols-[1.25rem_minmax(0,1fr)] text-left outline-offset-2 outline-ink focus-visible:outline-2"
        >
          <span aria-hidden="true" className="pt-1 font-mono">{open ? '-' : '+'}</span>
          <span>
            <span className="font-serif text-2xl leading-tight">{label}</span>
            {!visible && <span className="ml-2 font-mono text-[0.8125rem] text-ink/70">Not in view</span>}
            <span className="mt-1 flex flex-wrap gap-1.5">
              <StateTag state={state}>{state_label}</StateTag>
              {uncertain && <UncertainTag />}
            </span>
          </span>
        </button>
        {state !== 'source' && (
          <Button disabled={disabled} aria-label={`Mark ${label} as source`} onClick={mark}>
            Mark as source
          </Button>
        )}
      </div>
      {open && <Chain id={`chain-${id}`} chain={chain} />}
    </li>
  )
}

export default function ObjectList({ state, reachable, selected, onSelect, onMark }) {
  const objects = state?.objects ?? []
  const stale = objects.length > 0 && (!reachable || ['camera_missing', 'error'].includes(state.status))
  return (
    <section aria-labelledby="objects" className="min-w-0 lg:row-span-2">
      <h2 id="objects" className="border-b border-ink pb-2 font-serif text-3xl leading-none">Objects</h2>
      {stale && <p className="border-b border-ink/30 py-3">Not live. These are the last known states.</p>}
      {!objects.length && <p className="py-3 text-ink/70">No objects yet. They are listed here once they are seen.</p>}
      <ul>
        {objects.map((o) => (
          <ObjectRow
            key={o.id}
            object={o}
            open={o.id === selected}
            disabled={!reachable}
            onToggle={() => onSelect(o.id === selected ? null : o.id)}
            onMark={() => onMark(o)}
          />
        ))}
      </ul>
    </section>
  )
}
