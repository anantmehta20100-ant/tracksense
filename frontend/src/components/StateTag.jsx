const STYLES = {
  source: 'border-2 border-accent bg-accent text-white',
  contaminated: 'border-2 border-accent',
  possible: 'border-2 border-dashed border-accent',
  none: 'border-2 border-transparent -ml-2 text-ink/70',
}

const shape = 'inline-block px-1.5 py-0.5 font-mono text-[0.8125rem] leading-snug'

export function StateTag({ state, children }) {
  return <span className={`${shape} ${STYLES[state] ?? STYLES.none}`}>{children}</span>
}

export function UncertainTag() {
  return <span className={`${shape} border-2 border-ink bg-ink text-paper`}>Identity uncertain</span>
}
