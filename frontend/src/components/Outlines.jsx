// Dishes first, so a fork lying on a plate stays on top and can be clicked.
// The wide clear stroke makes thin cutlery easier to hit.
const LAYERS = ['plate', 'bowl', 'cup']
const layer = ({ cls }) => (LAYERS.indexOf(cls) + LAYERS.length + 1) % (LAYERS.length + 1)

export default function Outlines({ objects, selected, onMark }) {
  const visible = objects.filter((o) => o.visible && o.polygon.length > 2).sort((a, b) => layer(a) - layer(b))
  return (
    <svg viewBox="0 0 1 1" preserveAspectRatio="none" className="absolute inset-0 size-full">
      {visible.map((o) => (
        <polygon
          key={o.id}
          points={o.polygon.join(' ')}
          vectorEffect="non-scaling-stroke"
          strokeLinejoin="bevel"
          role="button"
          tabIndex={0}
          aria-label={
            o.state === 'source' ? `${o.label}. Allergen source` : `Mark ${o.label} as the allergen source. ${o.state_label}`
          }
          onClick={() => onMark(o)}
          onKeyDown={(e) => {
            if (e.key !== 'Enter' && e.key !== ' ') return
            e.preventDefault()
            onMark(o)
          }}
          className={`cursor-pointer stroke-transparent stroke-[14px] outline-none focus-visible:fill-paper/50 focus-visible:stroke-ink focus-visible:stroke-[6px] ${o.id === selected ? 'fill-ink/25' : 'fill-transparent'}`}
        />
      ))}
    </svg>
  )
}
