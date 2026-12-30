export function clock(seconds) {
  const tenths = Math.round((seconds ?? 0) * 10)
  const minutes = String(Math.floor(tenths / 600)).padStart(2, '0')
  return `${minutes}:${((tenths % 600) / 10).toFixed(1).padStart(4, '0')}`
}

export const percent = (value) => `${Math.round(value * 100)}%`
