export const buttonShape =
  'inline-flex min-h-10 shrink-0 cursor-pointer items-center justify-center border px-4 text-[0.9375rem] whitespace-nowrap outline-offset-2 outline-ink focus-visible:outline-2 disabled:cursor-default disabled:opacity-45'

export default function Button({ primary = false, ...props }) {
  const colour = primary ? 'border-accent bg-accent font-medium text-white' : 'border-ink'
  return <button type="button" className={`${buttonShape} ${colour}`} {...props} />
}
