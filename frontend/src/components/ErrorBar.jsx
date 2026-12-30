import Button from './Button'

export default function ErrorBar({ message, onDismiss }) {
  return (
    <div className="border-t-4 border-accent bg-paper">
      <div className="mx-auto flex max-w-[1600px] items-center justify-between gap-4 px-4 py-2.5 sm:px-8">
        <p role="alert" className="min-w-0 wrap-anywhere">{message}</p>
        <Button onClick={onDismiss}>Dismiss</Button>
      </div>
    </div>
  )
}
