import { useEffect, useState } from 'react'
import { get, post, upload } from '../api'
import Button, { buttonShape } from './Button'

const keyOf = ({ type, id }) => `${type}:${id}`

export default function InputPicker({ state, reachable, run, send }) {
  const [inputs, setInputs] = useState(null)
  const [choice, setChoice] = useState(null)
  const [busy, setBusy] = useState(null)

  useEffect(() => {
    if (reachable) get('inputs').then(setInputs, () => {})
  }, [reachable])

  const { cameras, files } = inputs ?? { cameras: [], files: [] }
  const options = [
    ...cameras.map((c) => ({ ...c, type: 'camera' })),
    ...files.map((f) => ({ ...f, type: 'file' })),
  ]
  const current = state?.source && keyOf(state.source)
  const value = choice ?? current ?? (options[0] ? keyOf(options[0]) : '')
  const chosen = options.find((o) => keyOf(o) === value) ?? state?.source

  const open = async ({ type, id }) => {
    await send('input', { type, id })
    setChoice(null)
  }

  const during = async (label, task) => {
    setBusy(label)
    await run(task)
    setBusy(null)
  }

  const rescan = () => during('Looking for cameras', async () => setInputs(await post('inputs/refresh')))

  const uploadFile = (event) => {
    const file = event.target.files[0]
    event.target.value = ''
    if (!file) return
    during(`Uploading ${file.name}`, async () => {
      const { id } = await upload(file)
      setInputs(await get('inputs'))
      await post('input', { type: 'file', id })
      setChoice(null)
    })
  }

  return (
    <fieldset disabled={!reachable || !!busy} className="mb-4 flex min-w-0 flex-wrap items-end gap-3">
      <div className="min-w-0 grow basis-60 sm:flex sm:items-center sm:gap-3">
        <label htmlFor="input" className="mb-1 block shrink-0 font-mono text-[0.8125rem] text-ink/70 sm:mb-0">
          Input
        </label>
        <select
          id="input"
          value={value}
          onChange={(e) => setChoice(e.target.value)}
          className="h-10 w-full min-w-0 rounded-none border border-ink bg-paper px-2 outline-offset-2 outline-ink focus-visible:outline-2 disabled:opacity-45"
        >
          {!options.length && <option value="">{inputs ? 'Nothing found' : 'Looking for inputs'}</option>}
          {current && !options.some((o) => keyOf(o) === current) && <option value={current}>{state.source.name}</option>}
          <optgroup label="Cameras">
            {cameras.map((c) => (
              <option key={c.id} value={`camera:${c.id}`}>{c.name}</option>
            ))}
            {inputs && !cameras.length && <option disabled>No camera found</option>}
          </optgroup>
          <optgroup label="Video files">
            {files.map((f) => (
              <option key={f.id} value={`file:${f.id}`}>{f.name}</option>
            ))}
            {inputs && !files.length && <option disabled>No video files</option>}
          </optgroup>
        </select>
      </div>
      <Button primary={!state?.source} disabled={!chosen} onClick={() => open(chosen)}>
        Open
      </Button>
      <div className="flex">
        <input
          id="upload"
          type="file"
          accept="video/*"
          onChange={uploadFile}
          className="peer sr-only"
        />
        <label
          htmlFor="upload"
          className={`${buttonShape} border-ink peer-focus-visible:outline-2 peer-disabled:cursor-default peer-disabled:opacity-45`}
        >
          Upload video
        </label>
      </div>
      <Button onClick={rescan}>Rescan cameras</Button>
      {busy && <p role="status" className="basis-full font-mono text-[0.8125rem] wrap-anywhere">{busy}</p>}
    </fieldset>
  )
}
