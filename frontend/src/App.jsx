import { useState } from 'react'
import ErrorBar from './components/ErrorBar'
import EventLog from './components/EventLog'
import Feed from './components/Feed'
import Header from './components/Header'
import Hint from './components/Hint'
import InputPicker from './components/InputPicker'
import Notice from './components/Notice'
import ObjectList from './components/ObjectList'
import Transport from './components/Transport'
import { useTracker } from './useTracker'

export default function App() {
  const { state, reachable, error, dismiss, run, send } = useTracker()
  const [selected, setSelected] = useState(null)

  const markSource = (object) => {
    setSelected(object.id)
    if (object.state !== 'source') send('source', { id: object.id })
  }

  return (
    <div className="flex min-h-screen flex-col">
      <Header state={state} reachable={reachable} />
      <main className="mx-auto grid w-full max-w-[1600px] grow grid-cols-1 gap-x-10 gap-y-10 px-4 py-5 sm:px-8 lg:grid-cols-[minmax(0,1fr)_23rem] lg:grid-rows-[auto_1fr] xl:grid-cols-[minmax(0,1fr)_26rem]">
        <section aria-label="Live feed" className="min-w-0">
          <InputPicker state={state} reachable={reachable} run={run} send={send} />
          <Feed state={state} reachable={reachable} selected={selected} onMark={markSource} send={send} />
          <Transport state={state} reachable={reachable} send={send} />
          <Hint state={state} reachable={reachable} />
        </section>
        <ObjectList
          state={state}
          reachable={reachable}
          selected={selected}
          onSelect={setSelected}
          onMark={markSource}
        />
        <EventLog events={state?.events ?? []} />
      </main>
      <footer className="sticky bottom-0">
        {error && <ErrorBar message={error} onDismiss={dismiss} />}
        <Notice />
      </footer>
    </div>
  )
}
