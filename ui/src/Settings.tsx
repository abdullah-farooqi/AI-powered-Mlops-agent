import { useState } from 'react'
import { ApiError, providers, useOperation, useQuery, useWorkspace, type Keys } from './workspace'
import { Copy, Icon, InlineError, LoadState, Modal, RoleBadge, Status } from './ui'

function ConnectionSetup() {
  const { api, refresh, notify, pipelines, pipelineId } = useWorkspace()
  const { busy, run, error, setError } = useOperation()
  const [id, setId] = useState('')
  const [name, setName] = useState('')
  const [task, setTask] = useState<'custom' | 'classification' | 'regression'>('custom')
  const [features, setFeatures] = useState('[]')
  const [classes, setClasses] = useState('')
  const [metric, setMetric] = useState('')
  const [operator, setOperator] = useState<'lt' | 'gt'>('gt')
  const [threshold, setThreshold] = useState('')
  const [rerun, setRerun] = useState(false)
  const [token, setToken] = useState('')
  const selected = pipelines.find(item => item.id === pipelineId)
  return <section className="panel stack">
    <h2>Connected pipelines</h2>
    <p className="muted">Register an existing pipeline, then give its one-time connector token to that pipeline’s worker.</p>
    <form className="stack" onSubmit={event => {
      event.preventDefault()
      let inputs: unknown
      try {
        inputs = JSON.parse(features)
        if (!Array.isArray(inputs)) throw new Error('Features must be a JSON array')
      } catch {
        setError('Features must be a JSON array of feature definitions')
        return
      }
      void run('register', async () => {
        const profile = { id: id.trim(), name: name.trim(), task, features: inputs,
          classes: task === 'classification' ? classes.split(',').map(value => value.trim()).filter(Boolean) : [],
          allow_rerun: rerun,
          ...(metric.trim() ? { rule: { metric: metric.trim(), operator, threshold: Number(threshold) } } : {}) }
        const result = await api<{ connector_token: string }>('/pipelines/connected', 'POST', profile)
        setToken(result.connector_token)
        setId(''); setName(''); setFeatures('[]'); setClasses(''); setMetric(''); setThreshold(''); setRerun(false)
        refresh()
        notify('Pipeline registered. Save its connector token now.')
      })
    }}>
      <div className="row wrap">
        <label>Pipeline ID<input required pattern="[a-z0-9]([a-z0-9-]*[a-z0-9])?" maxLength={61} value={id}
          onChange={event => setId(event.target.value)}/></label>
        <label>Display name<input required maxLength={128} value={name} onChange={event => setName(event.target.value)}/></label>
        <label>Task<select value={task} onChange={event => setTask(event.target.value as typeof task)}>
          <option value="custom">Custom</option><option value="classification">Classification</option>
          <option value="regression">Regression</option></select></label>
      </div>
      {task !== 'custom' && <label>Features (JSON array)<textarea rows={3} value={features}
        onChange={event => setFeatures(event.target.value)}/></label>}
      {task === 'classification' && <label>Class names (comma separated)<input required value={classes}
        onChange={event => setClasses(event.target.value)}/></label>}
      <div className="row wrap">
        <label>Metric for incident rule<input value={metric} onChange={event => setMetric(event.target.value)}/></label>
        {metric && <><label>Alert when<select value={operator} onChange={event => setOperator(event.target.value as typeof operator)}>
          <option value="gt">Greater than</option><option value="lt">Less than</option></select></label>
          <label>Threshold<input required type="number" step="any" value={threshold}
            onChange={event => setThreshold(event.target.value)}/></label></>}
      </div>
      <label className="row"><input type="checkbox" checked={rerun} onChange={event => setRerun(event.target.checked)}/>
        Allow approved reruns</label>
      <InlineError message={error}/>
      <div><button className="primary" disabled={!!busy}>{busy === 'register' ? 'Registering…' : 'Register pipeline'}</button></div>
    </form>
    {selected?.kind === 'connected' && <div className="row wrap">
      <span>Selected connection: <strong>{selected.name}</strong></span>
      <button disabled={!!busy} onClick={() => void run('rotate', async () => {
        const result = await api<{ connector_token: string }>('/pipelines/' + encodeURIComponent(selected.id) + '/rotate-token', 'POST')
        setToken(result.connector_token)
        notify('Connector token rotated. Update the worker before its next request.')
      })}>Rotate connector token</button>
    </div>}
    {token && <div className="inset stack"><strong>One-time connector token</strong>
      <div className="row wrap"><code>{token}</code><Copy value={token}/></div>
      <small>Store this token in the worker’s secret manager. It will not be shown again.</small></div>}
  </section>
}

function KeyRow({ provider, saved }: { provider: string; saved: boolean }) {
  const { api, refresh, notify } = useWorkspace()
  const { busy, run, error, setError } = useOperation()
  const [edit, setEdit] = useState(false)
  const [confirm, setConfirm] = useState(false)
  const [visible, show] = useState(false)
  const [key, change] = useState('')
  const [tested, setTested] = useState(false)
  const name = providers[provider] || provider
  const path = '/provider-keys/' + encodeURIComponent(provider)
  const reset = () => { change(''); setError(''); setTested(false); show(false) }
  const test = () => run('test', async () => {
    setTested(false)
    try {
      await api(path + '/test', 'POST', { key: edit ? key.trim() : null })
      setTested(true)
    } catch (reason) {
      if (reason instanceof ApiError && reason.status === 502) {
        setError('Provider test failed. Check the key and try again.')
      } else throw reason
    }
  })
  return <div className="key-row">
    <div className="spread wrap">
      <div className="row"><h3>{name}</h3><Status value={saved ? 'saved' : 'not_saved'}/></div>
      <div className="row wrap">
        {saved && !edit && <button disabled={!!busy} onClick={test}>{busy === 'test' ? 'Testing…' : 'Test'}</button>}
        <button disabled={!!busy} onClick={() => { reset(); setEdit(!edit) }} aria-expanded={edit}>
          {edit ? 'Cancel' : saved ? 'Replace' : 'Add key'}
        </button>
        {saved && !edit && <button className="danger" disabled={!!busy} onClick={() => { reset(); setConfirm(true) }}>Delete</button>}
      </div>
    </div>
    {edit && <form className="key-editor" onSubmit={event => {
      event.preventDefault()
      void run('save', async () => {
        await api(path, 'PUT', { key: key.trim() })
        reset()
        setEdit(false)
        notify(name + ' key saved')
        refresh()
      })
    }}>
      <div className="row wrap">
        <div className="secret">
          <input aria-label={name + ' API key'} type={visible ? 'text' : 'password'} placeholder="Enter API key"
            autoComplete="off" required minLength={8} maxLength={2000} spellCheck={false} disabled={!!busy}
            value={key} onChange={event => { change(event.target.value); setTested(false); setError('') }}/>
          <button type="button" className="plain icon-button" onClick={() => show(!visible)}
            aria-label={visible ? 'Hide key' : 'Show key'}><Icon name={visible ? 'eyeOff' : 'eye'}/></button>
        </div>
        <button type="button" onClick={test} disabled={!!busy || !key.trim()}>{busy === 'test' ? 'Testing…' : 'Test key'}</button>
        <button className="primary" disabled={!!busy || key.trim().length < 8}>{busy === 'save' ? 'Saving…' : 'Save key'}</button>
      </div>
      {key.trim().length > 0 && key.trim().length < 8 && <small>Enter at least eight characters to save a key.</small>}
    </form>}
    {tested && <span className="row small" role="status"><Icon name="check" size={15}/>Key works</span>}
    {!confirm && <InlineError message={error}/>}
    {confirm && <Modal title={'Delete your ' + name + ' key?'} onClose={() => setConfirm(false)} busy={!!busy}>
      <div className="stack">
        <p>You’ll need to add a key again before using {name} for diagnosis.</p>
        <InlineError message={error}/>
        <footer className="actions">
          <button data-initial disabled={!!busy} onClick={() => setConfirm(false)}>Cancel</button>
          <button className="danger solid" disabled={!!busy} onClick={() => run('delete', async () => {
            await api(path, 'DELETE')
            setConfirm(false)
            notify(name + ' key deleted')
            refresh()
          })}>{busy ? 'Deleting…' : 'Delete key'}</button>
        </footer>
      </div>
    </Modal>}
  </div>
}

export default function Settings() {
  const { api, revision, role, user } = useWorkspace()
  const { data, error } = useQuery<Keys>(api, '/provider-keys', revision)
  return <div className="settings-page">
    <div className="page-heading"><h1>Settings</h1></div>
    <section className="panel">
      <h2>AI provider keys</h2>
      <p className="muted">Your keys are encrypted on the server and used for your diagnoses and connection tests. Saved keys are never shown again.</p>
      {!data ? <LoadState label="keys" error={error}/> : <div className="providers">
        {data.available_providers.map(name => <KeyRow key={name} provider={name} saved={data.saved_providers.includes(name)}/>)}
      </div>}
    </section>
    <section className="panel">
      <div className="spread"><h3>Your access</h3><RoleBadge role={role}/></div>
      <p>Signed in as <strong>{user}</strong></p>
      <p className="muted">You can view system health, collect evidence, and request AI diagnoses.
        {role !== 'viewer' && ' You can also submit labels, propose actions, approve or cancel proposals, and check outcomes.'}
        {role === 'admin' && ' Admins can create incidents manually.'}</p>
    </section>
    {role === 'admin' && <ConnectionSetup/>}
  </div>
}
