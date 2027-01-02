import { useEffect, useState } from 'react'
import { eventName, eventSummary } from './Audit'
import Evidence from './Evidence'
import { ProposedAction } from './Actions'
import Progress from './Progress'
import { DataFields, Icon, InlineError, LoadState, Restricted, SourceLinks, Status, date } from './ui'
import { providers, sourceName, useOperation, useQuery, useWorkspace, type Incident, type Keys } from './workspace'

export default function IncidentPage({ id, setCrumb }: { id: string; setCrumb: (title: string) => void }) {
  const { api, navigate, refresh, revision, user, subject, overview } = useWorkspace()
  const [provider, choose] = useState('')
  const [review, open] = useState<'approve' | 'cancel' | null>(null)
  const { busy, run, error } = useOperation()
  const path = '/incidents/' + encodeURIComponent(id)
  const [poll, tick] = useState(0)
  const record = useQuery<Incident>(api, path, revision + poll)
  const keys = useQuery<Keys>(api, '/provider-keys', revision)
  const incident = record.data
  const watching = incident?.status === 'executing' || busy === 'approve'
    || (overview?.pipeline_kind === 'connected' && incident?.status === 'verifying')
  useEffect(() => {
    if (!watching) return
    const timer = setInterval(() => tick(n => n + 1), 3000)
    return () => clearInterval(timer)
  }, [watching])
  useEffect(() => {
    if (incident) setCrumb(incident.title)
  }, [incident, setCrumb])
  if (!incident) return <LoadState label="incident" error={record.error}/>
  const submit = (operation: string, body?: object) => run(operation, async () => {
    try { await api(path + '/' + operation, 'POST', body) }
    finally { refresh() }
  })
  const { status, events, diagnosis } = incident
  const available = keys.data?.saved_providers ?? []
  const selected = available.includes(provider) ? provider : available[0]
  const opened = events.find(item => item.event === 'incident_created')
  const disabled = !!busy || record.loading
  const diagnose = () => submit('diagnose', { provider: selected, evidence_digest: incident.evidence_digest })
  const canDiagnose = !!selected && Object.keys(incident.evidence).length > 0
  const auditPath = '/audit?incident=' + encodeURIComponent(incident.id)
  return <>
    <div className="page-heading row wrap incident-heading">
      <h1>{incident.title}</h1>
      <Status value={status === 'open' && diagnosis ? 'diagnosed' : status}/>
      <span className="chip" title={incident.source}>{sourceName(incident.source)}</span>
      <code className="muted" title={incident.id}>{incident.id.slice(0, 8)}</code>
      <div className="row wrap end">
        <button className="plain" onClick={() => navigate(auditPath)}><Icon name="audit"/>View audit trail</button>
        {status === 'pending' && <Restricted className="primary" disabled={disabled || !incident.proposal_digest}
          onClick={() => open('approve')}>{busy === 'approve' ? 'Submitting approval…' : 'Approve action'}</Restricted>}
        {status === 'open' && !diagnosis &&
          <button className="primary" disabled={disabled || !canDiagnose} onClick={diagnose}
            title={!selected ? 'Save a provider key in Settings' : !canDiagnose ? 'Collect evidence before diagnosis' : undefined}>
            {busy === 'diagnose' ? 'Diagnosing…' : 'Diagnose'}</button>}
      </div>
    </div>
    <Progress incident={incident} verify={() => submit('verify')} busy={disabled}/>
    {error && <div className="notice"><InlineError message={error}/></div>}
    <div className="detail-layout">
      <div className="stack">
        <Evidence incident={incident} collect={() => submit('evidence')} busy={busy === 'evidence'} disabled={disabled}/>
        <section className="panel stack">
          <div className="row wrap"><h2>AI diagnosis</h2>
            {diagnosis && <span className="chip"><Icon name="activity" size={14}/>AI-generated from recorded evidence</span>}
            {status === 'open' && selected && <select className="end" aria-label="Diagnosis provider" value={selected}
              onChange={e => choose(e.target.value)} disabled={disabled}>
              {available.map(name => <option key={name} value={name}>{providers[name] || name}</option>)}
            </select>}
            <button title={status !== 'open' ? 'The proposal has fixed this diagnosis'
              : !selected ? 'Save a provider key in Settings' : !canDiagnose ? 'Collect evidence first' : undefined}
              disabled={!canDiagnose || disabled || status !== 'open'} className={!selected || status !== 'open' ? 'end' : ''}
              onClick={diagnose}>{!selected && <Icon name="key"/>}
              {busy === 'diagnose' ? 'Diagnosing…' : diagnosis ? 'Diagnose again' : 'Run diagnosis'}</button>
          </div>
          {diagnosis ? <div className="diagnosis">{diagnosis}</div> : <p className="muted">No diagnosis yet.</p>}
          {status === 'open' && <>
            <p>This evidence is sent to the selected provider when you request a diagnosis.</p>
            {!Object.keys(incident.evidence).length && <p className="muted">Collect evidence first.</p>}
            {keys.error ? <LoadState label="providers" error={keys.error}/> : keys.data && !selected &&
              <div className="row wrap alert"><Icon name="key"/>Save a provider key to run a diagnosis.
                <button className="end" onClick={() => navigate('/settings')}>Open Settings</button></div>}
          </>}
          <small>A diagnosis cannot change the system on its own.</small>
        </section>
        <ProposedAction incident={incident} submit={submit} disabled={disabled} review={review} open={open}/>
      </div>
      <aside className="stack">
        <section className="panel stack">
          <h3>Incident summary</h3>
          <DataFields values={{ source: sourceName(incident.source), opened: date(incident.created_at),
            last_update: date(events[0]?.at), opened_by: opened?.actor === subject ? user : opened?.actor,
            ...(incident.approved_by ? { approved_by: incident.approved_by === subject ? user : incident.approved_by } : {}),
            id: incident.id }}/>
        </section>
        {!!Object.keys(overview?.links ?? {}).length && <section className="panel stack"><h3>Links</h3><SourceLinks/></section>}
        <section className="panel stack"><h3>Recent audit events</h3>
          <div className="events">
            {events.slice(0, 4).map(item => <div key={item.id}>
              <div className="spread"><strong>{eventName(item.event)}</strong>
                <time title={date(item.at)}>{new Date(item.at).toLocaleTimeString([], { timeZone: 'UTC', hour12: false })}</time></div>
              <small>{eventSummary(item)}</small>
            </div>)}
            {!events.length && <p className="muted">No recorded events.</p>}
          </div>
        </section>
      </aside>
    </div>
  </>
}
