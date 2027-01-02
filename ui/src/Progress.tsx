import { useEffect, useState } from 'react'
import { DataFields, Icon, Restricted, Status, date, relative } from './ui'
import { actionTitle, useWorkspace, type Incident } from './workspace'

const stages = ['Collect evidence', 'Diagnose', 'Propose action', 'Approval', 'Execute', 'Verify']

function clock(value?: string) {
  return value ? new Date(value).toLocaleTimeString([], { timeZone: 'UTC', hour: '2-digit', minute: '2-digit', hour12: false }) : '—'
}

function Elapsed({ start }: { start: string }) {
  const [now, update] = useState(Date.now)
  useEffect(() => {
    const timer = setInterval(() => update(Date.now()), 1000)
    return () => clearInterval(timer)
  }, [])
  const seconds = Math.max(0, Math.floor((now - Date.parse(start)) / 1000))
  return <time title={date(start)}>Elapsed {Math.floor(seconds / 60)}m {seconds % 60}s</time>
}

export default function Progress({ incident, verify, busy }: { incident: Incident; verify: () => void; busy: boolean }) {
  const { subject, user, overview } = useWorkspace()
  const { events, status, diagnosis, proposal, outcome } = incident
  const when = (event: string) => events.find(entry => entry.event === event)?.at
  const approved = when('action_approved')
  const verified = when('action_verified') || when('verification_failed')
  const executed = when('action_outcome')
  const collected = when('evidence_refreshed') || (Object.keys(incident.evidence).length ? incident.created_at : undefined)
  const times = [collected, diagnosis ? when('diagnosis_recorded') : undefined, when('action_proposed'), approved, executed,
    verified || (status === 'succeeded' ? executed : undefined)]
  const current = status === 'open' ? diagnosis ? 2 : collected ? 1 : 0
    : status === 'pending' || status === 'cancelled' ? 3
      : status === 'succeeded' ? 6 : status === 'verifying' || verified ? 5 : 4
  const stopped = ['failed', 'unknown', 'cancelled'].includes(status)
  const label = current === 6 ? 'Verified' : status === 'unknown' ? 'Outcome unknown'
    : status === 'failed' ? 'Action failed' : status === 'cancelled' ? 'Cancelled' : 'Current'
  return <>
    <ol className="progress panel" aria-label="Response progress">
      {stages.map((step, index) => {
        const active = index === current
        const complete = index < current
        const time = times[index]
        return <li key={step} aria-current={active ? 'step' : undefined}
          className={active ? stopped ? 'stop ' + status : 'current' : complete ? 'complete' : ''}>
          <span className="row"><Icon size={15} name={active ? stopped ? 'warning' : 'target' : complete ? 'check' : 'circle'}/>{step}</span>
          {active && !stopped ? <strong>{label}</strong> : <time title={date(time)}>{time ? clock(time) : complete ? 'Complete' : '—'}</time>}
        </li>
      })}
    </ol>
    {status === 'executing' && <section className="panel result stack tight" role="status">
      <div className="spread wrap"><h3>{proposal && actionTitle(proposal)}</h3><Status value="executing"/></div>
      <p>Running. Progress is saved on this incident.</p>
      <div className="row wrap muted">Approved by {incident.approved_by === subject ? user : incident.approved_by}
        {approved && <><time>{date(approved)}</time><Elapsed start={approved}/></>}</div>
    </section>}
    {outcome && <section className={'panel result stack ' + status} aria-label="Verification">
      <div className="spread wrap">
        <h3 className="row"><Icon name={status === 'succeeded' ? 'check' : status === 'verifying' ? 'refresh' : 'warning'}/>
          {status === 'verifying' ? 'Post-action verification' : label}
          {status === 'succeeded' && <time title={date(times[5])}>{relative(times[5])}</time>}
        </h3>
        {status === 'verifying' && overview?.pipeline_kind !== 'connected' &&
          <Restricted onClick={verify} disabled={busy}>{busy ? 'Checking…' : 'Check again'}</Restricted>}
      </div>
      {status === 'unknown' && <p>The action stopped after approval. It was not retried. Inspect the target before taking another action.</p>}
      {status === 'verifying' && <p>{overview?.pipeline_kind === 'connected'
        ? 'Waiting for the connected worker to publish a linked terminal run event.'
        : `Waiting for confirmation from ${proposal?.dag_id ? 'Airflow' : 'Kubernetes'}. Checking again only reads the current result.`}</p>}
      <DataFields values={outcome}/>
    </section>}
  </>
}
