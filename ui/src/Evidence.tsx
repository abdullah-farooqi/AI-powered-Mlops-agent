import { driftCount } from './Drift'
import { Icon, Status, date, relative, text } from './ui'
import { useWorkspace, type Drift, type Incident } from './workspace'

const checks = { serving: 'Kubernetes', pipeline: 'Airflow', tracked_dataset: 'DVC', training: 'MLflow' }
type Source = keyof typeof checks

function object(value: unknown): Record<string, unknown> {
  return value && typeof value === 'object' && !Array.isArray(value) ? value as Record<string, unknown> : {}
}

function observation(key: Source, item: Record<string, unknown>) {
  if (!item.status) return { status: 'not_collected', detail: 'Refresh evidence to collect this observation.' }
  if (item.status !== 'ok') return {
    status: item.status === 'error' ? 'error' : 'unknown',
    detail: typeof item.reason === 'string' ? item.reason : checks[key] + ' observations unavailable.',
  }
  switch (key) {
    case 'serving': {
      const pods = Array.isArray(item.pods) ? item.pods : []
      const deployments = Array.isArray(item.deployments) ? item.deployments.map(d => object(d).name).join(', ') : ''
      const ready = pods.filter(p => object(p).ready === true).length
      if (!pods.length) return { status: 'unknown', detail: 'No serving pods were reported.' }
      return { status: ready === pods.length ? 'ready' : 'failed', label: ready === pods.length ? 'Pods ready' : 'Pods not ready',
        detail: 'Pods ready ' + ready + '/' + pods.length + (deployments ? ' · ' + deployments : '') }
    }
    case 'pipeline':
      return { status: String(item.state || 'unknown'), detail: String(item.run_id || item.dag_id || 'Run unavailable') }
    case 'tracked_dataset':
      return typeof item.data_has_changed !== 'boolean' ? { status: 'unknown', detail: 'Tracked changes unavailable.' }
        : { status: item.data_has_changed ? 'drifted' : 'ok', label: item.data_has_changed ? 'Differs' : 'Unchanged',
          detail: item.data_has_changed ? 'Tracked dataset has changes.' : 'No tracked dataset changes detected.' }
    case 'training':
      return { status: 'ok', label: 'Run retrieved',
        detail: 'Best ' + String(item.target_metric || 'score') + ' ' + (typeof item.best_metric_value === 'number' ? item.best_metric_value.toFixed(3) : 'unavailable')
          + ' · ' + String(item.best_run_id || 'Run unavailable') }
  }
}

export default function Evidence({ incident, collect, busy, disabled }: {
  incident: Incident; collect: () => void; busy: boolean; disabled: boolean
}) {
  const { navigate, overview } = useWorkspace()
  const { evidence, events, status } = incident
  const collected = events.find(e => e.event === 'evidence_refreshed')?.at
  const drift = object(evidence.drift)
  const report = typeof drift.report_link === 'string' && /^\/reports\/[a-f0-9-]+$/i.test(drift.report_link)
    ? drift.report_link : null
  const canCollect = status === 'open'
  const extra = Object.entries(evidence).filter(([key]) => !Object.hasOwn(checks, key) && key !== 'drift')
  return <section className="panel stack">
    <div className="row wrap">
      <h2>Evidence</h2>
      {collected && <time title={date(collected)}>Collected {relative(collected)}</time>}
      <button className="end" disabled={!canCollect || disabled} onClick={collect}
        title={!canCollect ? 'Evidence is fixed after a proposal' : incident.diagnosis ? 'Refreshing clears the current diagnosis' : undefined}>
        <Icon name="refresh" size={14}/>{busy ? 'Collecting…' : collected ? 'Refresh evidence' : 'Collect evidence'}
      </button>
    </div>
    {!!extra.length && <div className="stack tight">
      {extra.map(([name, value]) => <div key={name} className="observation">
        <strong>{text(name)}</strong>
        {typeof value === 'string' ? <p>{value}</p> : <pre>{JSON.stringify(value, null, 2)}</pre>}
      </div>)}
    </div>}
    {overview?.pipeline_kind !== 'connected' && <div className="evidence-grid" aria-busy={busy}>
      {(Object.keys(checks) as Source[]).map(key => {
        const result = observation(key, object(evidence[key]))
        const retry = canCollect && ['error', 'unknown'].includes(result.status)
        return <div className="inset observation" key={key}>
          <div className="spread wrap"><strong>{checks[key]}</strong>
            {!busy && <Status value={result.status}>{result.label}</Status>}</div>
          {busy ? <div className="skeleton" aria-label="Collecting evidence"/> : <div className="spread">
            <code className="muted">{result.detail}</code>
            {retry && <button className="plain" onClick={collect} disabled={disabled} title="Refresh all evidence">Retry</button>}
          </div>}
        </div>
      })}
    </div>}
    {Object.keys(drift).length > 0 && <div className="spread wrap line">
      <strong>Drifted columns · {driftCount(drift as Drift['summary'])}</strong>
      {report && <button className="plain" onClick={() => navigate(report)}>View drift report <Icon name="arrow"/></button>}
    </div>}
    <details><summary>Review exact evidence sent for diagnosis</summary>
      <pre className="raw">{JSON.stringify(evidence, null, 2)}</pre>
    </details>
    {canCollect && incident.diagnosis && <small>Refreshing evidence clears this diagnosis so you can request a new one.</small>}
  </section>
}
