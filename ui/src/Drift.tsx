import { useEffect, useState } from 'react'
import { useQuery, useWorkspace, type Drift } from './workspace'
import { Icon, LoadState, Status, date, percent, relative } from './ui'

export function driftCount({ drifted_column_share: share, column_count: count }: Drift['summary']) {
  if (share == null) return 'Unavailable'
  return count ? Math.round(count * share) + ' of ' + count + ' (' + percent(share) + ')' : percent(share)
}

function reason({ status, summary }: Drift) {
  if (status === 'insufficient_data') return summary.sample_count + ' samples, ' + summary.required + ' needed'
  if (status === 'stale_telemetry') return summary.last_sample_at
    ? 'Newest sample received ' + relative(summary.last_sample_at) : 'No recent monitoring report'
  if (status === 'unknown') return summary.reason || 'The drift measurement is unavailable'
  return undefined
}

export function DriftInfo({ drift }: { drift: Drift }) {
  const { summary } = drift
  const { overview } = useWorkspace()
  return <>
    <Status value={drift.status}/>
    {reason(drift) ? <p className="muted">{reason(drift)}</p> : <div>
      <strong>Drifted columns · {driftCount(summary)}</strong>
      {summary.incident_threshold != null && <small className="block">Incident at {percent(summary.incident_threshold)}</small>}
      {summary.sample_count != null && <p className="muted">{summary.sample_count} sampled inputs
        {overview && ' in the last ' + overview.prediction_window_days + ' days'}</p>}
    </div>}
  </>
}

function HtmlReport({ id }: { id: string }) {
  const { api, revision } = useWorkspace()
  const [link, setLink] = useState('')
  const [error, setError] = useState('')
  const [attempt, retry] = useState(0)
  useEffect(() => {
    let active = true
    let url = ''
    setLink('')
    setError('')
    api.file('/reports/' + encodeURIComponent(id)).then(file => {
      if (!active) return
      url = URL.createObjectURL(file)
      setLink(url)
    }).catch(reason => { if (active) setError(reason.message) })
    return () => { active = false; if (url) URL.revokeObjectURL(url) }
  }, [api, id, revision, attempt])
  const filename = id + '.html'
  return <section className="panel artifact">
    <div className="row wrap">
      <h3>Full HTML report</h3><code className="muted">{filename}</code>
      {link && <div className="row end">
        <a className="button" href={link} target="_blank" rel="noopener noreferrer"><Icon name="external"/> Open in new tab</a>
        <a className="button" href={link} download={filename}><Icon name="download"/> Download</a>
      </div>}
    </div>
    {error ? <div className="alert row" role="alert">{error}<button onClick={() => retry(n => n + 1)}>Retry</button></div>
      : link ? <iframe title="Evidently drift report" sandbox="allow-scripts" src={link}/>
      : <p role="status" className="empty">Loading HTML report…</p>}
  </section>
}

export function DriftPage({ id }: { id?: string }) {
  const { api, revision, overview, overviewFailed, refresh } = useWorkspace()
  const entry = useQuery<Drift>(api, id ? '/reports/' + encodeURIComponent(id) + '/summary' : '', revision)
  const drift = id ? entry.data : overview?.drift
  if (!id && overviewFailed) return null
  if (!drift) return <LoadState error={entry.error} label="drift report"/>
  const { summary, model_version: version } = drift
  const message = reason(drift)
  const measured = !message
  return <div className="stack">
    <div className="heading">
      <div className="row wrap"><h1>Drift report</h1><Status value={drift.status}/></div>
      <div className="row wrap muted">
        {version && <span>Served model <code className="chip">v{version}</code></span>}
        {summary.reference_run_id && <span>Reference run <code>{summary.reference_run_id}</code></span>}
        {drift.created_at && <span>Generated <time>{date(drift.created_at)}</time></span>}
      </div>
    </div>
    {message && <div className="row wrap alert"><Status value={drift.status}/>{message}
      <button className="end" onClick={refresh}><Icon name="refresh" size={14}/>Refresh</button></div>}
    {measured && <div className="report-stats">
      <section className="panel"><small>Drifted columns</small><h2 className="accent">{driftCount(summary)}</h2></section>
      <section className="panel"><small>Incident threshold</small><h2>{percent(summary.incident_threshold)}</h2></section>
      <section className="panel"><small>Sampled inputs</small><h2>{summary.sample_count ?? 'Unavailable'}</h2></section>
      <section className="panel"><small>Newest sample age</small><code title={date(summary.last_sample_at)}>{relative(summary.last_sample_at)}</code></section>
    </div>}
    {measured && (!!summary.features?.length ? <div className="table-wrap">
      <table className="data-table features">
        <thead><tr><th>Feature</th><th>Drifted</th><th>Statistical test</th><th>Score</th><th>Reference vs current mean</th></tr></thead>
        <tbody>{summary.features.map(row => <tr key={row.feature}>
          <td><code>{row.feature}</code></td>
          <td><Status value={row.drifted == null ? 'unknown' : row.drifted ? 'drifted' : 'not_drifted'}/></td>
          <td className="muted">{row.method || 'Unknown'}</td>
          <td><code title={row.score?.toString()}>{row.score?.toPrecision(4) ?? 'Unavailable'}</code></td>
          <td>{row.reference_mean == null || row.current_mean == null ? <span className="muted">Not applicable</span>
            : <code>{row.reference_mean.toFixed(2)} vs {row.current_mean.toFixed(2)}</code>}</td>
        </tr>)}</tbody>
      </table>
    </div> : <p className="muted">This report has no stored per-feature summary.</p>)}
    {drift.id && drift.report_link && <HtmlReport key={drift.id} id={drift.id}/>}
  </div>
}
