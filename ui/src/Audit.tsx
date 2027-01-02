import { Fragment, useState } from 'react'
import { Copy, Icon, LoadState, date, text } from './ui'
import { actionTitle, providers, sourceName, useQuery, useWorkspace, type Action, type AuditEvent } from './workspace'

const eventLabels: Record<string, string> = {
  incident_created: 'Incident created', evidence_refreshed: 'Evidence refreshed',
  diagnosis_recorded: 'Diagnosed', action_proposed: 'Proposed', action_approved: 'Approved',
  action_outcome: 'Outcome', action_verified: 'Verified', verification_checked: 'Verification checked',
  verification_failed: 'Verification failed', proposal_cancelled: 'Proposal cancelled',
}

export function eventName(value: string) { return eventLabels[value] || text(value) }

export function eventSummary(entry: AuditEvent): string {
  const { detail, event } = entry
  if (detail.provider) return providers[String(detail.provider)] || String(detail.provider)
  if (detail.action) return actionTitle(detail.action as Action)
  if (detail.source) return sourceName(String(detail.source))
  if (detail.status) return text(detail.status)
  if (detail.prediction_id) return 'Prediction ' + detail.prediction_id
  if (event === 'evidence_refreshed') return 'Collected infrastructure observations'
  return Object.entries(detail).map(([key, value]) => text(key) + ' · ' + String(value)).join(', ') || '—'
}

function EventBadge({ event }: { event: string }) {
  const icon = event.includes('key') ? 'key' : event.includes('failed') ? 'error' : event === 'incident_created'
    ? 'incidents' : event === 'action_approved' ? 'shield' : event === 'evidence_refreshed' ? 'refresh'
      : event.includes('diagnosis') ? 'activity' : event === 'proposal_cancelled' ? 'close' : 'check'
  return <span className={'chip ' + (icon === 'error' ? 'bad' : icon === 'incidents' ? 'warn' : '')}>
    <Icon name={icon} size={14}/>{eventName(event)}
  </span>
}

export default function Audit({ incidentId }: { incidentId: string | null }) {
  const { api, revision, navigate, user, subject } = useWorkspace()
  const url = '/audit' + (incidentId ? '?incident_id=' + encodeURIComponent(incidentId) : '')
  const { data, error } = useQuery<AuditEvent[]>(api, url, revision)
  const [open, expand] = useState('')
  const [query, search] = useState('')
  const [event, filter] = useState('')
  const [hours, setHours] = useState('')
  if (!data) return <LoadState label="audit trail" error={error}/>
  const types = [...new Set(data.map(item => item.event))].sort()
  const actor = (item: AuditEvent) => item.actor === subject ? user : item.actor
  const since = Date.now() - Number(hours) * 3600000
  const filtered = data.filter(item => (!event || item.event === event) && (!hours || Date.parse(item.at) >= since)
    && [actor(item), item.actor, item.event, text(item.event), eventName(item.event), item.incident_id || '']
      .some(value => value.toLowerCase().includes(query.toLowerCase().trim())))
  return <>
    <div className="page-heading"><h1>Audit</h1><p>Who did what, and when</p></div>
    {incidentId && <div className="notice row wrap">Incident <code>{incidentId}</code>
      <button className="end" onClick={() => navigate('/audit')}>View all events</button></div>}
    <div className="panel row wrap audit-filters">
      <label className="search"><Icon name="search"/><input type="search" placeholder="Search actor, event or incident"
        aria-label="Search audit history" value={query} onChange={e => search(e.target.value)}/></label>
      <select aria-label="Event type" value={event} onChange={e => filter(e.target.value)}>
        <option value="">All events</option>
        {types.map(type => <option key={type} value={type}>{eventName(type)}</option>)}
      </select>
      <select aria-label="Time range" value={hours} onChange={e => setHours(e.target.value)}>
        <option value="">All time</option><option value="1">Last hour</option>
        <option value="24">Last 24 hours</option><option value="168">Last 7 days</option>
      </select>
    </div>
    {!filtered.length ? <section className="panel empty"><Icon name="audit" size={24}/>
      <h3>{data.length ? 'No audit events match.' : 'No audit events yet.'}</h3>
      {data.length > 0 && <button onClick={() => { search(''); filter(''); setHours('') }}>Clear filters</button>}
    </section> : <div className="table-wrap"><table className="data-table audit-table">
      <thead><tr><th>Time</th><th>Actor</th><th>Event</th><th>Incident</th><th>Details</th><th aria-label="Expand"/></tr></thead>
      <tbody>{filtered.map(item => <Fragment key={item.id}>
        <tr aria-expanded={open === item.id} onClick={() => expand(open === item.id ? '' : item.id)}>
          <td><time dateTime={item.at} title={item.at}>{date(item.at)}</time></td>
          <td><code className="truncate" title={item.actor}>{actor(item)}</code></td>
          <td><EventBadge event={item.event}/></td>
          <td>{item.incident_id ? <button className="plain id-link" title={item.incident_id}
            onClick={e => { e.stopPropagation(); navigate('/incidents/' + item.incident_id) }}>{item.incident_id.slice(0, 8)}</button> : '—'}</td>
          <td className="muted">{eventSummary(item)}</td>
          <td><button aria-label={(open === item.id ? 'Hide' : 'Show') + ' event details'} aria-expanded={open === item.id} className="plain icon-button"><Icon name="chevron"/></button></td>
        </tr>
        {open === item.id && <tr><td colSpan={6} className="expanded"><div className="raw">
          <Copy value={JSON.stringify(item, null, 2)}/><pre>{JSON.stringify(item, null, 2)}</pre>
        </div></td></tr>}
      </Fragment>)}</tbody>
    </table><div className="table-foot">{filtered.length} of {data.length} events shown. Filters apply to the loaded rows.</div></div>}
  </>
}
