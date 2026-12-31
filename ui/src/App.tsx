import { useCallback, useEffect, useState } from 'react'
import type Keycloak from 'keycloak-js'

type Incident = {
  id: string; title: string; source: string; status: string; created_at: string;
  evidence: Record<string, unknown>; diagnosis: string | null;
  proposal: Record<string, unknown> | null; proposal_digest: string | null;
  outcome: Record<string, unknown> | null; approved_by: string | null;
}
type Overview = {
  model_version: string | null; health: string; predictions_30d: number;
  drift: { status: string; summary: Record<string, unknown>; report_link?: string };
  labeled_quality: { status: string; accuracy?: number; sample_count?: number };
  pipeline: { status: string; state?: string; run_id?: string };
  serving: { status: string; pods?: { ready: boolean }[] };
  deployment: { status: string; model_version?: string; image?: string };
  incidents: Incident[]; links: Record<string, string>;
}
type Audit = { id: string; event: string; actor: string; at: string; incident_id: string | null; detail: Record<string, unknown> }
type View = 'overview' | 'incidents' | 'detail' | 'settings' | 'audit'

const base = import.meta.env.VITE_CONTROL_URL || 'http://localhost:8002'

export default function App({ keycloak }: { keycloak: Keycloak }) {
  const [view, setView] = useState<View>('overview')
  const [overview, setOverview] = useState<Overview | null>(null)
  const [incidents, setIncidents] = useState<Incident[]>([])
  const [selected, setSelected] = useState<Incident | null>(null)
  const [audit, setAudit] = useState<Audit[]>([])
  const [providers, setProviders] = useState<string[]>([])
  const [provider, setProvider] = useState('openai')
  const [key, setKey] = useState('')
  const [actionTool, setActionTool] = useState('k8s_restart')
  const [targetVersion, setTargetVersion] = useState('')
  const [replicas, setReplicas] = useState(2)
  const [message, setMessage] = useState('')
  const [busy, setBusy] = useState(false)
  const roles = keycloak.realmAccess?.roles || []
  const canOperate = roles.includes('operator') || roles.includes('admin')

  const request = useCallback(async <T,>(path: string, method = 'GET', body?: unknown): Promise<T> => {
    await keycloak.updateToken(30)
    const response = await fetch(base + path, {
      method, headers: { Authorization: `Bearer ${keycloak.token}`, 'Content-Type': 'application/json' },
      body: body === undefined ? undefined : JSON.stringify(body),
    })
    if (!response.ok) {
      const data = await response.json().catch(() => ({})) as { detail?: string }
      throw new Error(data.detail || `Request failed (${response.status})`)
    }
    return response.json() as Promise<T>
  }, [keycloak])

  const load = useCallback(async () => {
    try {
      if (view === 'overview') setOverview(await request<Overview>('/overview'))
      if (view === 'incidents') setIncidents(await request<Incident[]>('/incidents'))
      if (view === 'detail' && selected) setSelected(await request<Incident>(`/incidents/${selected.id}`))
      if (view === 'settings') setProviders((await request<{ saved_providers: string[] }>('/provider-keys')).saved_providers)
      if (view === 'audit') setAudit(await request<Audit[]>('/audit'))
    } catch (error) { setMessage((error as Error).message) }
  }, [view, selected?.id, request])

  useEffect(() => { void load() }, [load])

  async function run<T>(action: () => Promise<T>, done = 'Done') {
    setBusy(true); setMessage('')
    try { await action(); setMessage(done); await load() }
    catch (error) { setMessage((error as Error).message) }
    finally { setBusy(false) }
  }

  function open(incident: Incident) { setSelected(incident); setView('detail'); setMessage('') }

  async function report(id: string) {
    await keycloak.updateToken(30)
    const response = await fetch(base + `/reports/${id}`, { headers: { Authorization: `Bearer ${keycloak.token}` } })
    if (!response.ok) throw new Error('Report unavailable')
    const url = URL.createObjectURL(await response.blob())
    window.open(url, '_blank', 'noopener,noreferrer')
    setTimeout(() => URL.revokeObjectURL(url), 60000)
  }

  return <div className="shell">
    <aside>
      <h1>MLOps <span>assistant</span></h1>
      <p className="subtle">Iris system</p>
      <nav aria-label="Main navigation">
        {(['overview', 'incidents', 'settings', 'audit'] as View[]).map(item =>
          <button key={item} className={view === item ? 'active' : ''} onClick={() => { setView(item); setMessage('') }}>
            {item[0].toUpperCase() + item.slice(1)}
          </button>)}
      </nav>
      <div className="account"><span>{keycloak.tokenParsed?.preferred_username || 'Team member'}</span>
        <button onClick={() => void keycloak.logout()}>Sign out</button></div>
    </aside>
    <main>
      <header><div><p className="eyebrow">Operations workspace</p><h2>{view === 'detail' ? 'Incident detail' : view[0].toUpperCase() + view.slice(1)}</h2></div>
        <button className="secondary" onClick={() => void load()}>Refresh</button></header>
      {message && <p className="message" role="status">{message}</p>}
      {view === 'overview' && overview && <>
        <section className="cards" aria-label="System status">
          <article><span>Serving health</span><strong>{overview.health}</strong><small>Model version {overview.model_version || 'unknown'} · Kubernetes {overview.serving.status === 'success' ? `${overview.serving.pods?.filter(p => p.ready).length || 0}/${overview.serving.pods?.length || 0} pods ready` : 'unknown'}</small></article>
          <article><span>Predictions · 30 days</span><strong>{overview.predictions_30d}</strong><small>Prediction IDs and outcomes stored</small></article>
          <article><span>Input drift</span><strong>{overview.drift.status.replaceAll('_', ' ')}</strong><small>{JSON.stringify(overview.drift.summary)}</small></article>
          <article><span>Labeled quality</span><strong>{overview.labeled_quality.status === 'measured' ? `${((overview.labeled_quality.accuracy || 0) * 100).toFixed(1)}%` : 'Insufficient data'}</strong><small>{overview.labeled_quality.sample_count || 0} labeled samples</small></article>
        </section>
        <section><h3>Training pipeline</h3><p>Latest run: {overview.pipeline.run_id || 'unknown'} · {overview.pipeline.state || overview.pipeline.status}</p><p>Deployed Kubernetes model: {overview.deployment.model_version || 'unknown'} · {overview.deployment.image || 'Image unknown'}</p></section>
        <section><h3>Recent incidents</h3><IncidentList incidents={overview.incidents} open={open} /></section>
        <section><h3>Detailed tools</h3><div className="links">{Object.entries(overview.links).map(([name, url]) => <a key={name} href={url} target="_blank" rel="noreferrer">{name}</a>)}</div></section>
      </>}
      {view === 'incidents' && <section><p className="subtle">Alerts and investigations for the Iris deployment.</p><IncidentList incidents={incidents} open={open} /></section>}
      {view === 'detail' && selected && <>
        <button className="text" onClick={() => setView('incidents')}>← Incidents</button>
        <section><div className="row"><h3>{selected.title}</h3><span className="pill">{selected.status.replaceAll('_', ' ')}</span></div>
          <p className="subtle">{selected.source} · {new Date(selected.created_at).toLocaleString()}</p></section>
        <section><div className="row"><h3>Evidence</h3>{selected.status === 'open' && <button disabled={busy} onClick={() => void run(async () => { const data = await request<{ evidence_sent_to_provider: Record<string, unknown> }>(`/incidents/${selected.id}/evidence`, 'POST'); setSelected({ ...selected, evidence: data.evidence_sent_to_provider }) }, 'Evidence refreshed')}>Collect evidence</button>}</div>
          <p className="subtle">This evidence is sent to the selected AI provider when you request a diagnosis.</p>
          <pre>{JSON.stringify(selected.evidence, null, 2)}</pre>
          {typeof selected.evidence.drift === 'object' && selected.evidence.drift !== null && 'report_link' in selected.evidence.drift &&
            <button className="text" onClick={() => void run(() => report(String((selected.evidence.drift as Record<string, unknown>).report_link).split('/').pop() || ''), 'Report opened')}>Open drift report</button>}
        </section>
        <section><h3>Agent diagnosis</h3><p>{selected.diagnosis || 'No diagnosis yet.'}</p>
          {selected.status === 'open' && <div className="row"><label>Provider <select value={provider} onChange={event => setProvider(event.target.value)}><option value="openai">OpenAI</option><option value="gemini">Gemini</option><option value="anthropic">Anthropic</option></select></label>
            <button disabled={busy} onClick={() => void run(async () => { setSelected(await request<Incident>(`/incidents/${selected.id}/diagnose`, 'POST', { provider })) }, 'Diagnosis recorded')}>Ask assistant</button></div>}
        </section>
        <section><h3>Proposed action</h3>{selected.proposal ? <><pre>{JSON.stringify(selected.proposal, null, 2)}</pre>
          <p className="subtle">Exact action digest: <code>{selected.proposal_digest}</code></p>
          {selected.status === 'pending' && canOperate && <button disabled={busy} onClick={() => void run(async () => { setSelected(await request<Incident>(`/incidents/${selected.id}/approve`, 'POST', { action_digest: selected.proposal_digest })) }, 'Approval recorded')}>Approve exact action</button>}</> : <><p className="subtle">No safe action proposed from the available evidence.</p>
            {selected.status === 'open' && selected.diagnosis && canOperate && <div className="actions"><p>Propose a specific approved action for operator review.</p>
              <label>Action <select value={actionTool} onChange={event => setActionTool(event.target.value)}><option value="k8s_restart">Restart serving deployment</option><option value="k8s_scale">Scale serving deployment</option><option value="airflow_trigger_dag">Trigger training DAG</option><option value="deploy">Deploy exact version</option><option value="rollback">Rollback to exact version</option></select></label>
              {(actionTool === 'deploy' || actionTool === 'rollback') && <label>Model version <input value={targetVersion} onChange={event => setTargetVersion(event.target.value)} inputMode="numeric" /></label>}
              {actionTool === 'k8s_scale' && <label>Replicas <input type="number" min="1" max="10" value={replicas} onChange={event => setReplicas(Number(event.target.value))} /></label>}
              <button disabled={busy || ((actionTool === 'deploy' || actionTool === 'rollback') && !/^\d+$/.test(targetVersion)) || (actionTool === 'k8s_scale' && (!Number.isInteger(replicas) || replicas < 1 || replicas > 10))} onClick={() => void run(async () => {
                const action = actionTool === 'airflow_trigger_dag' ? { tool: actionTool, dag_id: 'ml_training_pipeline' } :
                  actionTool === 'k8s_restart' ? { tool: actionTool, namespace: 'mlops-app', deployment: 'mlops-prediction-deployment' } :
                  actionTool === 'k8s_scale' ? { tool: actionTool, namespace: 'mlops-app', deployment: 'mlops-prediction-deployment', replicas } :
                  { tool: actionTool, namespace: 'mlops-app', deployment: 'mlops-prediction-deployment', model_name: 'iris_classifier', model_version: targetVersion }
                setSelected(await request<Incident>(`/incidents/${selected.id}/propose`, 'POST', { action }))
              }, 'Action proposed')}>Save exact proposal</button></div>}</>}</section>
        {selected.outcome && <section><h3>Verification</h3><pre>{JSON.stringify(selected.outcome, null, 2)}</pre>
          {selected.status === 'verifying' && canOperate && <button disabled={busy} onClick={() => void run(async () => { setSelected(await request<Incident>(`/incidents/${selected.id}/verify`, 'POST')) }, 'Verification checked')}>Check outcome again</button>}</section>}
      </>}
      {view === 'settings' && <section><h3>AI provider key</h3><p className="subtle">Your key stays encrypted on the server. Only the evidence shown in an incident is sent for diagnosis.</p>
        <p>Saved: {providers.length ? providers.join(', ') : 'none'}</p>
        <label>Provider <select value={provider} onChange={event => setProvider(event.target.value)}><option value="openai">OpenAI</option><option value="gemini">Gemini</option><option value="anthropic">Anthropic</option></select></label>
        <label>API key <input type="password" value={key} onChange={event => setKey(event.target.value)} autoComplete="off" /></label>
        <div className="row actions"><button disabled={busy || !key} onClick={() => void run(async () => { await request(`/provider-keys/${provider}`, 'PUT', { key }); setKey(''); setProviders((await request<{ saved_providers: string[] }>('/provider-keys')).saved_providers) }, 'Key saved')}>Save or replace</button>
          <button className="secondary" disabled={busy || (!key && !providers.includes(provider))} onClick={() => void run(() => request(`/provider-keys/${provider}/test`, 'POST', { key: key || null }), 'Provider connected')}>Test</button>
          <button className="danger" disabled={busy || !providers.includes(provider)} onClick={() => void run(async () => { await request(`/provider-keys/${provider}`, 'DELETE'); setProviders((await request<{ saved_providers: string[] }>('/provider-keys')).saved_providers) }, 'Key deleted')}>Delete</button></div>
      </section>}
      {view === 'audit' && <section><h3>Audit history</h3><div className="list">{audit.map(event => <div key={event.id} className="list-item"><div><strong>{event.event.replaceAll('_', ' ')}</strong><small>{event.actor} · {new Date(event.at).toLocaleString()}</small></div><span>{event.incident_id?.slice(0, 8) || 'System'}</span></div>)}</div></section>}
    </main>
  </div>
}

function IncidentList({ incidents, open }: { incidents: Incident[]; open: (incident: Incident) => void }) {
  if (!incidents.length) return <p className="empty">No incidents recorded.</p>
  return <div className="list">{incidents.map(incident => <button className="list-item" key={incident.id} onClick={() => open(incident)}><div><strong>{incident.title}</strong><small>{incident.source} · {new Date(incident.created_at).toLocaleString()}</small></div><span className="pill">{incident.status.replaceAll('_', ' ')}</span></button>)}</div>
}
