import { useCallback, useEffect, useMemo, useRef, useState } from 'react'
import type Keycloak from 'keycloak-js'
import { client, useQuery, WorkspaceContext, type Overview, type PipelineSummary, type Role } from './workspace'
import { Icon, LoadState, RoleBadge, date, relative } from './ui'
import { OverviewPage } from './Overview'
import { DriftPage } from './Drift'
import { Incidents } from './Lists'
import Audit from './Audit'
import IncidentPage from './Incident'
import Settings from './Settings'

const sections = { overview: 'Overview', incidents: 'Incidents', audit: 'Audit', settings: 'Settings' }
type Section = keyof typeof sections

function userRole(keycloak: Keycloak): Role | undefined {
  return (['admin', 'operator', 'viewer'] as const).find(role => keycloak.hasRealmRole(role))
}

export default function App({ keycloak }: { keycloak: Keycloak }) {
  const [expired, setExpired] = useState(false)
  const [role, setRole] = useState(() => userRole(keycloak))
  useEffect(() => {
    keycloak.onAuthRefreshError = () => setExpired(true)
    keycloak.onAuthRefreshSuccess = () => setRole(userRole(keycloak))
    keycloak.onTokenExpired = () => { void keycloak.updateToken(30).catch(() => setExpired(true)) }
    return () => {
      keycloak.onAuthRefreshError = keycloak.onAuthRefreshSuccess = keycloak.onTokenExpired = undefined
    }
  }, [keycloak])
  const api = useMemo(() => client(keycloak, () => setExpired(true)), [keycloak])
  if (expired || !role) return <main className="auth"><section className="panel empty" role="alert">
    <Icon name="lock" size={24}/>
    <h2>{expired ? 'Session expired' : 'You don’t have access to this workspace'}</h2>
    <p>{expired ? 'Sign in again to continue. Unsaved text will be lost.' : 'Ask your administrator to assign a workspace role.'}</p>
    {expired ? <button className="primary" onClick={() => void keycloak.login()}>Sign in</button>
      : <button onClick={() => void keycloak.logout()}>Sign out</button>}
  </section></main>
  return <Console api={api} keycloak={keycloak} role={role}/>
}

function Console({ api, keycloak, role }: { api: ReturnType<typeof client>; keycloak: Keycloak; role: Role }) {
  const [route, setRoute] = useState(location.pathname + location.search)
  const [crumb, setCrumb] = useState('')
  const [revision, setRevision] = useState(0)
  const [minute, setMinute] = useState(0)
  const [message, notify] = useState('')
  const content = useRef<HTMLElement>(null)
  const refresh = useCallback(() => setRevision(n => n + 1), [])
  const navigate = useCallback((path: string) => {
    const target = new URL(path, location.origin)
    const selected = new URLSearchParams(location.search).get('pipeline')
    if (selected && !target.searchParams.has('pipeline')) target.searchParams.set('pipeline', selected)
    const next = target.pathname + target.search
    if (location.pathname + location.search !== next) history.pushState(null, '', next)
    setRoute(next)
  }, [])
  const selectPipeline = useCallback((id: string) => {
    const next = '/?pipeline=' + encodeURIComponent(id)
    history.pushState(null, '', next)
    setRoute(next)
    setRevision(n => n + 1)
  }, [])
  useEffect(() => {
    const back = () => setRoute(location.pathname + location.search)
    const sync = () => { if (!document.hidden) setMinute(n => n + 1) }
    const check = setInterval(sync, 60000)
    document.addEventListener('visibilitychange', sync)
    window.addEventListener('popstate', back)
    return () => {
      clearInterval(check)
      document.removeEventListener('visibilitychange', sync)
      window.removeEventListener('popstate', back)
    }
  }, [])
  const { pathname, searchParams } = new URL(route, location.origin)
  const [, section, id] = pathname.split('/')
  const current: Section = section === 'reports' || !section ? 'overview'
    : Object.hasOwn(sections, section) ? section as Section : 'overview'
  const detail = current === 'incidents' && id
  const drift = section === 'reports'
  const title = drift ? 'Drift report' : detail ? crumb || 'Incident detail' : sections[current]
  useEffect(() => {
    document.title = title + ' · MLOps'
  }, [title])
  useEffect(() => {
    setCrumb('')
    notify('')
    content.current?.focus({ preventScroll: true })
    window.scrollTo(0, 0)
  }, [route])
  const summary = useQuery<Overview>(api, '/overview', revision + minute)
  const catalog = useQuery<PipelineSummary[]>(api, '/pipelines', revision)
  const overview = summary.data
  const pipelineId = searchParams.get('pipeline') || overview?.pipeline_id || catalog.data?.[0]?.id || ''
  const unreachable = overview?.pipeline_kind === 'native'
    ? [overview.serving, overview.deployment, overview.pipeline, overview.registry, overview.drift]
      .some(item => item.status === 'unknown') || overview.health === 'unknown'
    : overview?.pipeline.status === 'unknown'
  const subject = keycloak.subject || keycloak.tokenParsed?.sub || ''
  const user = keycloak.tokenParsed?.preferred_username || keycloak.tokenParsed?.name || subject
  const active = overview?.attention_count
  const list = current === 'audit' || (current === 'incidents' && !detail)
  return <WorkspaceContext.Provider value={{ api, overview, overviewFailed: !!summary.error, role, user, subject,
    pipelines: catalog.data ?? [], pipelineId, selectPipeline,
    revision: list ? revision + minute : revision, refresh, navigate, notify }}>
    <div className="shell">
      <aside className="rail">
        <div className="brand"><Icon name="hub" size={19}/>MLOps</div>
        <label className="pipeline-picker">Pipeline
          <select aria-label="Pipeline" value={pipelineId} onChange={event => selectPipeline(event.target.value)}
            disabled={!catalog.data?.length}>
            {(catalog.data ?? []).map(item => <option key={item.id} value={item.id}>{item.name}</option>)}
          </select>
        </label>
        <nav aria-label="Main navigation">
          {(Object.keys(sections) as Section[]).map(name => <button key={name}
            className={'nav-item ' + name} aria-label={sections[name]} aria-current={current === name ? 'page' : undefined}
            onClick={() => navigate(name === 'overview' ? '/' : '/' + name)}>
            <Icon name={name} size={18}/>{sections[name]}
            {name === 'incidents' && active !== undefined && active > 0 &&
              <span className="badge" title={active + ' incidents need attention'}>{active}</span>}
          </button>)}
        </nav>
      </aside>
      <div className="workspace">
        <header className="topbar row">
          <div className="crumb row">{(detail || drift) && <>
            <button className="plain" onClick={() => navigate(detail ? '/incidents' : '/')}>{sections[current]}</button>
            <Icon name="chevron" size={12}/>
          </>}<span>{title}</span></div>
          <button className={'chip freshness end ' + (unreachable || summary.error ? 'warn' : '')}
            aria-label="Refresh workspace" disabled={summary.loading} onClick={refresh}
            title={(overview ? 'Last checked ' + date(overview.checked_at) + '. ' : '') + 'Refresh workspace'}>
            <Icon name={unreachable || summary.error ? 'warning' : 'clock'} size={14}/>
            <span>{summary.error ? 'Control service unavailable' : unreachable ? 'Some sources unreachable'
              : overview ? 'Data checked ' + relative(overview.checked_at) : 'Checking data…'}</span>
          </button>
          <div className="account row"><span className="username" title={user}>{user}</span><RoleBadge role={role}/></div>
          <button aria-label="Sign out" onClick={() => void keycloak.logout({ redirectUri: location.origin + '/' })}>
            <Icon name="logout" size={15}/><span className="signout-label">Sign out</span>
          </button>
        </header>
        <main ref={content} tabIndex={-1} className="content">
          {message && <div role="status" className="notice row"><Icon name="check"/>{message}
            <button className="plain end" aria-label="Dismiss message" onClick={() => notify('')}><Icon name="close"/></button>
          </div>}
          {summary.error && <LoadState error={summary.error} label="overview"/>}
          {drift ? <DriftPage key={pipelineId + pathname} id={id}/>
            : detail ? <IncidentPage key={pipelineId + id} id={id} setCrumb={setCrumb}/>
            : current === 'incidents' ? <Incidents key={pipelineId}/>
            : current === 'audit' ? <Audit key={route} incidentId={searchParams.get('incident')}/>
            : current === 'settings' ? <Settings key={pipelineId}/>
            : <OverviewPage key={pipelineId} failed={!!summary.error}/>}
        </main>
      </div>
    </div>
  </WorkspaceContext.Provider>
}
