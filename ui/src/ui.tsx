import { useEffect, useRef, useState } from 'react'
import type { ButtonHTMLAttributes, ReactNode } from 'react'
import { useWorkspace, type ApiError, type Role } from './workspace'

type IconName = 'overview' | 'incidents' | 'audit' | 'settings' | 'clock' | 'check' | 'warning' | 'help' | 'refresh' | 'external' | 'arrow' | 'close' | 'shield' | 'search' | 'lock' | 'download' | 'copy' | 'chevron' | 'plus' | 'file' | 'logout' | 'database' | 'activity' | 'key' | 'hub' | 'eye' | 'eyeOff' | 'circle' | 'target' | 'sort' | 'hourglass' | 'minus' | 'play' | 'error' | 'person'

export function Icon({ name, size = 16 }: { name: IconName; size?: number }) {
  const paths: Record<IconName, ReactNode> = {
    hub: <><circle cx="12" cy="12" r="3"/><circle cx="12" cy="3" r="2"/><circle cx="3.5" cy="9" r="2"/><circle cx="20.5" cy="9" r="2"/><circle cx="6.5" cy="20" r="2"/><circle cx="17.5" cy="20" r="2"/><path d="M12 5v4M5.5 10l3.5 1M18.5 10 15 11M8 18l2.5-3.5M16 18l-2.5-3.5"/></>,
    eye: <><path d="M2 12q10-15 20 0-10 15-20 0Z"/><circle cx="12" cy="12" r="3"/></>,
    eyeOff: <><path d="m3 3 18 18M9 5q7-2 13 7l-3 4M6 6l-4 6q6 9 13 7"/></>,
    circle: <circle cx="12" cy="12" r="9"/>,
    target: <><circle cx="12" cy="12" r="9"/><circle cx="12" cy="12" r="4" fill="currentColor"/></>,
    sort: <path d="m8 8 4-4 4 4m-8 8 4 4 4-4"/>,
    hourglass: <path d="M6 3h12v4l-5 5 5 5v4H6v-4l5-5-5-5ZM6 7h12M6 18h12"/>,
    minus: <path d="M5 12h14"/>,
    play: <><circle cx="12" cy="12" r="9"/><path d="m10 8 6 4-6 4Z" fill="currentColor"/></>,
    error: <><circle cx="12" cy="12" r="9"/><path d="M12 7v6m0 3h.01"/></>,
    person: <><circle cx="12" cy="7" r="4"/><path d="M4 21a8 8 0 0 1 16 0"/></>,
    overview: <><rect x="3" y="3" width="7" height="7" rx="1"/><rect x="14" y="3" width="7" height="7" rx="1"/><rect x="3" y="14" width="7" height="7" rx="1"/><rect x="14" y="14" width="7" height="7" rx="1"/></>,
    incidents: <><path d="M12 3 2.5 20h19L12 3Z"/><path d="M12 9v5M12 17h.01"/></>,
    audit: <><path d="M3 12a9 9 0 1 0 2-5.6M3 3v5h5"/><path d="M12 7v5l3 2"/></>,
    settings: <><circle cx="12" cy="12" r="3"/><path d="m19 13.5 2-1.5-2-1.5-.5-2 1-2-2-2-2 1-2-.5L12 3l-1.5 2-2 .5-2-1-2 2 1 2-.5 2L3 12l2 1.5.5 2-1 2 2 2 2-1 2 .5L12 21l1.5-2 2-.5 2 1 2-2-1-2 .5-2Z"/></>,
    clock: <><circle cx="12" cy="12" r="9"/><path d="M12 7v5l3 2"/></>,
    check: <><circle cx="12" cy="12" r="9"/><path d="m8 12 2.5 2.5L16 9"/></>,
    warning: <><path d="M12 3 2.5 20h19L12 3Z"/><path d="M12 9v5M12 17h.01"/></>,
    help: <><circle cx="12" cy="12" r="9"/><path d="M9.5 9a2.5 2.5 0 1 1 4 2c-1.5 1-1.5 1.5-1.5 3M12 17h.01"/></>,
    refresh: <><path d="M20 7v5h-5M4 17v-5h5"/><path d="M5 9a8 8 0 0 1 14-2l1 5M4 12l1 5a8 8 0 0 0 14-2"/></>,
    external: <><path d="M13 4h7v7M20 4l-9 9"/><path d="M20 13v6a1 1 0 0 1-1 1H5a1 1 0 0 1-1-1V5a1 1 0 0 1 1-1h6"/></>,
    arrow: <><path d="M4 12h16M14 6l6 6-6 6"/></>,
    close: <path d="M5 5l14 14M19 5 5 19"/>,
    shield: <><path d="M12 2 4 5v6c0 5 3.5 8.5 8 11 4.5-2.5 8-6 8-11V5l-8-3Z"/><path d="m9 12 2 2 4-4"/></>,
    search: <><circle cx="10.5" cy="10.5" r="6.5"/><path d="m15.5 15.5 5 5"/></>,
    lock: <><rect x="5" y="10" width="14" height="11" rx="2"/><path d="M8 10V7a4 4 0 0 1 8 0v3"/></>,
    download: <><path d="M12 3v12m-4-4 4 4 4-4M4 18v3h16v-3"/></>,
    copy: <><rect x="8" y="8" width="12" height="12" rx="2"/><path d="M16 8V6a2 2 0 0 0-2-2H6a2 2 0 0 0-2 2v8a2 2 0 0 0 2 2h2"/></>,
    chevron: <path d="m6 9 6 6 6-6"/>,
    plus: <path d="M12 4v16M4 12h16"/>,
    file: <><path d="M5 2h9l5 5v15H5V2Z"/><path d="M14 2v6h5M8 12h8M8 16h8"/></>,
    logout: <><path d="M10 4H5a2 2 0 0 0-2 2v12a2 2 0 0 0 2 2h5M14 7l5 5-5 5M19 12H9"/></>,
    database: <><ellipse cx="12" cy="5" rx="8" ry="3"/><path d="M4 5v14c0 1.7 3.6 3 8 3s8-1.3 8-3V5M4 12c0 1.7 3.6 3 8 3s8-1.3 8-3"/></>,
    activity: <path d="M2 12h5l3-7 4 14 3-7h5"/>,
    key: <><circle cx="8" cy="15" r="4"/><path d="m11 12 9-9 2 2-2 2-2-2-2 2 2 2-2 2"/></>,
  }
  return <svg className="icon" width={size} height={size} viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="1.7" strokeLinecap="round" strokeLinejoin="round" aria-hidden="true">{paths[name]}</svg>
}

export function text(value: unknown): string {
  if (value === null || value === undefined || value === '') return 'Unavailable'
  if (typeof value === 'boolean') return value ? 'Yes' : 'No'
  const label = String(value).replaceAll('_', ' ').replace(/\b(id|dag|api|url|f1|mlops)\b/gi,
    word => word.toLowerCase() === 'mlops' ? 'MLOps' : word.toUpperCase())
  return label.charAt(0).toUpperCase() + label.slice(1)
}

export function date(value?: string | null): string {
  if (!value) return 'Unavailable'
  const parsed = new Date(value)
  return Number.isNaN(parsed.getTime()) ? 'Unavailable' : parsed.toISOString().slice(0, 19).replace('T', ' ') + ' UTC'
}

export function relative(value?: string | null): string {
  if (!value) return 'Unavailable'
  const elapsed = Date.now() - new Date(value).getTime()
  if (!Number.isFinite(elapsed)) return 'Unavailable'
  const minutes = Math.max(0, Math.floor(elapsed / 60000))
  if (minutes < 1) return elapsed < 1000 ? 'just now' : Math.floor(elapsed / 1000) + 's ago'
  if (minutes < 60) return `${minutes} min ago`
  const hours = Math.floor(minutes / 60)
  if (hours < 24) return `${hours} h ago`
  return `${Math.floor(hours / 24)} d ago`
}

export function percent(value: unknown): string {
  return typeof value === 'number' && Number.isFinite(value) ? Number((value * 100).toFixed(1)) + '%' : 'Unavailable'
}

const statusStyles: Record<string, [IconName, string, string?]> = {
  pending: ['hourglass', 'warn', 'Awaiting approval'], open: ['target', 'open'], diagnosed: ['activity', 'good'],
  failed: ['error', 'bad'], error: ['error', 'bad'], unavailable: ['error', 'bad'], firing: ['error', 'bad'],
  drift_detected: ['warning', 'warn'], drifted: ['warning', 'warn'], stale_telemetry: ['clock', 'warn'],
  insufficient_data: ['hourglass', 'warn'], unknown: ['help', 'warn'], verifying: ['refresh', 'warn'],
  executing: ['play', 'good'], running: ['play', 'good'], success: ['check', 'good', 'Succeeded'],
  ready: ['check', 'good'], ok: ['check', 'good', 'Available'], measured: ['check', 'good'],
  succeeded: ['check', 'good'], saved: ['check', 'good'], not_saved: ['minus', 'neutral'],
  not_collected: ['minus', 'neutral'], not_drifted: ['minus', 'neutral'], cancelled: ['close', 'neutral'],
}

export function Status({ value, children }: { value?: string | null; children?: ReactNode }) {
  const status = value || 'unknown'
  const [icon, tone, name] = statusStyles[status] || ['clock', 'neutral']
  return <span className={'chip status ' + tone}><Icon name={icon} size={14}/>{children || name || text(status)}</span>
}

export function RoleBadge({ role }: { role: Role }) {
  return <span className="chip role"><Icon name={role === 'viewer' ? 'eye' : 'shield'} size={14}/>{text(role)}</span>
}

export function Restricted({ admin, children, ...props }: ButtonHTMLAttributes<HTMLButtonElement> & { admin?: boolean }) {
  const { role } = useWorkspace()
  const denied = admin ? role !== 'admin' : role === 'viewer'
  if (!denied) return <button {...props}>{children}</button>
  const why = admin ? 'Requires Admin role' : 'Requires Operator or Admin role'
  return <span className="restricted" tabIndex={0} title={why} aria-label={why}>
    <button {...props} disabled aria-description={why}><Icon name="lock" size={14}/>{children}</button>
    <span role="tooltip">{why}</span>
  </span>
}

export function Modal({ title, children, onClose, className = '', busy, role }: {
  title: string; children: ReactNode; onClose: () => void; className?: string; busy?: boolean; role?: Role
}) {
  const ref = useRef<HTMLDialogElement>(null)
  useEffect(() => {
    const dialog = ref.current
    dialog?.showModal()
    dialog?.querySelector<HTMLElement>('[data-initial]')?.focus()
    return () => { if (dialog?.open) dialog.close() }
  }, [])
  return <dialog ref={ref} className={`modal ${className}`} onCancel={event => {
    event.preventDefault()
    if (!busy) onClose()
  }} aria-label={title}>
    <div className="row modal-head"><h2>{title}</h2>{role && <RoleBadge role={role}/>}
      <button type="button" className="plain icon-button end" onClick={onClose} disabled={busy} aria-label="Close dialog">
        <Icon name="close"/>
      </button>
    </div>
    {children}
  </dialog>
}

export function InlineError({ message }: { message?: string }) {
  return message ? <p role="alert" className="row error-text"><Icon name="error"/>{message}</p> : null
}

export function LoadState({ error, label }: { error?: ApiError; label: string }) {
  const { refresh, navigate, role } = useWorkspace()
  if (error?.status === 403) return <section className="panel empty">
    <Icon name="lock" size={24}/><h2>You don’t have access to this page</h2>
    <RoleBadge role={role}/><button onClick={() => navigate('/')}>Back to Overview</button>
  </section>
  if (error) return <div className="alert row wrap" role="alert">
    <Icon name="warning"/>{error.message}<button className="end" onClick={refresh}><Icon name="refresh"/> Retry</button>
  </div>
  return <div className="panel loading" role="status">Loading {label}…</div>
}

export function Copy({ value }: { value: string }) {
  const [feedback, setFeedback] = useState('')
  useEffect(() => {
    const timer = setTimeout(() => setFeedback(''), 2000)
    return () => clearTimeout(timer)
  }, [feedback])
  return <button type="button" onClick={async () => {
    try { await navigator.clipboard.writeText(value); setFeedback('Copied') }
    catch { setFeedback('Copy unavailable') }
  }}><Icon name="copy" size={14}/><span aria-live="polite">{feedback || 'Copy'}</span></button>
}

export function SourceLinks() {
  const { overview, overviewFailed } = useWorkspace()
  const names: Record<string, string> = { grafana: 'Grafana', mlflow: 'MLflow', airflow: 'Airflow' }
  return <div className="stack tight">{Object.entries(overview?.links ?? {}).map(([name, url]) =>
    <a key={name} className="tool-link" href={url} target="_blank" rel="noopener noreferrer">
      {names[name] || text(name)}<Icon name="external" size={15}/>
    </a>)}
    {!overview && <span className="muted">{overviewFailed ? 'Source links unavailable' : 'Loading source links…'}</span>}
  </div>
}

export function DataFields({ values }: { values: Record<string, unknown> }) {
  return <dl className="fields">{Object.entries(values).map(([key, value]) =>
    <div key={key}><dt>{text(key)}</dt><dd>{typeof value === 'string' ? value || 'Unavailable'
      : typeof value === 'object' && value !== null ? JSON.stringify(value) : text(value)}</dd></div>)}</dl>
}
