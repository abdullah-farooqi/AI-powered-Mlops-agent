import { createContext, useContext, useEffect, useRef, useState } from 'react'
import type Keycloak from 'keycloak-js'

export type Role = 'admin' | 'operator' | 'viewer'
export type Action = {
  tool: string
  dag_id?: string
  deployment?: string
  namespace?: string
  model_name?: string
  model_version?: string
  replicas?: number
  pipeline_id?: string
  source_run_id?: string
}
export type PipelineSummary = {
  id: string; name: string; task: 'classification' | 'regression' | 'custom'; kind: 'native' | 'connected'
  features: { name: string; kind: string }[]; classes: string[]; allow_rerun: boolean
}
export type AuditEvent = {
  id: string
  actor: string
  event: string
  incident_id: string | null
  at: string
  detail: Record<string, unknown>
}
export type Brief = { id: string; title: string; source: string; status: string; created_at: string }
export type Incident = Brief & {
  updated_at?: string
  evidence: Record<string, unknown>
  evidence_digest: string
  diagnosis: string | null
  proposal: Action | null
  proposal_digest: string | null
  outcome: Record<string, unknown> | null
  approved_by: string | null
  events: AuditEvent[]
}
export type Drift = {
  id?: string
  status: string
  model_version: string | null
  created_at?: string
  report_link?: string | null
  summary: {
    drifted_column_share?: number | null
    column_count?: number
    incident_threshold?: number
    sample_count?: number
    required?: number
    last_sample_at?: string
    reference_run_id?: string
    reason?: string
    features?: {
      feature: string; drifted: boolean | null; method: string | null; score: number | null
      current_mean: number | null; reference_mean: number | null
    }[]
  }
}
export type Overview = {
  pipeline_id: string
  pipeline_kind: 'native' | 'connected'
  pipeline_name: string
  task: 'classification' | 'regression' | 'custom'
  checked_at: string
  attention_count: number
  attention: Brief[]
  health: string
  model_name: string | null
  model_version: string | null
  predictions_30d: number | null
  prediction_window_days: number
  label_names: string[]
  labeled_quality: { status: string; sample_count: number; required: number; accuracy?: number; f1_weighted?: number; mae?: number; rmse?: number }
  pipeline: { status: string; state?: string; dag_id?: string; run_id?: string; start_date?: string; end_date?: string }
  registry: { status: string; candidate?: string | null; champion?: string | null }
  deployment: {
    status: string; deployment?: string; model_version?: string; previous_model_version?: string | null; namespace?: string; image?: string
    desired_replicas?: number; ready_replicas?: number; environment?: string
  }
  serving: { status: string; namespace?: string; pods?: { name: string; phase: string; ready: boolean; restarts: number }[] }
  drift: Drift
  links: Record<string, string>
  action_templates: Record<string, Omit<Action, 'tool'>>
  replica_bounds: [number, number]
}
export type Keys = { available_providers: string[]; saved_providers: string[] }
export const providers: Record<string, string> = { openai: 'OpenAI', gemini: 'Gemini', anthropic: 'Anthropic' }
export const actionNames: Record<string, string> = {
  airflow_trigger_dag: 'Trigger training pipeline', k8s_restart: 'Restart serving deployment',
  k8s_scale: 'Scale serving deployment', deploy: 'Deploy model version', rollback: 'Roll back model version',
  connected_rerun: 'Request linked pipeline rerun',
}

export function actionTitle(action: Action) {
  if (action.dag_id) return 'Trigger ' + action.dag_id
  const title = actionNames[action.tool] ?? action.tool
  if (action.source_run_id) return title + ' for ' + action.source_run_id
  if (action.model_version) return title + ' ' + action.model_version
  if (action.replicas) return title + ' to ' + action.replicas
  return title
}

export function sourceName(source: string) {
  if (source.startsWith('alert:')) return 'Alert'
  if (source === 'service') return 'Unavailable service'
  return source.charAt(0).toUpperCase() + source.slice(1)
}

export class ApiError extends Error {
  constructor(message: string, readonly status: number) { super(message) }
}

export function client(auth: Keycloak, expired: () => void) {
  const base = (import.meta.env.VITE_CONTROL_URL || 'http://localhost:8002').replace(/\/$/, '')
  async function request(path: string, method = 'GET', body?: unknown): Promise<Response> {
    try {
      await auth.updateToken(30)
      if (!auth.token) throw new Error()
    } catch {
      expired()
      throw new ApiError('Session expired', 401)
    }
    const headers = new Headers({ Authorization: 'Bearer ' + auth.token })
    if (body !== undefined) headers.set('Content-Type', 'application/json')
    let response: Response
    try {
      const url = new URL(base + path, location.origin)
      const selected = new URLSearchParams(location.search).get('pipeline')
      if (selected && !path.startsWith('/pipelines')) url.searchParams.set('pipeline', selected)
      response = await fetch(url, { method, headers, body: body === undefined ? undefined : JSON.stringify(body), cache: 'no-store' })
    } catch {
      throw new ApiError('The control service is not responding. Data may be out of date.', 0)
    }
    if (response.status === 401) expired()
    if (!response.ok) {
      const error = await response.json().catch(() => ({}))
      const detail = typeof error.detail === 'string' ? error.detail : error.detail?.[0]?.msg
      throw new ApiError(detail || 'Request failed (HTTP ' + response.status + ')', response.status)
    }
    return response
  }
  const json = async <T>(path: string, method = 'GET', body?: unknown): Promise<T> =>
    (await request(path, method, body)).json()
  const file = async (path: string) => (await request(path)).blob()
  return Object.assign(json, { file })
}

export type Request = ReturnType<typeof client>

export function useQuery<T>(request: Request, path: string, refresh: number) {
  const scope = new URLSearchParams(location.search).get('pipeline') || ''
  const key = path + '|' + scope
  const [result, setResult] = useState<{ path: string; data?: T; error?: ApiError; loading: boolean }>({ path: key, loading: true })
  useEffect(() => {
    if (!path) return
    let active = true
    setResult({ path: key, loading: true })
    request<T>(path).then(data => {
      if (active) setResult({ path: key, data, loading: false })
    }).catch(error => {
      if (active) setResult({ path: key, error, loading: false })
    })
    return () => { active = false }
  }, [path, key, request, refresh])
  return result.path === key ? result : { path: key, data: undefined, loading: true, error: undefined }
}

type Workspace = {
  api: Request
  role: Role
  user: string
  subject: string
  overview?: Overview
  pipelines: PipelineSummary[]
  pipelineId: string
  selectPipeline: (id: string) => void
  overviewFailed: boolean
  revision: number
  refresh: () => void
  navigate: (path: string) => void
  notify: (message: string) => void
}
export const WorkspaceContext = createContext<Workspace | null>(null)
export function useWorkspace() {
  const value = useContext(WorkspaceContext)
  if (!value) throw new Error('Missing workspace')
  return value
}

export function useOperation() {
  const lock = useRef(false)
  const [busy, setBusy] = useState('')
  const [error, setError] = useState('')
  async function run(name: string, action: () => Promise<void>) {
    if (lock.current) return
    lock.current = true
    setBusy(name)
    setError('')
    try { await action() }
    catch (reason) { setError(reason instanceof Error ? reason.message : 'Request failed. Try again.') }
    finally { lock.current = false; setBusy('') }
  }
  return { busy, error, run, setError }
}
