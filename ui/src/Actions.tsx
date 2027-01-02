import { useState } from 'react'
import { actionNames, actionTitle, useWorkspace, type Action, type Incident } from './workspace'
import { Copy, DataFields, Icon, Modal, Restricted, RoleBadge, Status, date } from './ui'

type Submit = (operation: string, body?: object) => void

export function Propose({ incident, submit, disabled }: { incident: Incident; submit: Submit; disabled: boolean }) {
  const { overview, overviewFailed, role } = useWorkspace()
  const [tool, select] = useState('')
  const [value, setValue] = useState('')
  if (!overview) return <p className="muted">{overviewFailed
    ? 'Action targets are unavailable. Refresh the workspace to try again.' : 'Loading action targets…'}</p>
  const { action_templates: templates, replica_bounds: [min, max] } = overview
  const scale = tool === 'k8s_scale'
  const model = tool === 'deploy' || tool === 'rollback'
  const rerun = tool === 'connected_rerun'
  const run = incident.evidence.run
  const sourceRun = run && typeof run === 'object' && !Array.isArray(run) && 'run_id' in run
    && typeof run.run_id === 'string' ? run.run_id : ''
  const target = tool === 'deploy' ? overview.registry.candidate : overview.deployment.previous_model_version
  const valid = tool && templates[tool] && (!model || (!!target && /^[1-9]\d*$/.test(target)))
    && (!scale || (Number.isInteger(Number(value)) && Number(value) >= min && Number(value) <= max))
    && (!rerun || !!sourceRun)
  const locked = role === 'viewer' || disabled
  return <form className="stack" onSubmit={e => {
    e.preventDefault()
    if (!valid || locked) return
    const parameters = scale ? { replicas: Number(value) } : model ? { model_version: target }
      : rerun ? { source_run_id: sourceRun } : {}
    const action = { tool, ...templates[tool], ...parameters }
    submit('propose', { action })
  }}>
    <div className="row wrap">
      <label className="grow">Allowed action<select value={tool} disabled={locked} required
        onChange={e => { select(e.target.value); setValue('') }}>
        <option value="">Select an allowed action</option>
        {Object.keys(templates).map(key => <option key={key} value={key}>{actionNames[key] || key}</option>)}
      </select></label>
      {model && <label>Model version<input readOnly value={valid ? target ?? '' : 'Unavailable'}/></label>}
      {rerun && <label>Source run<input readOnly value={sourceRun || 'Unavailable'}/></label>}
      {scale && <label>Replicas ({min} to {max})<input required type="number" min={min} max={max} step={1} disabled={locked}
        value={value} onChange={e => setValue(e.target.value)}/></label>}
    </div>
    {tool && <DataFields values={templates[tool]}/>}
    {model && <small>{tool === 'deploy'
      ? valid ? 'Current MLflow candidate. The version is checked again before deployment.' : 'No MLflow candidate is available.'
      : valid ? 'Previous version recorded by Kubernetes.' : 'No previous deployment is available for rollback.'}</small>}
    <div><Restricted className="primary" disabled={!valid || disabled}>Save proposal</Restricted></div>
  </form>
}

function Impact({ action }: { action: Action }) {
  switch (action.tool) {
    case 'airflow_trigger_dag':
      return <ul className="impact">
        <li>Queues one run of <code>{action.dag_id}</code> in Airflow.</li>
        <li>Promotes a new candidate in MLflow if the quality gate passes.</li>
        <li>Deployment requires separate approval.</li>
      </ul>
    case 'k8s_restart':
      return <p>Restarts the serving pods in a rolling update and checks readiness. The pinned model version stays the same.</p>
    case 'k8s_scale':
      return <p>Sets the desired replica count to <code>{action.replicas}</code> and checks the rollout against that target.</p>
    case 'deploy':
    case 'rollback':
      return <p>{action.tool === 'deploy' ? 'Deploys the current candidate.' : 'Restores the previously recorded deployment.'} The
        champion alias moves only after rollout and live prediction checks pass. If the change fails, the service attempts to restore the prior version when available.</p>
    case 'connected_rerun':
      return <p>Queues one rerun of source run <code>{action.source_run_id}</code> for the connected worker. The worker claims it once;
        verification requires a terminal event linked to this source run.</p>
    default:
      return <p>Review the saved target before proceeding.</p>
  }
}

function Review({ action, digest, cancelling, close, submit }: {
  action: Action; digest: string; cancelling: boolean; close: () => void; submit: Submit
}) {
  const [checked, setChecked] = useState(false)
  return <Modal title={cancelling ? 'Cancel this proposal?' : 'Approve this action?'} className="review" onClose={close}>
    <div className="stack">
      <div className="inset"><DataFields values={{ action: actionTitle(action), ...action, digest }}/></div>
      {cancelling ? <p>Cancellation closes this proposal without running it. It cannot be approved later.</p>
        : <><Impact action={action}/>
          <label className="row confirmation"><input type="checkbox" checked={checked}
            onChange={event => setChecked(event.target.checked)}/>I have reviewed the exact action above</label></>}
      <footer className="actions">
        <button data-initial onClick={close}>{cancelling ? 'Keep proposal' : 'Cancel'}</button>
        <button className={cancelling ? 'danger solid' : 'primary'} disabled={!cancelling && !checked}
          onClick={() => {
            close()
            submit(cancelling ? 'cancel' : 'approve', { action_digest: digest })
          }}>{cancelling ? 'Cancel proposal' : 'Approve and run'}</button>
      </footer>
    </div>
  </Modal>
}

export function ProposedAction({ incident, submit, disabled, review, open }: {
  incident: Incident; submit: Submit; disabled: boolean; review: 'approve' | 'cancel' | null
  open: (value: 'approve' | 'cancel' | null) => void
}) {
  const { role, user, subject } = useWorkspace()
  const { proposal, proposal_digest: digest, status } = incident
  const proposed = incident.events.find(entry => entry.event === 'action_proposed')
  return <section className="panel stack">
    <div className="spread wrap"><h2>{!proposal && incident.diagnosis ? 'Propose an action' : 'Proposed action'}</h2>
      {proposal && <Status value={status}/>}</div>
    {!proposal ? incident.diagnosis && status === 'open'
      ? <Propose incident={incident} submit={submit} disabled={disabled}/>
      : <p className="muted">Run a diagnosis to identify a response or propose an allowed action.</p>
      : <>
        <div className="inset"><DataFields values={{ action: actionTitle(proposal), ...proposal }}/></div>
        {status === 'pending' && <div className="stack tight"><h3>What this will do</h3><Impact action={proposal}/></div>}
        {digest && <div className="stack tight">
          <small>SHA-256 action digest · Approval applies only to this exact action.</small>
          <div className="digest row"><code>{digest}</code><Copy value={digest}/></div>
        </div>}
        {proposed && <small>Proposed by {proposed.actor === subject ? user : proposed.actor} · {date(proposed.at)}</small>}
        {status === 'pending' && digest && <>
          <footer className="actions">
            {role === 'viewer' && <RoleBadge role={role}/>}
            <Restricted className="danger" onClick={() => open('cancel')} disabled={disabled}>Cancel proposal</Restricted>
            <Restricted className="primary" onClick={() => open('approve')} disabled={disabled}>Review and approve</Restricted>
          </footer>
          {review && role !== 'viewer' && <Review key={digest} action={proposal} digest={digest} cancelling={review === 'cancel'}
            close={() => open(null)} submit={submit}/>}
        </>}
        {status === 'cancelled' && <p className="muted"><Icon name="close"/> The proposal was cancelled before execution.</p>}
      </>}
  </section>
}
