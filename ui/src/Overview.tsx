import { useState } from 'react'
import { useOperation, useWorkspace, sourceName, type Overview } from './workspace'
import { DataFields, Icon, InlineError, LoadState, Modal, Restricted, SourceLinks, Status, date, relative } from './ui'
import { DriftInfo } from './Drift'

function LabelForm({ names, close }: { names: string[]; close: () => void }) {
  const { api, role, refresh, notify } = useWorkspace()
  const [id, setId] = useState('')
  const [label, setLabel] = useState<number>()
  const { error, busy, run, setError } = useOperation()
  return <Modal title="Submit a label" role={role} onClose={close} busy={!!busy}>
    <form className="stack" onSubmit={event => {
      event.preventDefault()
      if (label === undefined || !id.trim()) return
      void run('submit', async () => {
        await api('/labels/' + encodeURIComponent(id.trim()), 'POST', { label })
        close()
        notify('Label submitted for prediction ' + id.trim())
        refresh()
      })
    }}>
      <label>Prediction ID<input data-initial required className="mono" value={id} placeholder="Enter the prediction UUID"
        onChange={event => { setId(event.target.value); setError('') }}/></label>
      {!names.length ? <label>Observed value<input type="number" required step="any"
        onChange={event => { setLabel(Number.isFinite(event.target.valueAsNumber) ? event.target.valueAsNumber : undefined); setError('') }}/>
      </label> : names.length > 5 ? <label>True class<select required value={label ?? ''}
        onChange={e => setLabel(e.target.value ? Number(e.target.value) : undefined)}>
        <option value="">Choose a class</option>
        {names.map((name, index) => <option key={name} value={index}>{name}</option>)}
      </select></label> : <fieldset><legend>True class</legend>
        <div className="choices">{names.map((name, index) =>
          <label key={name}><input type="radio" name="true-class" required checked={label === index}
            onChange={() => setLabel(index)}/><span><code>{index}</code> {name}</span></label>)}</div>
      </fieldset>}
      <small>A label can be attached once. It is used to measure live quality.</small>
      <InlineError message={error}/>
      <footer className="actions"><button type="button" className="plain" onClick={close} disabled={!!busy}>Cancel</button>
        <button className="primary" disabled={!!busy || !id.trim() || label === undefined}>{busy ? 'Submitting…' : 'Submit label'}</button>
      </footer>
    </form>
  </Modal>
}

function Cluster({ overview, close }: { overview: Overview; close: () => void }) {
  const { serving, deployment } = overview
  return <Modal title="Kubernetes details" onClose={close} className="wide">
    <div className="stack">
      {deployment.status === 'success'
        ? <DataFields values={{ namespace: deployment.namespace, deployment: deployment.deployment, image: deployment.image,
          model_version: deployment.model_version, previous_version: deployment.previous_model_version,
          environment: deployment.environment,
          ready_replicas: deployment.ready_replicas, desired_replicas: deployment.desired_replicas }}/>
        : <Status value="unknown">Unknown · Deployment unavailable</Status>}
      <h3>Pods in {serving.namespace || 'this namespace'}</h3>
      {serving.pods?.length ? <div className="table-wrap"><table>
        <thead><tr><th>Name</th><th>Phase</th><th>Readiness</th><th>Restarts</th></tr></thead>
        <tbody>{serving.pods.map(pod => <tr key={pod.name}><td><code>{pod.name}</code></td><td>{pod.phase}</td>
          <td><Status value={pod.ready ? 'ready' : 'failed'}>{pod.ready ? 'Ready' : 'Not ready'}</Status></td>
          <td>{pod.restarts}</td></tr>)}</tbody>
      </table></div> : <p>{serving.pods ? 'No pods found.' : 'Pod information unavailable.'}</p>}
    </div>
  </Modal>
}

export function OverviewPage({ failed }: { failed: boolean }) {
  const { overview, navigate, refresh } = useWorkspace()
  const [dialog, setDialog] = useState<'label' | 'cluster' | null>(null)
  if (!overview) return failed ? <div className="metrics">{['Serving', 'Data drift', 'Training pipeline'].map(title =>
    <section key={title} className="panel"><div className="spread"><h3>{title}</h3><Status value="unknown"/></div>
      <p className="muted">Status unavailable</p></section>)}</div> : <LoadState label="overview"/>
  if (overview.pipeline_kind === 'connected') return <div className="stack">
    <div className="page-heading"><h1>Overview</h1><p>{overview.pipeline_name}</p></div>
    <div className="metrics">
      <section className="panel stack"><h3>Latest run</h3>
        <Status value={overview.pipeline.state || 'unknown'}/>
        <code>{overview.pipeline.run_id || 'No run events received'}</code>
        <small>Run status and metrics are supplied by the connected pipeline.</small></section>
      <section className="panel stack"><h3>Incidents needing attention</h3>
        <strong className="big">{overview.attention_count}</strong>
        <button onClick={() => navigate('/incidents')}>View incidents</button></section>
      <section className="panel stack"><h3>Predictions</h3>
        <strong className="big">{overview.predictions_30d ?? 0}</strong>
        <small>Received in the last {overview.prediction_window_days} days</small>
        {overview.task !== 'custom' && <Restricted onClick={() => setDialog('label')}>Submit a label</Restricted>}</section>
      {overview.task !== 'custom' && <section className="panel stack"><h3>Labeled quality</h3>
        <Status value={overview.labeled_quality.status}/>
        <small>{overview.labeled_quality.sample_count} labels for the latest run</small></section>}
    </div>
    {dialog === 'label' && <LabelForm names={overview.label_names} close={() => setDialog(null)}/>}
  </div>
  const { attention_count: total, attention, deployment, serving, pipeline, registry, drift,
    model_name: model, model_version: version, labeled_quality: quality, checked_at: at } = overview
  const checked = <time title={date(at)}>Checked {relative(at)}</time>
  const retry = <button onClick={refresh}><Icon name="refresh" size={14}/>Retry</button>
  const clusterReady = deployment.status === 'success' && serving.status === 'success'
  const candidate = registry.candidate
  return <>
    <div className="page-heading"><h1>Overview</h1><p>{overview.pipeline_name}</p></div>
    <section className="panel attention">
      <div className="spread wrap">
        <div className="row"><h3>Needs attention</h3><span className="count">{total} open</span></div>
        <button className="plain" onClick={() => navigate('/incidents')}>View all incidents <Icon name="arrow"/></button>
      </div>
      {attention.length === 0 && <p className="muted">No incidents need attention.</p>}
      {attention.map(item => <div className="attention-row" key={item.id}>
        <Status value={item.status}/><strong>{item.title}</strong>
        <span className="chip" title={item.source}>{sourceName(item.source)}</span>
        <time title={date(item.created_at)}>{relative(item.created_at)}</time>
        <button onClick={() => navigate('/incidents/' + item.id)}>Open incident</button>
      </div>)}
    </section>
    <div className="metrics">
      <section className="panel">
        <div className="spread"><h3>Serving</h3>{checked}</div>
        <div className="row wrap"><code>{model || 'Model unavailable'}</code>
          {version ? <code className="chip">v{version}</code> : <Status value="unknown">Unknown · No serving version</Status>}</div>
        {clusterReady ? <DataFields values={{
          pods: deployment.ready_replicas + '/' + deployment.desired_replicas + ' ready',
          deployment: deployment.deployment, namespace: deployment.namespace }}/>
          : <><Status value="unknown">Unknown · Kubernetes unavailable</Status>
            <p className="muted">Pod readiness could not be verified.</p></>}
        <footer className="spread">
          {(clusterReady || deployment.status === 'success' || serving.status === 'success') &&
            <button className="plain" onClick={() => setDialog('cluster')}>Open Kubernetes details <Icon name="arrow"/></button>}
          {(!clusterReady || !version) && retry}
        </footer>
      </section>
      <section className="panel">
        <div className="spread"><h3>Data drift</h3>{drift.created_at && <time title={date(drift.created_at)}>Checked {relative(drift.created_at)}</time>}</div>
        <DriftInfo drift={drift}/>
        <footer><button className="plain" onClick={() => navigate('/reports')}>View drift report <Icon name="arrow"/></button></footer>
      </section>
      <section className="panel">
        <div className="spread"><h3>Labeled quality</h3>{checked}</div>
        {quality.status === 'measured' ? overview.task === 'regression'
          ? <h2>MAE {quality.mae?.toPrecision(4)} · RMSE {quality.rmse?.toPrecision(4)}</h2>
          : <h2>Accuracy {quality.accuracy?.toFixed(2)} · Weighted F1 {quality.f1_weighted?.toFixed(2)}</h2>
          : <Status value={quality.status}/>}
        <p className="muted">{version ? quality.sample_count + ' labeled predictions' : 'Serving version unavailable'}</p>
        <footer className="spread wrap"><small>Minimum {quality.required} labels</small>
          <Restricted onClick={() => setDialog('label')}>Submit a label</Restricted>
        </footer>
      </section>
      <section className="panel">
        <div className="spread"><h3>Training pipeline</h3>{checked}</div>
        <div className="spread wrap"><code>{pipeline.dag_id || overview.action_templates.airflow_trigger_dag.dag_id}</code>
          <Status value={pipeline.state || pipeline.status}>{pipeline.status === 'unknown' ? 'Unknown · Airflow unavailable' : undefined}</Status>
        </div>
        {pipeline.status === 'unknown' ? <p className="muted">The latest run could not be checked.</p>
          : <DataFields values={{ [pipeline.end_date ? 'finished' : 'started']: date(pipeline.end_date || pipeline.start_date),
            candidate: registry.status === 'unknown' ? 'Unknown · MLflow unavailable' : candidate ? 'v' + candidate : 'No candidate' }}/>}
        <footer className="spread wrap">
          {candidate && version ? <small>Candidate v{candidate} {candidate === version ? 'matches the serving version.' : 'is not currently served.'}</small>
            : pipeline.run_id && <code>{pipeline.run_id}</code>}
          {(pipeline.status === 'unknown' || registry.status === 'unknown') && retry}
        </footer>
      </section>
      <section className="panel">
        <div className="spread"><h3>Predictions</h3>{checked}</div>
        <div><div className="big">{overview.predictions_30d?.toLocaleString() ?? 'Unknown'}</div>
          <p className="muted">in the last {overview.prediction_window_days} days</p></div>
        <footer><code>{model || 'Unknown model'} · {version ? 'v' + version : 'Version unknown'}</code></footer>
      </section>
      <section className="panel"><h3>Source tools</h3><SourceLinks/></section>
    </div>
    {dialog === 'label' && <LabelForm names={overview.label_names} close={() => setDialog(null)}/>}
    {dialog === 'cluster' && <Cluster overview={overview} close={() => setDialog(null)}/>}
  </>
}
