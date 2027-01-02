import { useState } from 'react'
import { actionTitle, sourceName, useOperation, useQuery, useWorkspace, type Incident } from './workspace'
import { Icon, InlineError, LoadState, Modal, Restricted, Status, date, relative, text } from './ui'

function NewIncident({ close }: { close: () => void }) {
  const { api, navigate, refresh, role, overview } = useWorkspace()
  const { run, busy, error } = useOperation()
  const [title, setTitle] = useState('')
  const [description, setDescription] = useState('')
  const [touched, setTouched] = useState(false)
  const invalid = title.trim().length < 4
  return <Modal title="New incident" role={role} busy={!!busy} onClose={close}>
    <form className="stack" noValidate onSubmit={event => {
      event.preventDefault()
      setTouched(true)
      if (invalid) return
      void run('create', async () => {
        const incident = await api<Incident>('/incidents', 'POST', {
          title: title.trim(), source: 'manual', collect_evidence: overview?.pipeline_kind !== 'connected',
          evidence: description.trim() ? { description: description.trim() } : {},
        })
        navigate('/incidents/' + incident.id)
        refresh()
      })
    }}>
      <label>Title<input data-initial value={title} placeholder="Short summary of the issue" required maxLength={200}
        aria-invalid={touched && invalid} aria-describedby="title-error" onBlur={() => setTouched(true)}
        onChange={event => setTitle(event.target.value)}/></label>
      <div id="title-error" hidden={!touched || !invalid}><InlineError message={title.trim() ? 'Enter at least four characters' : 'Title is required'}/></div>
      <label>Source<input value="Manual" readOnly/></label>
      <label>Description<textarea rows={4} value={description} placeholder="What you observed, affected versions, or links to logs"
        onChange={event => setDescription(event.target.value)}/></label>
      <small>The system collects evidence after creation. The description is included in any diagnosis you request.</small>
      <InlineError message={error}/>
      <footer className="actions"><button type="button" className="plain" disabled={!!busy} onClick={close}>Cancel</button>
        <button className="primary" disabled={!!busy}>{busy ? 'Creating…' : 'Create incident'}</button></footer>
    </form>
  </Modal>
}

const columns = { status: 'Status', title: 'Title', source: 'Source', created_at: 'Opened', proposal: 'Proposed action', updated_at: 'Last update' }
type Column = keyof typeof columns

function sortValue(incident: Incident, column: Column) {
  if (column === 'proposal') return incident.proposal ? actionTitle(incident.proposal) : ''
  if (column === 'source') return sourceName(incident.source)
  return incident[column] || ''
}

export function Incidents() {
  const { api, revision, navigate } = useWorkspace()
  const { data, error } = useQuery<Incident[]>(api, '/incidents', revision)
  const [query, search] = useState('')
  const [status, filter] = useState('')
  const [source, choose] = useState('')
  const [sort, orderBy] = useState<{ column: Column; desc: boolean }>({ column: 'created_at', desc: true })
  const [creating, setCreating] = useState(false)
  if (!data) return <LoadState label="incidents" error={error}/>
  const sources = [...new Set(data.map(item => sourceName(item.source)))].sort()
  const statuses = ['', 'open', 'pending', 'executing', 'verifying', 'succeeded', 'failed', 'unknown']
  const options = [...new Set([...statuses, ...data.map(item => item.status)])]
  const filtered = data.filter(item => (!source || sourceName(item.source) === source) && (!status || item.status === status)
    && [item.title, item.source, sourceName(item.source), item.id].some(s => s.toLowerCase().includes(query.toLowerCase().trim())))
    .sort((a, b) => sortValue(a, sort.column).localeCompare(sortValue(b, sort.column), undefined, { numeric: true }) * (sort.desc ? -1 : 1))
  return <>
    <div className="page-heading row wrap"><h1>Incidents</h1><span className="count">{data.length}</span>
      <Restricted admin className="primary end" onClick={() => setCreating(true)}>New incident</Restricted>
    </div>
    <div className="spread wrap filters">
      <label className="search"><Icon name="search"/><input type="search" placeholder="Search title, source or ID" aria-label="Search incidents"
        value={query} onChange={event => search(event.target.value)}/></label>
      <label className="row muted">Source<select value={source} onChange={event => choose(event.target.value)}>
        <option value="">All sources</option>
        {sources.map(value => <option key={value}>{value}</option>)}
      </select></label>
    </div>
    <div className="row wrap tabs" role="group" aria-label="Filter by status">
      {options.map(value => <button key={value} aria-pressed={status === value} onClick={() => filter(value)}>
        {value === 'pending' ? 'Pending approval' : value ? text(value) : 'All'}</button>)}
    </div>
    {!filtered.length ? <section className="panel empty"><Icon name="incidents" size={24}/>
      {data.length ? <><h3>No incidents match these filters</h3>
        <button onClick={() => { search(''); filter(''); choose('') }}>Clear filters</button></>
        : <><h3>No incidents yet.</h3><p>Alerts and drift checks create them automatically.</p></>}
    </section> : <div className="table-wrap">
      <table className="data-table incidents-table">
        <thead><tr>{(Object.keys(columns) as Column[]).map(key => <th key={key}
          aria-sort={sort.column === key ? sort.desc ? 'descending' : 'ascending' : undefined}>
          <button className="plain" onClick={() => orderBy({ column: key, desc: sort.column === key ? !sort.desc : false })}>
            {columns[key]}<Icon name={sort.column === key ? 'arrow' : 'sort'} size={14}/></button>
        </th>)}<th aria-label="Open"/></tr></thead>
        <tbody>{filtered.map(item => <tr key={item.id} onClick={() => navigate('/incidents/' + item.id)}>
          <td><Status value={item.status}/></td>
          <td><button className="plain row-title">{item.title}</button></td>
          <td><span className="chip" title={item.source}>{sourceName(item.source)}</span></td>
          <td><time title={date(item.created_at)}>{relative(item.created_at)}</time></td>
          <td>{item.proposal ? actionTitle(item.proposal) : '—'}</td>
          <td><time title={date(item.updated_at)}>{relative(item.updated_at)}</time></td>
          <td><Icon name="chevron"/></td>
        </tr>)}</tbody>
      </table>
    </div>}
    <div className="table-foot spread wrap"><span>{filtered.length} of {data.length} incidents shown</span><small>Filters apply to the loaded rows.</small></div>
    {creating && <NewIncident close={() => setCreating(false)}/>}
  </>
}
