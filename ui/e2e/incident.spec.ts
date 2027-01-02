import { expect, test, type APIRequestContext, type Page } from '@playwright/test'
import { randomUUID } from 'node:crypto'

const control = process.env.CONTROL_BASE_URL || 'http://localhost:8002'
const inference = process.env.API_BASE_URL || 'http://localhost:8001'
const identity = process.env.KEYCLOAK_BASE_URL || 'http://localhost:8081'

async function status(request: { get: (url: string) => Promise<{ status: () => number }> }, url: string) {
  try { return (await request.get(url)).status() }
  catch { return 0 }
}

async function signIn(page: Page, request: APIRequestContext, permission: 'admin' | 'viewer' | 'operator') {
  await expect.poll(() => status(request, `${identity}/realms/mlops/.well-known/openid-configuration`),
    { timeout: 180_000, intervals: [5_000] }).toBe(200)
  await expect.poll(() => status(request, `${control}/health`),
    { timeout: 180_000, intervals: [5_000] }).toBe(200)
  await expect.poll(() => status(request, `${inference}/ready`),
    { timeout: 180_000, intervals: [5_000] }).toBe(200)
  const username = `e2e-${randomUUID().slice(0, 8)}`
  const password = `Test-${randomUUID()}!`
  const admin = await request.post(`${identity}/realms/master/protocol/openid-connect/token`, {
    form: { client_id: 'admin-cli', grant_type: 'password',
      username: process.env.KEYCLOAK_ADMIN_USER!, password: process.env.KEYCLOAK_ADMIN_PASSWORD! },
  })
  expect(admin.ok()).toBeTruthy()
  const adminToken = (await admin.json()).access_token as string
  const adminHeaders = { Authorization: `Bearer ${adminToken}` }
  const created = await request.post(`${identity}/admin/realms/mlops/users`, {
    headers: adminHeaders,
    data: { username, email: `${username}@example.test`, emailVerified: true,
      firstName: 'End', lastName: 'Toend', enabled: true,
      credentials: [{ type: 'password', value: password, temporary: false }] },
  })
  expect(created.status()).toBe(201)
  const userId = created.headers().location.split('/').pop()
  const role = await request.get(`${identity}/admin/realms/mlops/roles/${permission}`, { headers: adminHeaders })
  expect(role.ok()).toBeTruthy()
  const assigned = await request.post(`${identity}/admin/realms/mlops/users/${userId}/role-mappings/realm`, {
    headers: adminHeaders, data: [await role.json()],
  })
  expect(assigned.ok()).toBeTruthy()

  let accessToken = ''
  page.on('request', req => {
    if (req.url().endsWith('/overview')) accessToken = req.headers().authorization?.replace('Bearer ', '') || ''
  })
  await page.goto('/')
  await page.locator('#username').fill(username)
  await page.locator('#password').fill(password)
  await page.locator('#kc-login').click()
  await expect(page.getByRole('heading', { name: 'Overview' })).toBeVisible({ timeout: 45_000 })
  await expect.poll(() => accessToken.length).toBeGreaterThan(10)
  return { Authorization: `Bearer ${accessToken}` }
}

async function saveKey(page: Page) {
  await page.getByRole('button', { name: 'Settings' }).click()
  const row = page.locator('.key-row').filter({ hasText: 'OpenAI' })
  await row.getByRole('button', { name: 'Add key' }).click()
  await row.getByLabel('OpenAI API key').fill('local-test-key')
  await row.getByRole('button', { name: 'Save key' }).click()
  await expect(row.getByText('Saved', { exact: true })).toBeVisible()
  await row.getByRole('button', { name: 'Test', exact: true }).click()
  await expect(row.getByText('Key works')).toBeVisible({ timeout: 30_000 })
}

test('prediction, drift, diagnosis, exact approval, verification, and audit', async ({ page, request }) => {
  const headers = await signIn(page, request, 'admin')
  await saveKey(page)
  await page.getByRole('button', { name: 'Overview', exact: true }).click()

  for (let i = 0; i < 30; i++) {
    const predicted = await request.post(`${inference}/predict`, {
      data: { features: [-200 - i, 100 + i, "web"] },
    })
    expect(predicted.ok()).toBeTruthy()
    const result = await predicted.json()
    if (i === 0) {
      for (const duplicate of [false, true]) {
        await page.getByRole('button', { name: 'Submit a label' }).click()
        await page.getByLabel('Prediction ID').fill(result.prediction_id)
        await page.getByRole('radio').nth(result.prediction).check()
        await page.getByRole('button', { name: 'Submit label' }).click()
        if (duplicate) {
          await expect(page.getByText('This prediction already has a label.')).toBeVisible()
          await page.keyboard.press('Escape')
        } else {
          await expect(page.getByText('Label submitted for prediction ' + result.prediction_id)).toBeVisible()
        }
      }
      continue
    }
    const labeled = await request.post(`${control}/labels/${result.prediction_id}`, {
      headers, data: { label: result.prediction },
    })
    expect(labeled.ok()).toBeTruthy()
  }
  await expect.poll(async () => {
    const response = await request.get(`${control}/overview`, { headers })
    return (await response.json()).labeled_quality.status
  }).toBe('measured')

  await expect.poll(async () => {
    const response = await request.get(`${control}/incidents`, { headers })
    const incidents = await response.json() as { id: string; source: string }[]
    return incidents.find(incident => incident.source === 'drift')?.id || ''
  }, { timeout: 180_000, intervals: [10_000] }).not.toBe('')
  const incidents = await (await request.get(`${control}/incidents`, { headers })).json() as {
    id: string; source: string; status: string; evidence: Record<string, unknown>
  }[]
  const openDrift = incidents.find(incident => incident.source === 'drift' && incident.status === 'open')
  const incidentId = openDrift?.id || (await (await request.post(`${control}/incidents`, {
    headers, data: { title: 'Input feature drift detected', source: 'drift',
      evidence: incidents.find(incident => incident.source === 'drift')!.evidence },
  })).json()).id as string
  await page.getByRole('button', { name: 'Incidents', exact: true }).click()
  await page.getByLabel('Search incidents').fill(incidentId)
  await page.getByRole('button', { name: 'Input feature drift detected' }).click()
  await expect(page.getByText('This evidence is sent')).toBeVisible()
  await page.getByRole('button', { name: /^(Collect|Refresh) evidence$/ }).click()
  await page.getByRole('button', { name: 'Run diagnosis' }).click({ timeout: 45_000 })
  await expect(page.getByText('Evidence reviewed.')).toBeVisible({ timeout: 30_000 })
  await expect(page.getByText('airflow_trigger_dag')).toBeVisible()
  const detail = await (await request.get(`${control}/incidents/${incidentId}`, { headers })).json()
  await page.getByRole('button', { name: 'Approve action' }).click()
  const dialog = page.getByRole('dialog')
  await expect(dialog.getByText(detail.proposal_digest)).toBeVisible()
  await expect(dialog.getByRole('button', { name: 'Approve and run' })).toBeDisabled()
  await dialog.getByRole('checkbox').check()
  await dialog.getByRole('button', { name: 'Approve and run' }).click()
  await expect.poll(async () => (await (await request.get(`${control}/incidents/${incidentId}`, { headers })).json()).status)
    .toMatch(/verifying|succeeded/)
  const duplicate = await request.post(`${control}/incidents/${incidentId}/approve`, {
    headers, data: { action_digest: detail.proposal_digest },
  })
  expect(duplicate.status()).toBe(409)

  await expect.poll(async () => {
    const check = page.getByRole('button', { name: 'Check again' })
    if (await check.isVisible()) await check.click()
    return (await (await request.get(`${control}/incidents/${incidentId}`, { headers })).json()).status
  }, { timeout: 600_000, intervals: [15_000] }).toBe('succeeded')
  await expect(page.getByRole('region', { name: 'Verification' })).toContainText('Verified')
  await page.getByRole('button', { name: 'View audit trail' }).click()
  const approval = page.getByRole('row').filter({ hasText: 'Approved' })
  await approval.getByRole('button', { name: 'Show event details' }).click()
  await expect(page.locator('pre')).toContainText(detail.proposal_digest)
  await expect(page.getByRole('table').getByText('Verified', { exact: true })).toBeVisible()
  const audit = await (await request.get(`${control}/audit`, { headers })).json() as {
    incident_id: string; event: string
  }[]
  expect(audit.some(entry => entry.incident_id === incidentId && entry.event === 'action_approved')).toBeTruthy()
  expect(audit.some(entry => entry.incident_id === incidentId && entry.event === 'action_verified')).toBeTruthy()
  await page.getByRole('button', { name: 'Overview', exact: true }).click()
  await page.getByRole('button', { name: 'Refresh workspace' }).click()
  await page.getByRole('button', { name: 'View drift report' }).click()
  await expect(page.getByRole('table').getByRole('row')).toHaveCount(4, { timeout: 30_000 })
  const download = page.waitForEvent('download')
  await page.getByRole('link', { name: 'Download' }).click()
  expect((await download).suggestedFilename()).toMatch(/\.html$/)
})

test('manual incident, scoped proposal, viewer restrictions and cancellation', async ({ page, request, browser }) => {
  const headers = await signIn(page, request, 'admin')
  await saveKey(page)
  await page.getByRole('button', { name: 'Incidents', exact: true }).click()
  await page.getByRole('button', { name: 'New incident' }).click()
  const modal = page.getByRole('dialog')
  await modal.getByRole('button', { name: 'Create incident' }).click()
  await expect(modal.getByText('Title is required')).toBeVisible()
  const title = 'Inspect serving capacity ' + randomUUID().slice(0, 8)
  await modal.getByLabel('Title').fill(title)
  await modal.getByLabel('Description').fill('Check the serving deployment before scaling.')
  await modal.getByRole('button', { name: 'Create incident' }).click()
  await expect(page.getByRole('heading', { name: title })).toBeVisible({ timeout: 45_000 })
  await expect(page.getByText('Check the serving deployment before scaling.', { exact: true })).toBeVisible()
  await page.getByRole('button', { name: 'Run diagnosis' }).click()
  await page.getByLabel('Allowed action').selectOption('k8s_scale', { timeout: 30_000 })
  const replicas = page.getByRole('spinbutton')
  await replicas.fill('0')
  await expect(page.getByRole('button', { name: 'Save proposal' })).toBeDisabled()
  await replicas.fill('3')
  await page.getByRole('button', { name: 'Save proposal' }).click()
  await expect(page.getByRole('button', { name: 'Review and approve' })).toBeVisible()
  const path = new URL(page.url()).pathname
  const record = await (await request.get(control + path, { headers })).json()
  expect(record.proposal.replicas).toBe(3)

  const viewer = await browser.newPage({ baseURL: new URL(page.url()).origin, viewport: { width: 390, height: 844 } })
  try {
    const viewerHeaders = await signIn(viewer, request, 'viewer')
    await expect(viewer.getByRole('button', { name: 'Submit a label' })).toBeDisabled()
    await viewer.getByRole('button', { name: 'Incidents', exact: true }).click()
    await expect(viewer.getByRole('button', { name: 'New incident' })).toBeDisabled()
    await viewer.goto(path)
    await expect(viewer.getByRole('button', { name: 'Review and approve' })).toBeDisabled({ timeout: 15_000 })
    await expect(viewer.getByRole('button', { name: 'Cancel proposal' })).toBeDisabled()
    expect(await viewer.evaluate(() => document.documentElement.scrollWidth <= innerWidth)).toBe(true)
    for (const operation of ['approve', 'cancel']) {
      const denied = await request.post(control + path + '/' + operation, {
        headers: viewerHeaders, data: { action_digest: record.proposal_digest },
      })
      expect(denied.status()).toBe(403)
    }
  } finally {
    await viewer.close()
  }
  await page.getByRole('button', { name: 'Cancel proposal' }).click()
  await modal.getByRole('button', { name: 'Cancel proposal' }).click()
  await expect(page.getByText('The proposal was cancelled before execution.')).toBeVisible()
  const rejected = await request.post(control + path + '/approve', {
    headers, data: { action_digest: record.proposal_digest },
  })
  expect(rejected.status()).toBe(409)
  await page.getByRole('button', { name: 'Settings', exact: true }).click()
  await page.getByRole('button', { name: 'Delete', exact: true }).click()
  await modal.getByRole('button', { name: 'Delete key' }).click()
  await expect(page.getByText('OpenAI key deleted')).toBeVisible()
  expect((await (await request.get(control + '/provider-keys', { headers })).json()).saved_providers).toEqual([])
})

test('connected pipeline registration, isolation, rerun claim and linked verification', async ({ page, request }) => {
  const headers = await signIn(page, request, 'admin')
  const id = 'external-' + randomUUID().slice(0, 8)
  const registered = await request.post(`${control}/pipelines/connected`, {
    headers, data: { id, name: 'External quality ' + id, task: 'custom',
      rule: { metric: 'loss', operator: 'gt', threshold: 0.5 }, allow_rerun: true },
  })
  expect(registered.status()).toBe(200)
  const token = (await registered.json()).connector_token as string
  const connector = { 'X-Connector-Token': token }
  const event = { event_id: randomUUID(), run_id: 'source-' + id, state: 'success', metrics: { loss: 0.9 } }
  const ingested = await request.post(`${control}/connectors/${id}/events`, { headers: connector, data: event })
  expect((await ingested.json()).accepted).toBe(true)
  const duplicate = await request.post(`${control}/connectors/${id}/events`, { headers: connector, data: event })
  expect((await duplicate.json()).duplicate).toBe(true)
  expect((await request.post(`${control}/connectors/${id}/reruns/claim`)).status()).toBe(401)
  const incidents = await (await request.get(`${control}/incidents?pipeline=${id}`, { headers })).json() as { id: string }[]
  expect(incidents).toHaveLength(1)
  const incidentId = incidents[0].id
  expect((await request.get(`${control}/incidents/${incidentId}`, { headers })).status()).toBe(404)

  await page.getByRole('button', { name: 'Refresh workspace' }).click()
  await expect(page.getByRole('option', { name: 'External quality ' + id })).toBeAttached({ timeout: 15_000 })
  await page.getByLabel('Pipeline', { exact: true }).selectOption(id, { timeout: 15_000 })
  await expect(page.getByRole('paragraph').filter({ hasText: 'External quality ' + id })).toBeVisible()
  await saveKey(page)
  await page.getByRole('button', { name: 'Incidents', exact: true }).click()
  await page.getByLabel('Search incidents').fill(incidentId)
  await page.getByRole('button', { name: 'Pipeline metric threshold breached' }).click()
  await page.getByRole('button', { name: 'Run diagnosis' }).click()
  await expect(page.getByText('Evidence reviewed.')).toBeVisible({ timeout: 30_000 })
  await page.getByLabel('Allowed action').selectOption('connected_rerun')
  await page.getByRole('button', { name: 'Save proposal' }).click()
  await expect(page.getByRole('button', { name: 'Review and approve' })).toBeVisible()
  const path = `${control}/incidents/${incidentId}?pipeline=${id}`
  const proposed = await (await request.get(path, { headers })).json()
  expect(proposed.proposal.source_run_id).toBe(event.run_id)
  await page.getByRole('button', { name: 'Review and approve' }).click()
  await page.getByRole('dialog').getByRole('checkbox').check()
  await page.getByRole('dialog').getByRole('button', { name: 'Approve and run' }).click()
  await expect.poll(async () => (await (await request.get(path, { headers })).json()).status).toBe('verifying')
  expect((await request.post(`${control}/incidents/${incidentId}/approve?pipeline=${id}`, {
    headers, data: { action_digest: proposed.proposal_digest },
  })).status()).toBe(409)
  const claimed = await (await request.post(`${control}/connectors/${id}/reruns/claim`, { headers: connector })).json()
  expect(claimed.job).toEqual({ incident_id: incidentId, source_run_id: event.run_id })
  const claimedAgain = await (await request.post(`${control}/connectors/${id}/reruns/claim`, { headers: connector })).json()
  expect(claimedAgain.job).toBeNull()
  const runId = 'rerun-' + id
  const linked = await request.post(`${control}/connectors/${id}/events`, {
    headers: connector, data: { event_id: randomUUID(), run_id: runId, source_run_id: event.run_id,
      state: 'success', metrics: { loss: 0.1 } },
  })
  expect(linked.ok()).toBeTruthy()
  const completed = await request.post(`${control}/connectors/${id}/reruns/${incidentId}/result`, {
    headers: connector, data: { run_id: runId },
  })
  expect(completed.ok()).toBeTruthy()
  await expect(page.getByRole('region', { name: 'Verification' })).toContainText('Verified', { timeout: 15_000 })
  const audit = await (await request.get(`${control}/audit?pipeline=${id}`, { headers })).json() as { event: string }[]
  expect(audit.some(entry => entry.event === 'action_verified')).toBeTruthy()
})
