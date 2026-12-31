import { expect, test } from '@playwright/test'
import { randomUUID } from 'node:crypto'

const control = process.env.CONTROL_BASE_URL || 'http://localhost:8002'
const inference = process.env.API_BASE_URL || 'http://localhost:8001'
const identity = process.env.KEYCLOAK_BASE_URL || 'http://localhost:8081'

async function status(request: { get: (url: string) => Promise<{ status: () => number }> }, url: string) {
  try { return (await request.get(url)).status() }
  catch { return 0 }
}

test('prediction, drift, diagnosis, exact approval, verification, and audit', async ({ page, request }) => {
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
  const role = await request.get(`${identity}/admin/realms/mlops/roles/admin`, { headers: adminHeaders })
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
  await expect(page.getByRole('heading', { name: 'Overview' })).toBeVisible()
  await expect.poll(() => accessToken.length).toBeGreaterThan(10)
  const headers = { Authorization: `Bearer ${accessToken}` }

  await page.getByRole('button', { name: 'Settings' }).click()
  await page.getByLabel('API key').fill('local-test-key')
  await page.getByRole('button', { name: 'Save or replace' }).click()
  await expect(page.getByRole('status')).toContainText('Key saved')
  await page.getByRole('button', { name: 'Test', exact: true }).click()
  await expect(page.getByRole('status')).toContainText('Provider connected')

  for (let i = 0; i < 30; i++) {
    const predicted = await request.post(`${inference}/predict`, {
      data: { features: [5.1 + (i % 3) / 10, 3.5, 1.4, 0.2] },
    })
    expect(predicted.ok()).toBeTruthy()
    const result = await predicted.json()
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
  await page.getByRole('button', { name: 'Incidents' }).click()
  await page.getByRole('button', { name: 'Input feature drift detected' }).first().click()
  await expect(page.getByText('This evidence is sent')).toBeVisible()
  await page.getByRole('button', { name: 'Collect evidence' }).click()
  await page.getByRole('button', { name: 'Ask assistant' }).click()
  await expect(page.getByText('Evidence reviewed.')).toBeVisible()
  await expect(page.getByText('airflow_trigger_dag')).toBeVisible()
  const detail = await (await request.get(`${control}/incidents/${incidentId}`, { headers })).json()
  await page.getByRole('button', { name: 'Approve exact action' }).click()
  await expect.poll(async () => (await (await request.get(`${control}/incidents/${incidentId}`, { headers })).json()).status)
    .toMatch(/verifying|succeeded/)
  const duplicate = await request.post(`${control}/incidents/${incidentId}/approve`, {
    headers, data: { action_digest: detail.proposal_digest },
  })
  expect(duplicate.status()).toBe(409)

  await expect.poll(async () => {
    const result = await request.post(`${control}/incidents/${incidentId}/verify`, { headers })
    const record = await result.json()
    return record.status
  }, { timeout: 600_000, intervals: [15_000] }).toBe('succeeded')
  await page.getByRole('button', { name: 'Audit' }).click()
  await expect(page.getByText('action approved').first()).toBeVisible()
  await expect(page.getByText('action verified').first()).toBeVisible()
  const audit = await (await request.get(`${control}/audit`, { headers })).json() as {
    incident_id: string; event: string
  }[]
  expect(audit.some(entry => entry.incident_id === incidentId && entry.event === 'action_approved')).toBeTruthy()
  expect(audit.some(entry => entry.incident_id === incidentId && entry.event === 'action_verified')).toBeTruthy()
})
