import { defineConfig } from '@playwright/test'

export default defineConfig({
  testDir: './e2e',
  timeout: 900_000,
  use: { baseURL: process.env.UI_BASE_URL || 'http://localhost:5173', browserName: 'chromium', trace: 'retain-on-failure' },
})
