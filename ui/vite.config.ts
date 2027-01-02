import { defineConfig } from 'vite'
import react from '@vitejs/plugin-react'
import { mkdtempSync, rmdirSync, symlinkSync, unlinkSync } from 'node:fs'
import { tmpdir } from 'node:os'
import { join } from 'node:path'

// Vite parses "#" and "?" in absolute module paths as URL delimiters.
function projectRoot() {
  if (!/[#?]/.test(__dirname)) return {}
  const directory = mkdtempSync(join(tmpdir(), 'mlops-vite-'))
  const root = join(directory, 'ui')
  symlinkSync(__dirname, root, 'junction')
  process.once('exit', () => {
    unlinkSync(root)
    rmdirSync(directory)
  })
  return { root, resolve: { preserveSymlinks: true } }
}

export default defineConfig({ ...projectRoot(), plugins: [react()] })
