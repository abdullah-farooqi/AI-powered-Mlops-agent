import React from 'react'
import ReactDOM from 'react-dom/client'
import Keycloak from 'keycloak-js'
import App from './App'
import { Icon } from './ui'
import '@fontsource-variable/space-grotesk'
import '@fontsource-variable/jetbrains-mono'
import './style.css'

const keycloak = new Keycloak({
  url: import.meta.env.VITE_KEYCLOAK_URL || 'http://localhost:8081',
  realm: 'mlops',
  clientId: 'mlops-ui',
})

const root = ReactDOM.createRoot(document.getElementById('root')!)
root.render(<main className="auth"><section className="empty panel" role="status">
  <Icon name="shield" size={24}/><h2>Redirecting to sign-in…</h2>
  <p>Your team’s identity provider handles sign-in.</p>
</section></main>)
keycloak.init({ onLoad: 'login-required', pkceMethod: 'S256', checkLoginIframe: false })
  .then(() => root.render(<React.StrictMode><App keycloak={keycloak} /></React.StrictMode>))
  .catch(() => root.render(<main className="auth"><section className="empty panel" role="alert">
    <Icon name="lock" size={24}/><h2>Sign-in unavailable</h2>
    <p>Check your connection or contact your administrator.</p>
    <button onClick={() => location.reload()}>Retry</button>
  </section></main>))
