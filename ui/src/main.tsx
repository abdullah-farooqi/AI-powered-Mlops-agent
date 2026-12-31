import React from 'react'
import ReactDOM from 'react-dom/client'
import Keycloak from 'keycloak-js'
import App from './App'
import './style.css'

const keycloak = new Keycloak({
  url: import.meta.env.VITE_KEYCLOAK_URL || 'http://localhost:8081',
  realm: 'mlops',
  clientId: 'mlops-ui',
})

keycloak.init({ onLoad: 'login-required', pkceMethod: 'S256', checkLoginIframe: false })
  .then(() => ReactDOM.createRoot(document.getElementById('root')!).render(
    <React.StrictMode><App keycloak={keycloak} /></React.StrictMode>,
  ))
  .catch(() => ReactDOM.createRoot(document.getElementById('root')!).render(
    <p role="alert">Sign-in is unavailable. Contact the application administrator.</p>,
  ))
