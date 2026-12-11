import React from 'react'
import ReactDOM from 'react-dom/client'
// Import the active TypeScript application explicitly; App.jsx is an older prototype.
import App from './App.tsx'
import './index.css'

ReactDOM.createRoot(document.getElementById('root')!).render(
  <React.StrictMode>
    <App />
  </React.StrictMode>,
)
