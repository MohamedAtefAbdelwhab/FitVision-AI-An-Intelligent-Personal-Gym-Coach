// Purpose: catch render-time React errors and show a recoverable screen instead of a blank page.
import { Component, type ErrorInfo, type ReactNode } from 'react';

type State = { hasError: boolean };

export class ErrorBoundary extends Component<{ children: ReactNode }, State> {
  state: State = { hasError: false };
  static getDerivedStateFromError(): State { return { hasError: true }; }
  componentDidCatch(error: Error, info: ErrorInfo) { console.error('The application failed to render.', error, info.componentStack); }
  render() {
    if (this.state.hasError) return <main role="alert" className="mx-auto grid min-h-screen max-w-xl content-center gap-4 p-6 text-center text-white"><h1 className="text-2xl font-semibold">Something went wrong</h1><p className="text-muted">The page could not be displayed. Reload to try again.</p><button className="mx-auto min-h-11 rounded-lg bg-accent px-5 font-semibold" onClick={() => window.location.reload()}>Reload page</button></main>;
    return this.props.children;
  }
}
