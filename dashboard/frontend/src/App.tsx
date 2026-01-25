import React from 'react';
import { Dashboard } from './components/Dashboard';
import { useStreamingData } from './hooks/useStreamingData';

const WS_URL = `ws://${window.location.hostname}:8022/ws/stream`;

interface ErrorState {
  hasError: boolean;
  error: Error | null;
}

class ErrorBoundary extends React.Component<
  { children: React.ReactNode },
  ErrorState
> {
  constructor(props: { children: React.ReactNode }) {
    super(props);
    this.state = { hasError: false, error: null };
  }

  static getDerivedStateFromError(error: Error): ErrorState {
    return { hasError: true, error };
  }

  render() {
    if (this.state.hasError) {
      return (
        <div style={{ padding: '40px', color: '#f44336', fontFamily: 'monospace' }}>
          <h2 style={{ marginBottom: '12px' }}>Dashboard Error</h2>
          <pre style={{ whiteSpace: 'pre-wrap', color: '#ccc' }}>
            {this.state.error?.message}
          </pre>
          <button
            onClick={() => this.setState({ hasError: false, error: null })}
            style={{
              marginTop: '16px',
              padding: '8px 16px',
              backgroundColor: '#333',
              color: '#e0e0e0',
              border: '1px solid #555',
              borderRadius: '4px',
              cursor: 'pointer',
            }}
          >
            Retry
          </button>
        </div>
      );
    }
    return this.props.children;
  }
}

function AppInner() {
  const { latestSnapshot, history, isConnected, send } = useStreamingData(WS_URL);

  return (
    <Dashboard
      latestSnapshot={latestSnapshot}
      history={history}
      isConnected={isConnected}
      send={send}
    />
  );
}

export default function App() {
  return (
    <ErrorBoundary>
      <AppInner />
    </ErrorBoundary>
  );
}
