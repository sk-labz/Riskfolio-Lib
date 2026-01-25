import React from 'react';

interface Props {
  isConnected: boolean;
  observationCount: number;
}

export function ConnectionStatus({ isConnected, observationCount }: Props) {
  return (
    <div style={{
      display: 'flex',
      alignItems: 'center',
      gap: '8px',
      padding: '4px 12px',
      borderRadius: '4px',
      backgroundColor: isConnected ? '#1a3a1a' : '#3a1a1a',
      border: `1px solid ${isConnected ? '#2d5a2d' : '#5a2d2d'}`,
      fontSize: '13px',
    }}>
      <span style={{
        width: '8px',
        height: '8px',
        borderRadius: '50%',
        backgroundColor: isConnected ? '#4caf50' : '#f44336',
        display: 'inline-block',
      }} />
      <span style={{ color: '#ccc' }}>
        {isConnected ? 'Connected' : 'Disconnected'}
      </span>
      <span style={{ color: '#888', marginLeft: '8px' }}>
        Obs: {observationCount}
      </span>
    </div>
  );
}
