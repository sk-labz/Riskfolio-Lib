import React from 'react';

interface Props {
  weights: number[];
  assets: string[];
}

const COLORS = [
  '#42a5f5', '#66bb6a', '#ffa726', '#ef5350', '#ab47bc',
  '#26c6da', '#d4e157', '#ff7043', '#8d6e63', '#78909c',
];

export function PortfolioWeightsPanel({ weights, assets }: Props) {
  const maxWeight = Math.max(...weights.map(Math.abs), 0.01);

  return (
    <div
      style={{
        backgroundColor: '#1e1e2e',
        border: '1px solid #333',
        borderRadius: '8px',
        padding: '12px',
      }}
    >
      <div
        style={{
          color: '#ccc',
          fontSize: '13px',
          fontWeight: 600,
          marginBottom: '12px',
          borderBottom: '1px solid #333',
          paddingBottom: '8px',
        }}
      >
        Portfolio Weights
      </div>

      {/* Horizontal bar chart */}
      <div style={{ display: 'flex', flexDirection: 'column', gap: '6px' }}>
        {assets.map((asset, i) => {
          const w = weights[i] ?? 0;
          const pct = (w * 100).toFixed(2);
          const barWidth = Math.abs(w) / maxWeight * 100;
          const color = COLORS[i % COLORS.length];

          return (
            <div key={asset} style={{ display: 'flex', alignItems: 'center', gap: '8px' }}>
              <span
                style={{
                  color: '#aaa',
                  fontSize: '12px',
                  fontFamily: 'monospace',
                  minWidth: '50px',
                  textAlign: 'right',
                }}
              >
                {asset}
              </span>
              <div
                style={{
                  flex: 1,
                  height: '16px',
                  backgroundColor: '#2a2a3e',
                  borderRadius: '3px',
                  overflow: 'hidden',
                  position: 'relative',
                }}
              >
                <div
                  style={{
                    width: `${barWidth}%`,
                    height: '100%',
                    backgroundColor: color,
                    borderRadius: '3px',
                    opacity: 0.8,
                    transition: 'width 0.3s ease',
                  }}
                />
              </div>
              <span
                style={{
                  color: '#ccc',
                  fontSize: '12px',
                  fontFamily: 'monospace',
                  minWidth: '55px',
                  textAlign: 'right',
                }}
              >
                {pct}%
              </span>
            </div>
          );
        })}
      </div>

      {/* Summary */}
      <div
        style={{
          marginTop: '12px',
          paddingTop: '8px',
          borderTop: '1px solid #333',
          display: 'flex',
          justifyContent: 'space-between',
          color: '#888',
          fontSize: '11px',
          fontFamily: 'monospace',
        }}
      >
        <span>Assets: {assets.length}</span>
        <span>Sum: {(weights.reduce((s, w) => s + w, 0) * 100).toFixed(1)}%</span>
      </div>
    </div>
  );
}
