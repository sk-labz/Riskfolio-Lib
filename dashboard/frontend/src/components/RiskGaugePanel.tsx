import React from 'react';

interface Props {
  risks: Record<string, number>;
  nav: number;
  drawdown: number;
  volatility: number;
  meanReturn: number;
  sharpeMAD: number | null;
  sharpeCVaR: number | null;
}

function riskColor(value: number, thresholds: [number, number]): string {
  if (value <= thresholds[0]) return '#4caf50';
  if (value <= thresholds[1]) return '#ff9800';
  return '#f44336';
}

function formatPct(value: number): string {
  return (value * 100).toFixed(4) + '%';
}

function formatNum(value: number, decimals = 6): string {
  return value.toFixed(decimals);
}

export function RiskGaugePanel({
  risks, nav, drawdown, volatility, meanReturn, sharpeMAD, sharpeCVaR
}: Props) {
  const gauges = [
    { label: 'MAD', value: risks.MAD, fmt: formatPct, thresholds: [0.005, 0.02] as [number, number] },
    { label: 'SemiDev', value: risks.MSV, fmt: formatPct, thresholds: [0.005, 0.02] as [number, number] },
    { label: 'VaR (5%)', value: risks.VaR, fmt: formatPct, thresholds: [0.02, 0.05] as [number, number] },
    { label: 'CVaR (5%)', value: risks.CVaR, fmt: formatPct, thresholds: [0.03, 0.08] as [number, number] },
    { label: 'MDD', value: risks.MDD, fmt: formatPct, thresholds: [0.05, 0.15] as [number, number] },
    { label: 'DaR (5%)', value: risks.DaR, fmt: formatPct, thresholds: [0.03, 0.10] as [number, number] },
    { label: 'CDaR (5%)', value: risks.CDaR_DD, fmt: formatPct, thresholds: [0.04, 0.12] as [number, number] },
  ];

  return (
    <div style={{ display: 'grid', gridTemplateColumns: 'repeat(auto-fill, minmax(140px, 1fr))', gap: '12px' }}>
      {gauges.map(({ label, value, fmt, thresholds }) => (
        <div key={label} style={{
          backgroundColor: '#1e1e2e',
          border: '1px solid #333',
          borderRadius: '8px',
          padding: '16px',
          textAlign: 'center',
        }}>
          <div style={{ color: '#888', fontSize: '12px', marginBottom: '8px' }}>
            {label}
          </div>
          <div style={{
            color: value !== undefined ? riskColor(value, thresholds) : '#888',
            fontSize: '20px',
            fontWeight: 'bold',
            fontFamily: 'monospace',
          }}>
            {value !== undefined ? fmt(value) : '--'}
          </div>
        </div>
      ))}

      <div style={{
        backgroundColor: '#1e1e2e',
        border: '1px solid #333',
        borderRadius: '8px',
        padding: '16px',
        textAlign: 'center',
      }}>
        <div style={{ color: '#888', fontSize: '12px', marginBottom: '4px' }}>NAV</div>
        <div style={{ color: '#64b5f6', fontSize: '18px', fontFamily: 'monospace' }}>
          {formatNum(nav, 4)}
        </div>
      </div>

      <div style={{
        backgroundColor: '#1e1e2e',
        border: '1px solid #333',
        borderRadius: '8px',
        padding: '16px',
        textAlign: 'center',
      }}>
        <div style={{ color: '#888', fontSize: '12px', marginBottom: '4px' }}>Drawdown</div>
        <div style={{ color: drawdown > 0.05 ? '#f44336' : '#ff9800', fontSize: '18px', fontFamily: 'monospace' }}>
          {formatPct(drawdown)}
        </div>
      </div>

      <div style={{
        backgroundColor: '#1e1e2e',
        border: '1px solid #333',
        borderRadius: '8px',
        padding: '16px',
        textAlign: 'center',
      }}>
        <div style={{ color: '#888', fontSize: '12px', marginBottom: '4px' }}>Volatility</div>
        <div style={{ color: '#ce93d8', fontSize: '18px', fontFamily: 'monospace' }}>
          {formatPct(volatility)}
        </div>
      </div>

      <div style={{
        backgroundColor: '#1e1e2e',
        border: '1px solid #333',
        borderRadius: '8px',
        padding: '16px',
        textAlign: 'center',
      }}>
        <div style={{ color: '#888', fontSize: '12px', marginBottom: '4px' }}>Sharpe (MAD)</div>
        <div style={{ color: '#81c784', fontSize: '18px', fontFamily: 'monospace' }}>
          {sharpeMAD !== null ? formatNum(sharpeMAD, 4) : '--'}
        </div>
      </div>

      <div style={{
        backgroundColor: '#1e1e2e',
        border: '1px solid #333',
        borderRadius: '8px',
        padding: '16px',
        textAlign: 'center',
      }}>
        <div style={{ color: '#888', fontSize: '12px', marginBottom: '4px' }}>Sharpe (CVaR)</div>
        <div style={{ color: '#81c784', fontSize: '18px', fontFamily: 'monospace' }}>
          {sharpeCVaR !== null ? formatNum(sharpeCVaR, 4) : '--'}
        </div>
      </div>
    </div>
  );
}
