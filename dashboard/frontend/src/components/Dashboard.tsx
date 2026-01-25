import React, { useState, useCallback, useEffect, useRef } from 'react';
import type { RiskSnapshot, PortfolioConfig } from '../types';
import { RiskGaugePanel } from './RiskGaugePanel';
import { RiskTimeSeriesChart } from './RiskTimeSeriesChart';
import { DrawdownChart } from './DrawdownChart';
import { PortfolioWeightsPanel } from './PortfolioWeightsPanel';
import { ConnectionStatus } from './ConnectionStatus';
import { AssetSelector } from './AssetSelector';
import { WeightSliders } from './WeightSliders';

const API = `http://${window.location.hostname}:8022`;

interface Props {
  latestSnapshot: RiskSnapshot | null;
  history: RiskSnapshot[];
  isConnected: boolean;
  send: (message: string) => void;
}

// Default assets (subset of CSV); full list fetched via /api/portfolio/assets
const DEFAULT_ASSETS = ['AMZN', 'CMCSA', 'JPM', 'SPY', 'TGT'];
const ALL_RISK_MEASURES = ['MAD', 'MSV', 'VaR', 'CVaR', 'MDD', 'DaR', 'CDaR_DD'];

function formatPctLabel(v: number): string {
  return (v * 100).toFixed(4) + '%';
}

export function Dashboard({ latestSnapshot, history, isConnected, send }: Props) {
  const [configuring, setConfiguring] = useState(false);
  const [selectedAssets, setSelectedAssets] = useState<string[]>(DEFAULT_ASSETS);
  const [weights, setWeights] = useState<number[]>(DEFAULT_ASSETS.map(() => 1 / DEFAULT_ASSETS.length));
  const [configWindow, setConfigWindow] = useState('252');
  const [configMode, setConfigMode] = useState<'expanding' | 'rolling'>('expanding');
  const [isStreaming, setIsStreaming] = useState(false);
  const [isConfigured, setIsConfigured] = useState(false);
  const [statusMsg, setStatusMsg] = useState('');
  const [activeAssets, setActiveAssets] = useState<string[]>(DEFAULT_ASSETS);
  const autoConfigDone = useRef(false);

  // When selected assets change, reset weights to equal
  const handleAssetsChange = useCallback((assets: string[]) => {
    setSelectedAssets(assets);
    setWeights(assets.map(() => 1 / assets.length));
  }, []);

  // Auto-configure on mount with retry
  useEffect(() => {
    if (autoConfigDone.current) return;
    autoConfigDone.current = true;
    let cancelled = false;

    async function tryAutoConfigure(attempt: number) {
      if (cancelled) return;
      try {
        setStatusMsg(attempt > 1 ? `Connecting to backend (attempt ${attempt})...` : 'Auto-configuring portfolio...');
        const defaultWeights = DEFAULT_ASSETS.map(() => 1 / DEFAULT_ASSETS.length);
        const res = await fetch(`${API}/api/portfolio/configure`, {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({
            assets: DEFAULT_ASSETS,
            weights: defaultWeights,
            risk_measures: ALL_RISK_MEASURES,
            cov_method: 'hist',
            window_mode: 'expanding',
            window_size: 252,
            alpha: 0.05,
          }),
        });
        if (cancelled) return;
        if (res.ok) {
          setIsConfigured(true);
          setStatusMsg('Configured. Press Start to begin streaming.');
        } else {
          setStatusMsg('Auto-configure failed: ' + res.statusText);
        }
      } catch (err) {
        if (cancelled) return;
        if (attempt < 5) {
          await new Promise((r) => setTimeout(r, 1500));
          if (!cancelled) tryAutoConfigure(attempt + 1);
        } else {
          setStatusMsg('Backend not reachable. Start the backend on port 8022.');
        }
      }
    }

    tryAutoConfigure(1);
    return () => { cancelled = true; };
  }, []);

  const snap = latestSnapshot;

  const handleConfigure = useCallback(async () => {
    try {
      setStatusMsg('Configuring...');
      const res = await fetch(`${API}/api/portfolio/configure`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          assets: selectedAssets,
          weights: weights,
          risk_measures: ALL_RISK_MEASURES,
          cov_method: 'hist',
          window_mode: configMode,
          window_size: parseInt(configWindow, 10),
          alpha: 0.05,
        } as PortfolioConfig),
      });
      if (res.ok) {
        setIsConfigured(true);
        setActiveAssets([...selectedAssets]);
        setConfiguring(false);
        setStatusMsg('Configured. Press Start to begin streaming.');
      } else {
        const body = await res.json().catch(() => ({}));
        setStatusMsg('Configure failed: ' + (body.detail || res.statusText));
      }
    } catch (err) {
      setStatusMsg('Configure failed: backend not reachable');
    }
  }, [selectedAssets, weights, configWindow, configMode]);

  const handleStart = useCallback(async () => {
    try {
      setStatusMsg('Starting stream...');
      const res = await fetch(`${API}/api/portfolio/start`, { method: 'POST' });
      if (res.ok) {
        setIsStreaming(true);
        setStatusMsg('');
      } else {
        const body = await res.json().catch(() => ({}));
        setStatusMsg('Start failed: ' + (body.detail || res.statusText));
      }
    } catch (err) {
      setStatusMsg('Start failed: backend not reachable');
    }
  }, []);

  const handleStop = useCallback(async () => {
    try {
      await fetch(`${API}/api/portfolio/stop`, { method: 'POST' });
      setIsStreaming(false);
      setStatusMsg('Streaming stopped.');
    } catch (err) {
      setStatusMsg('Stop failed');
    }
  }, []);

  const handlePause = useCallback(async () => {
    try {
      await fetch(`${API}/api/portfolio/pause`, { method: 'POST' });
      setStatusMsg('Paused');
    } catch (err) {
      setStatusMsg('Pause failed');
    }
  }, []);

  const handleResume = useCallback(async () => {
    try {
      await fetch(`${API}/api/portfolio/resume`, { method: 'POST' });
      setStatusMsg('');
    } catch (err) {
      setStatusMsg('Resume failed');
    }
  }, []);

  const hasData = history.length > 0;

  return (
    <div style={{ padding: '16px', maxWidth: '1600px', margin: '0 auto' }}>
      {/* Header */}
      <div
        style={{
          display: 'flex',
          justifyContent: 'space-between',
          alignItems: 'center',
          marginBottom: '16px',
          borderBottom: '1px solid #333',
          paddingBottom: '12px',
        }}
      >
        <div>
          <h1 style={{ color: '#e0e0e0', fontSize: '20px', margin: 0, fontWeight: 600 }}>
            Streaming Risk Dashboard
          </h1>
          <span style={{ color: '#888', fontSize: '12px' }}>
            Riskfolio-Lib Real-Time Analytics
          </span>
        </div>

        <div style={{ display: 'flex', alignItems: 'center', gap: '12px' }}>
          <ConnectionStatus
            isConnected={isConnected}
            observationCount={snap?.observation_index ?? 0}
          />
          <button onClick={() => setConfiguring(!configuring)} style={btnStyle('#555')}>
            Configure
          </button>
          {!isStreaming ? (
            <button
              onClick={handleStart}
              disabled={!isConfigured}
              style={btnStyle(isConfigured ? '#2d7a2d' : '#3a3a3a')}
            >
              Start
            </button>
          ) : (
            <>
              <button onClick={handlePause} style={btnStyle('#7a7a2d')}>
                Pause
              </button>
              <button onClick={handleResume} style={btnStyle('#2d5a7a')}>
                Resume
              </button>
              <button onClick={handleStop} style={btnStyle('#7a2d2d')}>
                Stop
              </button>
            </>
          )}
        </div>
      </div>

      {/* Status Message */}
      {statusMsg && (
        <div
          style={{
            backgroundColor: '#1e1e2e',
            border: '1px solid #444',
            borderRadius: '6px',
            padding: '10px 14px',
            marginBottom: '14px',
            color: '#aaa',
            fontSize: '13px',
          }}
        >
          {statusMsg}
        </div>
      )}

      {/* Config Panel */}
      {configuring && (
        <div
          style={{
            backgroundColor: '#1e1e2e',
            border: '1px solid #333',
            borderRadius: '8px',
            padding: '16px',
            marginBottom: '16px',
          }}
        >
          <div style={{ display: 'grid', gridTemplateColumns: '1fr 1fr', gap: '16px', marginBottom: '14px' }}>
            {/* Left: Asset Selector */}
            <div>
              <AssetSelector
                apiBase={API}
                selectedAssets={selectedAssets}
                onSelectionChange={handleAssetsChange}
              />
            </div>
            {/* Right: Weight Sliders */}
            <div>
              <WeightSliders
                assets={selectedAssets}
                weights={weights}
                onWeightsChange={setWeights}
              />
            </div>
          </div>
          <div style={{ display: 'grid', gridTemplateColumns: '1fr 1fr auto', gap: '12px', alignItems: 'end' }}>
            <label style={labelStyle}>
              Window Size
              <input
                value={configWindow}
                onChange={(e) => setConfigWindow(e.target.value)}
                type="number"
                style={inputStyle}
              />
            </label>
            <label style={labelStyle}>
              Window Mode
              <select
                value={configMode}
                onChange={(e) => setConfigMode(e.target.value as 'expanding' | 'rolling')}
                style={inputStyle}
              >
                <option value="expanding">Expanding</option>
                <option value="rolling">Rolling</option>
              </select>
            </label>
            <button onClick={handleConfigure} style={btnStyle('#2d5a7a')}>
              Apply Configuration
            </button>
          </div>
        </div>
      )}

      {/* Portfolio Bar */}
      {isConfigured && (
        <div
          style={{
            display: 'flex',
            alignItems: 'center',
            gap: '8px',
            marginBottom: '14px',
            padding: '10px 14px',
            backgroundColor: '#1e1e2e',
            border: '1px solid #333',
            borderRadius: '8px',
            flexWrap: 'wrap',
          }}
        >
          <span style={{ color: '#888', fontSize: '12px', marginRight: '4px' }}>Portfolio:</span>
          {activeAssets.map((asset, i) => {
            const w = snap?.weights?.[i];
            return (
              <span
                key={asset}
                style={{
                  backgroundColor: '#2d5a7a',
                  color: '#e0e0e0',
                  borderRadius: '4px',
                  padding: '3px 10px',
                  fontSize: '12px',
                  fontFamily: 'monospace',
                  display: 'inline-flex',
                  gap: '6px',
                  alignItems: 'center',
                }}
              >
                <strong>{asset}</strong>
                <span style={{ color: '#aaa' }}>
                  {w !== undefined ? (w * 100).toFixed(1) + '%' : ''}
                </span>
              </span>
            );
          })}
          {snap && (
            <span style={{ marginLeft: 'auto', color: '#888', fontSize: '12px', fontFamily: 'monospace' }}>
              {snap.timestamp.split('T')[0] ?? ''}
            </span>
          )}
        </div>
      )}

      {/* Risk Gauges Row */}
      {snap && (
        <div style={{ marginBottom: '16px' }}>
          <RiskGaugePanel
            risks={snap.risks}
            nav={snap.nav}
            drawdown={snap.drawdown}
            volatility={snap.portfolio_volatility}
            meanReturn={snap.mean_return}
            sharpeMAD={snap.sharpe_MAD}
            sharpeCVaR={snap.sharpe_CVaR}
          />
        </div>
      )}

      {/* Charts Grid — only render when data exists to avoid blank charts */}
      {hasData && (
        <>
          <div
            style={{
              display: 'grid',
              gridTemplateColumns: 'repeat(3, 1fr)',
              gap: '12px',
              marginBottom: '16px',
            }}
          >
            <RiskTimeSeriesChart
              history={history}
              measure="MAD"
              color="#42a5f5"
              title="MAD"
              formatValue={formatPctLabel}
            />
            <RiskTimeSeriesChart
              history={history}
              measure="MSV"
              color="#66bb6a"
              title="Semi-Deviation"
              formatValue={formatPctLabel}
            />
            <RiskTimeSeriesChart
              history={history}
              measure="VaR"
              color="#ffa726"
              title="VaR (5%)"
              formatValue={formatPctLabel}
            />
            <RiskTimeSeriesChart
              history={history}
              measure="CVaR"
              color="#ef5350"
              title="CVaR (5%)"
              formatValue={formatPctLabel}
            />
            <RiskTimeSeriesChart
              history={history}
              measure="DaR"
              color="#ab47bc"
              title="DaR (5%)"
              formatValue={formatPctLabel}
            />
            <RiskTimeSeriesChart
              history={history}
              measure="CDaR_DD"
              color="#e91e63"
              title="CDaR (5%)"
              formatValue={formatPctLabel}
            />
          </div>

          {/* Bottom row: Drawdown + Weights */}
          <div
            style={{
              display: 'grid',
              gridTemplateColumns: '2fr 1fr',
              gap: '12px',
            }}
          >
            <DrawdownChart history={history} />
            {snap && (
              <PortfolioWeightsPanel weights={snap.weights} assets={activeAssets} />
            )}
          </div>
        </>
      )}

      {/* Empty state */}
      {!hasData && (
        <div
          style={{
            textAlign: 'center',
            padding: '80px 20px',
            color: '#666',
          }}
        >
          <div style={{ fontSize: '48px', marginBottom: '16px', opacity: 0.3 }}>
            &#9776;
          </div>
          <div style={{ fontSize: '18px', marginBottom: '8px', color: '#999' }}>
            No data yet
          </div>
          <div style={{ fontSize: '13px', lineHeight: '1.6' }}>
            Portfolio auto-configured with {DEFAULT_ASSETS.join(', ')}.<br />
            Click <strong style={{ color: '#4caf50' }}>Start</strong> to begin streaming risk analytics.
          </div>
        </div>
      )}
    </div>
  );
}

const btnStyle = (bg: string): React.CSSProperties => ({
  backgroundColor: bg,
  color: '#e0e0e0',
  border: 'none',
  borderRadius: '4px',
  padding: '6px 14px',
  fontSize: '13px',
  cursor: 'pointer',
});

const labelStyle: React.CSSProperties = {
  color: '#aaa',
  fontSize: '12px',
  display: 'flex',
  flexDirection: 'column',
  gap: '4px',
};

const inputStyle: React.CSSProperties = {
  backgroundColor: '#2a2a3e',
  border: '1px solid #444',
  borderRadius: '4px',
  color: '#e0e0e0',
  padding: '6px 10px',
  fontSize: '13px',
  fontFamily: 'monospace',
};
