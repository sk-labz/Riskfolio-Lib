import React, { useEffect, useState } from 'react';

interface Props {
  apiBase: string;
  selectedAssets: string[];
  onSelectionChange: (assets: string[]) => void;
}

export function AssetSelector({ apiBase, selectedAssets, onSelectionChange }: Props) {
  const [available, setAvailable] = useState<string[]>([]);
  const [loading, setLoading] = useState(true);
  const [fetchKey, setFetchKey] = useState(0);

  useEffect(() => {
    let active = true;

    async function fetchAssets(attempt: number) {
      if (!active) return;
      try {
        const res = await fetch(`${apiBase}/api/portfolio/assets`);
        if (res.ok) {
          const data = await res.json();
          if (active) {
            setAvailable(data.assets || []);
            setLoading(false);
          }
        } else if (active) {
          setLoading(false);
        }
      } catch {
        if (!active) return;
        if (attempt < 3) {
          await new Promise((r) => setTimeout(r, 1500));
          if (active) fetchAssets(attempt + 1);
        } else {
          setLoading(false);
        }
      }
    }

    setLoading(true);
    fetchAssets(1);
    return () => { active = false; };
  }, [apiBase, fetchKey]);

  const toggle = (asset: string) => {
    if (selectedAssets.includes(asset)) {
      if (selectedAssets.length <= 1) return; // keep at least one
      onSelectionChange(selectedAssets.filter((a) => a !== asset));
    } else {
      onSelectionChange([...selectedAssets, asset].sort());
    }
  };

  const selectAll = () => onSelectionChange([...available]);
  const clearAll = () => {
    if (available.length > 0) onSelectionChange([available[0]]);
  };

  if (loading) {
    return (
      <div style={{ color: '#888', fontSize: '12px', padding: '8px' }}>
        Loading assets...
      </div>
    );
  }

  return (
    <div>
      <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', marginBottom: '8px' }}>
        <span style={{ color: '#aaa', fontSize: '12px', fontWeight: 600 }}>
          Assets ({selectedAssets.length}/{available.length})
        </span>
        <div style={{ display: 'flex', gap: '6px' }}>
          <button onClick={() => setFetchKey((k) => k + 1)} style={chipBtnStyle} title="Refresh assets list">&#8635;</button>
          <button onClick={selectAll} style={chipBtnStyle}>All</button>
          <button onClick={clearAll} style={chipBtnStyle}>Min</button>
        </div>
      </div>
      <div style={{ display: 'flex', flexWrap: 'wrap', gap: '6px' }}>
        {available.map((asset) => {
          const selected = selectedAssets.includes(asset);
          return (
            <button
              key={asset}
              onClick={() => toggle(asset)}
              style={{
                backgroundColor: selected ? '#2d5a7a' : '#2a2a3e',
                color: selected ? '#e0e0e0' : '#888',
                border: selected ? '1px solid #4a8ab5' : '1px solid #444',
                borderRadius: '4px',
                padding: '4px 10px',
                fontSize: '12px',
                fontFamily: 'monospace',
                cursor: 'pointer',
                transition: 'all 0.15s',
              }}
            >
              {asset}
            </button>
          );
        })}
      </div>
    </div>
  );
}

const chipBtnStyle: React.CSSProperties = {
  backgroundColor: '#333',
  color: '#aaa',
  border: '1px solid #555',
  borderRadius: '3px',
  padding: '2px 8px',
  fontSize: '11px',
  cursor: 'pointer',
};
