import React, { useState, useCallback, useEffect } from 'react';

interface Props {
  assets: string[];
  weights: number[];
  onWeightsChange: (weights: number[]) => void;
}

export function WeightSliders({ assets, weights, onWeightsChange }: Props) {
  const [locked, setLocked] = useState<boolean[]>(() => assets.map(() => false));

  // Reset locks when assets change
  useEffect(() => {
    setLocked(assets.map(() => false));
  }, [assets.length]);

  const toggleLock = useCallback((index: number) => {
    setLocked((prev) => {
      const next = [...prev];
      next[index] = !next[index];
      return next;
    });
  }, []);

  const handleSliderChange = useCallback(
    (index: number, newPct: number) => {
      const newWeights = [...weights];
      const clampedPct = Math.max(0, Math.min(100, newPct));
      newWeights[index] = clampedPct;

      // Calculate how much we need to redistribute
      const lockedSum = newWeights.reduce(
        (s, w, i) => (i === index || locked[i] ? s + w : s),
        0
      );
      const remaining = 100 - lockedSum;
      const unlocked = newWeights
        .map((w, i) => (i !== index && !locked[i] ? i : -1))
        .filter((i) => i >= 0);

      if (unlocked.length > 0 && remaining >= 0) {
        // Proportional redistribution among unlocked
        const currentUnlockedSum = unlocked.reduce((s, i) => s + newWeights[i], 0);
        if (currentUnlockedSum > 0) {
          for (const i of unlocked) {
            newWeights[i] = (newWeights[i] / currentUnlockedSum) * remaining;
          }
        } else {
          // Equal distribution if all unlocked are at 0
          const share = remaining / unlocked.length;
          for (const i of unlocked) {
            newWeights[i] = share;
          }
        }
      } else if (unlocked.length === 0 && remaining < 0) {
        // All others locked and over 100% — clamp this slider
        newWeights[index] = Math.max(0, 100 - (lockedSum - clampedPct));
      }

      // Normalize to fractions (0-1)
      const total = newWeights.reduce((s, w) => s + w, 0);
      const normalized = total > 0
        ? newWeights.map((w) => w / total)
        : newWeights.map(() => 1 / newWeights.length);

      onWeightsChange(normalized);
    },
    [weights, locked, onWeightsChange]
  );

  const equalWeight = useCallback(() => {
    const eq = assets.map(() => 1 / assets.length);
    onWeightsChange(eq);
  }, [assets, onWeightsChange]);

  return (
    <div>
      <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', marginBottom: '8px' }}>
        <span style={{ color: '#aaa', fontSize: '12px', fontWeight: 600 }}>
          Portfolio Weights
        </span>
        <button onClick={equalWeight} style={eqBtnStyle}>
          Equal Weight
        </button>
      </div>
      <div style={{ display: 'flex', flexDirection: 'column', gap: '6px' }}>
        {assets.map((asset, i) => {
          const pct = (weights[i] ?? 0) * 100;
          return (
            <div key={asset} style={{ display: 'flex', alignItems: 'center', gap: '8px' }}>
              <button
                onClick={() => toggleLock(i)}
                title={locked[i] ? 'Unlock' : 'Lock'}
                style={{
                  background: 'none',
                  border: 'none',
                  cursor: 'pointer',
                  color: locked[i] ? '#ffa726' : '#555',
                  fontSize: '14px',
                  padding: '0 2px',
                  width: '18px',
                }}
              >
                {locked[i] ? '\u{1F512}' : '\u{1F513}'}
              </button>
              <span style={{ color: '#ccc', fontSize: '12px', fontFamily: 'monospace', width: '48px' }}>
                {asset}
              </span>
              <input
                type="range"
                min="0"
                max="100"
                step="0.5"
                value={pct}
                onChange={(e) => handleSliderChange(i, parseFloat(e.target.value))}
                style={{ flex: 1, accentColor: '#4a8ab5', height: '4px' }}
              />
              <span style={{ color: '#aaa', fontSize: '12px', fontFamily: 'monospace', width: '50px', textAlign: 'right' }}>
                {pct.toFixed(1)}%
              </span>
            </div>
          );
        })}
      </div>
      <div style={{ marginTop: '6px', color: '#666', fontSize: '11px', textAlign: 'right' }}>
        Total: {(weights.reduce((s, w) => s + w, 0) * 100).toFixed(1)}%
      </div>
    </div>
  );
}

const eqBtnStyle: React.CSSProperties = {
  backgroundColor: '#333',
  color: '#aaa',
  border: '1px solid #555',
  borderRadius: '3px',
  padding: '2px 8px',
  fontSize: '11px',
  cursor: 'pointer',
};
