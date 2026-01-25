import React, { useEffect, useRef, useState } from 'react';
import { createChart, ColorType } from 'lightweight-charts';
import type { IChartApi, ISeriesApi } from 'lightweight-charts';
import type { RiskSnapshot } from '../types';

interface Props {
  history: RiskSnapshot[];
  measure: string;
  color: string;
  title: string;
  formatValue?: (v: number) => string;
}

function defaultFormat(v: number): string {
  return (v * 100).toFixed(4) + '%';
}

export function RiskTimeSeriesChart({
  history,
  measure,
  color,
  title,
  formatValue = defaultFormat,
}: Props) {
  const containerRef = useRef<HTMLDivElement>(null);
  const chartRef = useRef<IChartApi | null>(null);
  const seriesRef = useRef<ISeriesApi<'Line'> | null>(null);
  const [error, setError] = useState<string | null>(null);

  // Create chart once
  useEffect(() => {
    if (!containerRef.current) return;

    try {
      const chart = createChart(containerRef.current, {
        layout: {
          background: { type: ColorType.Solid, color: '#1e1e2e' },
          textColor: '#888',
        },
        grid: {
          vertLines: { color: '#2a2a3e' },
          horzLines: { color: '#2a2a3e' },
        },
        width: containerRef.current.clientWidth,
        height: 250,
        timeScale: {
          timeVisible: true,
          secondsVisible: false,
          borderColor: '#333',
        },
        rightPriceScale: {
          borderColor: '#333',
        },
        crosshair: {
          horzLine: { color: '#555' },
          vertLine: { color: '#555' },
        },
      });

      const series = chart.addLineSeries({
        color,
        lineWidth: 2,
        priceFormat: {
          type: 'custom',
          formatter: (price: number) => formatValue(price),
        },
      });

      chartRef.current = chart;
      seriesRef.current = series;

      const resizeObserver = new ResizeObserver((entries) => {
        for (const entry of entries) {
          if (chartRef.current) {
            chartRef.current.applyOptions({ width: entry.contentRect.width });
          }
        }
      });
      resizeObserver.observe(containerRef.current);

      return () => {
        resizeObserver.disconnect();
        chart.remove();
        chartRef.current = null;
        seriesRef.current = null;
      };
    } catch (err) {
      setError(String(err));
    }
  }, [color, formatValue]);

  // Update data when history changes
  useEffect(() => {
    if (!seriesRef.current || history.length === 0) return;

    try {
      const seen = new Set<number>();
      const data: Array<{ time: any; value: number }> = [];
      for (const s of history) {
        if (s.risks[measure] === undefined) continue;
        const t = Math.floor(new Date(s.timestamp).getTime() / 1000);
        if (seen.has(t)) continue;
        seen.add(t);
        data.push({ time: t as any, value: s.risks[measure] });
      }

      seriesRef.current.setData(data);
    } catch (err) {
      console.error(`Chart data error (${measure}):`, err);
    }
  }, [history, measure]);

  const latestValue =
    history.length > 0 && history[history.length - 1].risks[measure] !== undefined
      ? formatValue(history[history.length - 1].risks[measure])
      : '--';

  if (error) {
    return (
      <div style={{ backgroundColor: '#1e1e2e', border: '1px solid #333', borderRadius: '8px', padding: '16px', color: '#f44336', fontSize: '12px' }}>
        Chart error: {error}
      </div>
    );
  }

  return (
    <div
      style={{
        backgroundColor: '#1e1e2e',
        border: '1px solid #333',
        borderRadius: '8px',
        overflow: 'hidden',
      }}
    >
      <div
        style={{
          display: 'flex',
          justifyContent: 'space-between',
          alignItems: 'center',
          padding: '8px 12px',
          borderBottom: '1px solid #333',
        }}
      >
        <span style={{ color: '#ccc', fontSize: '13px', fontWeight: 600 }}>{title}</span>
        <span style={{ color, fontSize: '13px', fontFamily: 'monospace' }}>{latestValue}</span>
      </div>
      <div ref={containerRef} />
    </div>
  );
}
