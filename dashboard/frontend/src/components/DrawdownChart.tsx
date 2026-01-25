import React, { useEffect, useRef, useState } from 'react';
import { createChart, ColorType } from 'lightweight-charts';
import type { IChartApi, ISeriesApi } from 'lightweight-charts';
import type { RiskSnapshot } from '../types';

interface Props {
  history: RiskSnapshot[];
}

export function DrawdownChart({ history }: Props) {
  const containerRef = useRef<HTMLDivElement>(null);
  const chartRef = useRef<IChartApi | null>(null);
  const navSeriesRef = useRef<ISeriesApi<'Line'> | null>(null);
  const ddSeriesRef = useRef<ISeriesApi<'Histogram'> | null>(null);
  const [error, setError] = useState<string | null>(null);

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
        height: 280,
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

      const navSeries = chart.addLineSeries({
        color: '#64b5f6',
        lineWidth: 2,
        priceScaleId: 'right',
        priceFormat: { type: 'price', precision: 4, minMove: 0.0001 },
      });

      const ddSeries = chart.addHistogramSeries({
        color: '#f4433680',
        priceScaleId: 'left',
        priceFormat: {
          type: 'custom',
          formatter: (price: number) => (price * 100).toFixed(2) + '%',
        },
      });

      chart.priceScale('left').applyOptions({
        scaleMargins: { top: 0.6, bottom: 0 },
      });

      chartRef.current = chart;
      navSeriesRef.current = navSeries;
      ddSeriesRef.current = ddSeries;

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
        navSeriesRef.current = null;
        ddSeriesRef.current = null;
      };
    } catch (err) {
      setError(String(err));
    }
  }, []);

  useEffect(() => {
    if (!navSeriesRef.current || !ddSeriesRef.current || history.length === 0) return;

    try {
      const seen = new Set<number>();
      const navData: Array<{ time: any; value: number }> = [];
      const ddData: Array<{ time: any; value: number; color: string }> = [];

      for (const s of history) {
        const t = Math.floor(new Date(s.timestamp).getTime() / 1000);
        if (seen.has(t)) continue;
        seen.add(t);
        navData.push({ time: t as any, value: s.nav });
        ddData.push({
          time: t as any,
          value: -s.drawdown,
          color: s.drawdown > 0.05 ? '#f44336' : s.drawdown > 0.02 ? '#ff9800' : '#4caf5080',
        });
      }

      navSeriesRef.current.setData(navData);
      ddSeriesRef.current.setData(ddData);
    } catch (err) {
      console.error('DrawdownChart data error:', err);
    }
  }, [history]);

  if (error) {
    return (
      <div style={{ backgroundColor: '#1e1e2e', border: '1px solid #333', borderRadius: '8px', padding: '16px', color: '#f44336', fontSize: '12px' }}>
        Drawdown chart error: {error}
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
        <span style={{ color: '#ccc', fontSize: '13px', fontWeight: 600 }}>
          NAV & Drawdown
        </span>
        {history.length > 0 && (
          <span style={{ color: '#888', fontSize: '12px', fontFamily: 'monospace' }}>
            NAV: {history[history.length - 1].nav.toFixed(4)} | DD:{' '}
            {(history[history.length - 1].drawdown * 100).toFixed(2)}%
          </span>
        )}
      </div>
      <div ref={containerRef} />
    </div>
  );
}
