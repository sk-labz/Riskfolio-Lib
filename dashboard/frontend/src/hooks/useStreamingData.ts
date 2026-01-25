import { useState, useEffect, useRef, useCallback } from 'react';
import type { RiskSnapshot } from '../types';

interface UseStreamingDataResult {
  latestSnapshot: RiskSnapshot | null;
  history: RiskSnapshot[];
  isConnected: boolean;
  send: (message: string) => void;
}

export function useStreamingData(url: string): UseStreamingDataResult {
  const [latestSnapshot, setLatestSnapshot] = useState<RiskSnapshot | null>(null);
  const [history, setHistory] = useState<RiskSnapshot[]>([]);
  const [isConnected, setIsConnected] = useState(false);
  const wsRef = useRef<WebSocket | null>(null);

  useEffect(() => {
    let active = true;
    let reconnectTimer: number | null = null;

    function connect() {
      if (!active) return;
      const ws = new WebSocket(url);

      ws.onopen = () => {
        if (active) setIsConnected(true);
      };

      ws.onmessage = (event) => {
        if (!active) return;
        try {
          const snapshot: RiskSnapshot = JSON.parse(event.data);
          setLatestSnapshot(snapshot);
          setHistory((prev) => {
            // Deduplicate by observation_index to prevent chart errors
            if (prev.length > 0 && prev[prev.length - 1].observation_index >= snapshot.observation_index) {
              return prev;
            }
            return [...prev.slice(-500), snapshot];
          });
        } catch {
          // Ignore parse errors
        }
      };

      ws.onclose = () => {
        if (!active) return;
        setIsConnected(false);
        reconnectTimer = window.setTimeout(connect, 2000);
      };

      ws.onerror = () => {
        ws.close();
      };

      wsRef.current = ws;
    }

    connect();

    return () => {
      active = false;
      if (reconnectTimer) clearTimeout(reconnectTimer);
      if (wsRef.current) {
        wsRef.current.onclose = null; // prevent reconnect on cleanup close
        wsRef.current.close();
        wsRef.current = null;
      }
    };
  }, [url]);

  const send = useCallback((message: string) => {
    if (wsRef.current?.readyState === WebSocket.OPEN) {
      wsRef.current.send(message);
    }
  }, []);

  return { latestSnapshot, history, isConnected, send };
}
