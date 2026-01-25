export interface RiskSnapshot {
  timestamp: string;
  observation_index: number;
  risks: Record<string, number>;
  portfolio_volatility: number;
  portfolio_variance: number;
  mean_return: number;
  sharpe_MAD: number | null;
  sharpe_CVaR: number | null;
  nav: number;
  drawdown: number;
  weights: number[];
}

export interface PortfolioConfig {
  assets: string[];
  weights: number[];
  risk_measures: string[];
  cov_method: string;
  window_mode: string;
  window_size: number;
  alpha: number;
}

export interface PortfolioStatus {
  portfolio_id: string;
  assets: string[];
  is_streaming: boolean;
  total_observations: number;
  current_risks: Record<string, number>;
}
