"""
Configuration settings for the RL Trading System.
All parameters are centralized here for easy tuning.
"""

from dataclasses import dataclass, field
from typing import List


@dataclass
class TradingConfig:
    """Trading and risk management parameters."""
    initial_capital: float = 100_000.0  # Starting capital in INR
    commission_rate: float = 0.0003     # 0.03% per trade
    slippage_rate: float = 0.0005       # 0.05% slippage
    max_risk_per_trade: float = 0.02    # Max 2% capital risk per trade
    risk_reward_ratio: float = 2.0      # 1:2 risk to reward
    atr_stop_multiplier: float = 1.5    # Stop-loss at 1.5x ATR
    atr_target_multiplier: float = 3.0  # Take-profit at 3x ATR
    max_position_pct: float = 1.0       # Max position as % of capital


@dataclass
class RLConfig:
    """Reinforcement Learning hyperparameters."""
    learning_rate: float = 0.001
    gamma: float = 0.99                 # Discount factor
    epsilon_start: float = 1.0          # Initial exploration
    epsilon_end: float = 0.01           # Final exploration
    epsilon_decay: float = 0.9995       # Decay per step
    batch_size: int = 64
    replay_buffer_size: int = 10_000
    target_update_freq: int = 100       # Update target network every N steps
    tau: float = 0.005                  # Soft update parameter
    hidden_layers: List[int] = field(default_factory=lambda: [128, 64, 32])
    lookback_window: int = 20           # Number of bars to look back


@dataclass
class IndicatorConfig:
    """Technical indicator parameters."""
    sma_short: int = 20
    sma_long: int = 50
    rsi_period: int = 14
    macd_fast: int = 12
    macd_slow: int = 26
    macd_signal: int = 9
    atr_period: int = 14
    bb_period: int = 20
    bb_std: float = 2.0
    volume_sma_period: int = 20


@dataclass
class UIConfig:
    """User interface settings."""
    window_title: str = "🤖 RL Trading System - ADANITRANS"
    window_width: int = 1400
    window_height: int = 900
    chart_visible_bars: int = 100       # Number of bars visible at once
    default_speed: float = 2.0          # Bars per second
    min_speed: float = 0.5
    max_speed: float = 10.0
    theme: str = "dark"
    
    # Colors (dark theme)
    bg_color: str = "#1e1e2e"
    fg_color: str = "#cdd6f4"
    accent_color: str = "#89b4fa"
    bullish_color: str = "#a6e3a1"
    bearish_color: str = "#f38ba8"
    panel_bg: str = "#313244"
    
    # Trade signal colors
    long_color: str = "#3b82f6"         # Blue for Long entry & exit
    short_color: str = "#f97316"        # Orange for Short entry & exit


@dataclass
class Config:
    """Master configuration combining all settings."""
    trading: TradingConfig = field(default_factory=TradingConfig)
    rl: RLConfig = field(default_factory=RLConfig)
    indicators: IndicatorConfig = field(default_factory=IndicatorConfig)
    ui: UIConfig = field(default_factory=UIConfig)


# Global config instance
config = Config()
