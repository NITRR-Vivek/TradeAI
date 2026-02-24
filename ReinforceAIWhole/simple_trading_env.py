"""
Simplified Trading Environment for headless training.
Uses only RSI + EMA indicators with ATR-based SL/TP.
"""

import gymnasium as gym
from gymnasium import spaces
import numpy as np
import pandas as pd
from typing import Tuple, Dict, Optional
from enum import IntEnum
from dataclasses import dataclass


class Action(IntEnum):
    """Trading actions with ATR-based SL/TP levels."""
    HOLD = 0
    BUY_TIGHT = 1    # SL: 1.0×ATR, TP: 1.5×ATR
    BUY_NORMAL = 2   # SL: 1.5×ATR, TP: 3.0×ATR  
    BUY_WIDE = 3     # SL: 2.0×ATR, TP: 4.0×ATR
    SELL_TIGHT = 4   # Close position (tight)
    SELL_NORMAL = 5  # Close position (normal)
    SELL_WIDE = 6    # Close position (wide)


# ATR multipliers for each risk level
RISK_LEVELS = {
    'TIGHT': {'sl_mult': 1.0, 'tp_mult': 1.5},
    'NORMAL': {'sl_mult': 1.5, 'tp_mult': 3.0},
    'WIDE': {'sl_mult': 2.0, 'tp_mult': 4.0},
}


@dataclass
class TradeResult:
    """Result of a completed trade."""
    entry_price: float
    exit_price: float
    shares: int
    pnl: float
    pnl_pct: float
    reason: str  # 'stop_loss', 'take_profit', 'signal'
    bars_held: int


class SimpleIndicators:
    """Calculate RSI and EMA indicators only."""
    
    @staticmethod
    def calculate(df: pd.DataFrame) -> pd.DataFrame:
        """
        Calculate RSI, EMA, and ATR indicators.
        
        Args:
            df: DataFrame with OHLCV columns.
            
        Returns:
            DataFrame with added indicator columns.
        """
        df = df.copy()
        
        # EMA (fast and slow)
        df['ema_fast'] = df['close'].ewm(span=9, adjust=False).mean()
        df['ema_slow'] = df['close'].ewm(span=21, adjust=False).mean()
        
        # RSI (14-period)
        delta = df['close'].diff()
        gain = delta.where(delta > 0, 0).rolling(window=14).mean()
        loss = (-delta.where(delta < 0, 0)).rolling(window=14).mean()
        rs = gain / (loss + 1e-10)
        df['rsi'] = 100 - (100 / (1 + rs))
        
        # ATR (14-period)
        high_low = df['high'] - df['low']
        high_close = abs(df['high'] - df['close'].shift())
        low_close = abs(df['low'] - df['close'].shift())
        true_range = pd.concat([high_low, high_close, low_close], axis=1).max(axis=1)
        df['atr'] = true_range.rolling(window=14).mean()
        
        # Trend direction (EMA crossover)
        df['trend'] = np.where(df['ema_fast'] > df['ema_slow'], 1, 
                               np.where(df['ema_fast'] < df['ema_slow'], -1, 0))
        
        return df


class SimpleTradingEnv(gym.Env):
    """
    Simplified trading environment with RSI + EMA only.
    Designed for fast, headless training.
    """
    
    metadata = {'render_modes': ['human']}
    
    def __init__(
        self,
        data: pd.DataFrame,
        initial_capital: float = 100000,
        lookback_window: int = 20,
        max_risk_per_trade: float = 0.02,
        commission_rate: float = 0.0003,
        slippage_rate: float = 0.0001
    ):
        """
        Initialize simplified trading environment.
        
        Args:
            data: DataFrame with OHLCV data.
            initial_capital: Starting capital.
            lookback_window: Number of bars for observation.
            max_risk_per_trade: Maximum risk per trade (fraction).
            commission_rate: Commission as fraction.
            slippage_rate: Slippage as fraction.
        """
        super().__init__()
        
        self.initial_capital = initial_capital
        self.lookback_window = lookback_window
        self.max_risk_per_trade = max_risk_per_trade
        self.commission_rate = commission_rate
        self.slippage_rate = slippage_rate
        
        # Calculate indicators
        self.indicators = SimpleIndicators()
        self.full_data = self.indicators.calculate(data)
        
        # Action space: 7 composite actions
        self.action_space = spaces.Discrete(7)
        
        # Observation space: 
        # Per bar: close_norm, ema_fast_norm, ema_slow_norm, rsi_norm, atr_norm, trend (6 features)
        # + Position info: has_position, unrealized_pnl_norm, holding_time_norm (3 features)
        # Total: 6 * lookback + 3
        obs_dim = 6 * lookback_window + 3
        self.observation_space = spaces.Box(
            low=-np.inf, high=np.inf, shape=(obs_dim,), dtype=np.float32
        )
        
        # State
        self.reset()
    
    def reset(self, seed=None, options=None) -> Tuple[np.ndarray, Dict]:
        """Reset environment to initial state."""
        super().reset(seed=seed)
        
        self.current_step = self.lookback_window
        self.capital = self.initial_capital
        self.position = 0
        self.entry_price = 0.0
        self.entry_step = 0
        self.stop_loss = 0.0
        self.take_profit = 0.0
        
        # Statistics
        self.trades: list = []
        self.total_reward = 0.0
        self.equity_curve = [self.initial_capital]
        
        obs = self._get_observation()
        info = self._get_info()
        
        return obs, info
    
    def step(self, action: int) -> Tuple[np.ndarray, float, bool, bool, Dict]:
        """Execute one time step."""
        current_bar = self.full_data.iloc[self.current_step]
        current_price = current_bar['close']
        current_atr = current_bar['atr'] if not np.isnan(current_bar['atr']) else current_price * 0.02
        
        reward = 0.0
        trade_executed = False
        trade_info = None
        
        # Check SL/TP first
        if self.position > 0:
            if current_bar['low'] <= self.stop_loss:
                reward = self._close_position(self.stop_loss, "stop_loss")
                trade_executed = True
            elif current_bar['high'] >= self.take_profit:
                reward = self._close_position(self.take_profit, "take_profit")
                trade_executed = True
        
        # Execute action
        if not trade_executed:
            is_buy = action in [Action.BUY_TIGHT, Action.BUY_NORMAL, Action.BUY_WIDE]
            is_sell = action in [Action.SELL_TIGHT, Action.SELL_NORMAL, Action.SELL_WIDE]
            
            # Get risk config
            if action in [Action.BUY_TIGHT, Action.SELL_TIGHT]:
                risk_config = RISK_LEVELS['TIGHT']
            elif action in [Action.BUY_NORMAL, Action.SELL_NORMAL]:
                risk_config = RISK_LEVELS['NORMAL']
            else:
                risk_config = RISK_LEVELS['WIDE']
            
            if is_buy and self.position == 0:
                # Calculate ATR-based SL/TP
                sl_distance = max(current_atr * risk_config['sl_mult'], current_price * 0.005)
                tp_distance = current_atr * risk_config['tp_mult']
                
                # Position sizing based on risk
                risk_amount = self.capital * self.max_risk_per_trade
                shares = max(1, int(risk_amount / sl_distance))
                max_shares = int((self.capital * 0.95) / current_price)
                shares = min(shares, max_shares)
                
                cost = shares * current_price
                commission = cost * self.commission_rate
                slippage = cost * self.slippage_rate
                total_cost = cost + commission + slippage
                
                if total_cost <= self.capital and shares > 0:
                    self.position = shares
                    self.entry_price = current_price
                    self.entry_step = self.current_step
                    self.capital -= total_cost
                    self.stop_loss = current_price - sl_distance
                    self.take_profit = current_price + tp_distance
                    
                    trade_info = {'type': 'buy', 'shares': shares, 'price': current_price}
            
            elif is_sell and self.position > 0:
                reward = self._close_position(current_price, "signal")
        
        # Move forward
        self.current_step += 1
        
        # Update equity
        self.equity_curve.append(self._get_portfolio_value())
        
        # Small shaping reward for holding profitable position
        if self.position > 0:
            unrealized_pnl = (current_price - self.entry_price) * self.position
            reward += unrealized_pnl * 0.00001
        
        # Check if done
        terminated = self.current_step >= len(self.full_data) - 1
        truncated = False
        
        obs = self._get_observation()
        info = self._get_info()
        if trade_info:
            info['trade'] = trade_info
        
        self.total_reward += reward
        
        return obs, reward, terminated, truncated, info
    
    def _close_position(self, price: float, reason: str) -> float:
        """Close current position and return reward."""
        if self.position == 0:
            return 0.0
        
        gross = self.position * price
        commission = gross * self.commission_rate
        slippage = gross * self.slippage_rate
        net = gross - commission - slippage
        
        pnl = net - (self.position * self.entry_price)
        pnl_pct = pnl / (self.position * self.entry_price)
        
        # Record trade
        self.trades.append(TradeResult(
            entry_price=self.entry_price,
            exit_price=price,
            shares=self.position,
            pnl=pnl,
            pnl_pct=pnl_pct,
            reason=reason,
            bars_held=self.current_step - self.entry_step
        ))
        
        # Update state
        self.capital += net
        self.position = 0
        self.entry_price = 0.0
        self.stop_loss = 0.0
        self.take_profit = 0.0
        
        # Reward based on PnL percentage
        reward = pnl_pct * 100  # Scale for learning
        
        return reward
    
    def _get_observation(self) -> np.ndarray:
        """Get current observation state."""
        obs = []
        
        start_idx = max(0, self.current_step - self.lookback_window)
        end_idx = self.current_step
        
        ref_price = self.full_data.iloc[self.current_step]['close']
        
        for i in range(start_idx, end_idx):
            if i >= len(self.full_data):
                obs.extend([0.0] * 6)
                continue
                
            row = self.full_data.iloc[i]
            
            # Normalized features
            obs.extend([
                row['close'] / ref_price - 1,  # Close normalized
                (row['ema_fast'] / ref_price - 1) if not np.isnan(row['ema_fast']) else 0,
                (row['ema_slow'] / ref_price - 1) if not np.isnan(row['ema_slow']) else 0,
                (row['rsi'] - 50) / 50 if not np.isnan(row['rsi']) else 0,  # RSI: [-1, 1]
                row['atr'] / ref_price if not np.isnan(row['atr']) else 0.02,
                row['trend'] / 2  # Trend: [-0.5, 0.5]
            ])
        
        # Pad if needed
        while len(obs) < 6 * self.lookback_window:
            obs.extend([0.0] * 6)
        
        # Position info
        obs.append(1 if self.position > 0 else 0)
        if self.position > 0:
            unrealized_pnl = (self.full_data.iloc[min(self.current_step, len(self.full_data)-1)]['close'] - self.entry_price) / self.entry_price
            holding_time = (self.current_step - self.entry_step) / 100
        else:
            unrealized_pnl = 0
            holding_time = 0
        obs.append(unrealized_pnl)
        obs.append(holding_time)
        
        return np.array(obs, dtype=np.float32)
    
    def _get_portfolio_value(self) -> float:
        """Get current portfolio value."""
        if self.position > 0:
            current_price = self.full_data.iloc[min(self.current_step, len(self.full_data)-1)]['close']
            return self.capital + (self.position * current_price)
        return self.capital
    
    def _get_info(self) -> Dict:
        """Get current info dict."""
        current_bar = self.full_data.iloc[min(self.current_step, len(self.full_data)-1)]
        portfolio_value = self._get_portfolio_value()
        
        return {
            'step': self.current_step,
            'price': current_bar['close'],
            'rsi': current_bar['rsi'] if not np.isnan(current_bar['rsi']) else 50,
            'trend': current_bar['trend'],
            'atr': current_bar['atr'] if not np.isnan(current_bar['atr']) else 0,
            'position': self.position,
            'capital': self.capital,
            'portfolio_value': portfolio_value,
            'total_return': (portfolio_value / self.initial_capital - 1) * 100,
            'num_trades': len(self.trades)
        }
    
    def get_statistics(self) -> Dict:
        """Get trading statistics."""
        if not self.trades:
            return {
                'total_trades': 0,
                'winning_trades': 0,
                'losing_trades': 0,
                'win_rate': 0,
                'avg_pnl': 0,
                'total_pnl': 0,
                'profit_factor': 0
            }
        
        winning = [t for t in self.trades if t.pnl > 0]
        losing = [t for t in self.trades if t.pnl <= 0]
        
        total_profit = sum(t.pnl for t in winning)
        total_loss = abs(sum(t.pnl for t in losing))
        
        return {
            'total_trades': len(self.trades),
            'winning_trades': len(winning),
            'losing_trades': len(losing),
            'win_rate': len(winning) / len(self.trades) * 100 if self.trades else 0,
            'avg_pnl': sum(t.pnl for t in self.trades) / len(self.trades),
            'total_pnl': sum(t.pnl for t in self.trades),
            'profit_factor': total_profit / max(total_loss, 1)
        }


if __name__ == "__main__":
    # Quick test
    import pandas as pd
    
    # Create dummy data
    dates = pd.date_range('2020-01-01', periods=1000, freq='1h')
    np.random.seed(42)
    prices = 100 + np.cumsum(np.random.randn(1000) * 0.5)
    
    df = pd.DataFrame({
        'date': dates,
        'open': prices,
        'high': prices + np.random.rand(1000),
        'low': prices - np.random.rand(1000),
        'close': prices + np.random.randn(1000) * 0.1,
        'volume': np.random.randint(1000, 10000, 1000)
    })
    
    env = SimpleTradingEnv(df)
    obs, info = env.reset()
    
    print(f"Observation shape: {obs.shape}")
    print(f"Action space: {env.action_space}")
    
    # Run a few steps
    for _ in range(100):
        action = env.action_space.sample()
        obs, reward, done, _, info = env.step(action)
        if done:
            break
    
    print(f"\nStatistics: {env.get_statistics()}")
