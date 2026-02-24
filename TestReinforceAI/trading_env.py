"""
Gymnasium-compatible trading environment.
Implements stock trading with proper risk management.
"""

import gymnasium as gym
from gymnasium import spaces
import numpy as np
import pandas as pd
from typing import Tuple, Dict, Any, Optional
from enum import IntEnum

from config import config
from data_loader import DataLoader
from indicators import TechnicalIndicators


class Action(IntEnum):
    """Trading actions with SL/TP risk levels."""
    HOLD = 0
    BUY_TIGHT = 1    # Tight SL/TP: 1.0x/1.5x ATR
    BUY_NORMAL = 2   # Normal SL/TP: 1.5x/3.0x ATR
    BUY_WIDE = 3     # Wide SL/TP: 2.0x/4.0x ATR
    SELL_TIGHT = 4   # Tight SL/TP (for future short support)
    SELL_NORMAL = 5  # Normal SL/TP
    SELL_WIDE = 6    # Wide SL/TP


# SL/TP multiplier configurations for each risk level
RISK_LEVELS = {
    'TIGHT': {'sl_mult': 1.0, 'tp_mult': 1.5},
    'NORMAL': {'sl_mult': 1.5, 'tp_mult': 3.0},
    'WIDE': {'sl_mult': 2.0, 'tp_mult': 4.0},
}


class TradingEnv(gym.Env):
    """
    Stock trading environment compatible with Gymnasium.
    
    Features:
    - Non-repainting observations (only historical data)
    - Risk management with stop-loss and take-profit
    - Transaction costs (commission + slippage)
    - Position tracking and P&L calculation
    """
    
    metadata = {'render_modes': ['human']}
    
    def __init__(
        self,
        data_loader: DataLoader,
        initial_capital: float = None,
        lookback_window: int = None,
        render_mode: str = None
    ):
        """
        Initialize the trading environment.
        
        Args:
            data_loader: DataLoader instance with OHLCV data.
            initial_capital: Starting capital (uses config if None).
            lookback_window: Number of bars for observation (uses config if None).
            render_mode: Rendering mode ('human' or None).
        """
        super().__init__()
        
        self.data_loader = data_loader
        self.initial_capital = initial_capital or config.trading.initial_capital
        self.lookback_window = lookback_window or config.rl.lookback_window
        self.render_mode = render_mode
        
        # Technical indicators calculator
        self.indicators = TechnicalIndicators()
        
        # Precompute all indicators on full dataset
        self.full_data = self.data_loader.data.copy()
        self.full_data_with_indicators = self.indicators.calculate_all(self.full_data)
        
        # Define action and observation spaces
        # 7 composite actions: HOLD + 3 BUY levels + 3 SELL levels
        self.action_space = spaces.Discrete(7)
        
        # Observation: normalized OHLCV + indicators + position info
        # OHLCV (5) + indicators (7) + position (3) = 15 features per bar
        # Total: 15 * lookback_window
        obs_dim = 15 * self.lookback_window
        self.observation_space = spaces.Box(
            low=-np.inf, high=np.inf, shape=(obs_dim,), dtype=np.float32
        )
        
        # State variables
        self.reset()
    
    def reset(self, seed: int = None, options: Dict = None) -> Tuple[np.ndarray, Dict]:
        """
        Reset the environment to initial state.
        
        Returns:
            Tuple of (observation, info).
        """
        super().reset(seed=seed)
        
        # Start after enough bars for indicators
        self.current_step = max(self.lookback_window, config.indicators.sma_long)
        
        # Portfolio state
        self.capital = self.initial_capital
        self.position = 0  # Number of shares held
        self.entry_price = 0.0
        self.entry_step = 0
        self.stop_loss = 0.0
        self.take_profit = 0.0
        
        # Performance tracking
        self.trades: list = []
        self.equity_curve: list = [self.initial_capital]
        self.total_commission = 0.0
        self.total_slippage = 0.0
        
        # Get initial observation
        observation = self._get_observation()
        info = self._get_info()
        
        return observation, info
    
    def step(self, action: int) -> Tuple[np.ndarray, float, bool, bool, Dict]:
        """
        Execute one time step in the environment.
        
        Args:
            action: 0 (HOLD), 1 (BUY), 2 (SELL).
            
        Returns:
            Tuple of (observation, reward, terminated, truncated, info).
        """
        current_bar = self.full_data_with_indicators.iloc[self.current_step]
        current_price = current_bar['close']
        current_atr = current_bar['atr'] if not np.isnan(current_bar['atr']) else current_price * 0.02
        
        reward = 0.0
        trade_executed = False
        trade_info = None
        
        # Check stop-loss / take-profit first (if in position)
        if self.position > 0:
            # Check if stop-loss hit
            if current_bar['low'] <= self.stop_loss:
                reward = self._close_position(self.stop_loss, "stop_loss")
                trade_executed = True
            # Check if take-profit hit
            elif current_bar['high'] >= self.take_profit:
                reward = self._close_position(self.take_profit, "take_profit")
                trade_executed = True
        
        # Execute action if no automatic exit happened
        if not trade_executed:
            # Decode composite action into direction and risk level
            is_buy = action in [Action.BUY_TIGHT, Action.BUY_NORMAL, Action.BUY_WIDE]
            is_sell = action in [Action.SELL_TIGHT, Action.SELL_NORMAL, Action.SELL_WIDE]
            
            # Determine risk level from action
            if action in [Action.BUY_TIGHT, Action.SELL_TIGHT]:
                risk_config = RISK_LEVELS['TIGHT']
            elif action in [Action.BUY_NORMAL, Action.SELL_NORMAL]:
                risk_config = RISK_LEVELS['NORMAL']
            elif action in [Action.BUY_WIDE, Action.SELL_WIDE]:
                risk_config = RISK_LEVELS['WIDE']
            else:
                risk_config = RISK_LEVELS['NORMAL']  # Default
            
            if is_buy and self.position == 0:
                # Calculate ATR-based stop and take profit
                sl_distance = current_atr * risk_config['sl_mult']
                tp_distance = current_atr * risk_config['tp_mult']
                
                # Minimum 0.5% stop distance
                min_stop_distance = current_price * 0.005
                sl_distance = max(sl_distance, min_stop_distance)
                
                # Calculate position size based on risk
                risk_amount = self.capital * config.trading.max_risk_per_trade
                shares = int(risk_amount / sl_distance)
                
                # Ensure at least 1 share and cap by available capital
                max_shares = int((self.capital * config.trading.max_position_pct) / current_price)
                shares = max(1, min(shares, max_shares))
                
                cost = shares * current_price
                
                # Apply commission and slippage
                commission = cost * config.trading.commission_rate
                slippage = cost * config.trading.slippage_rate
                total_cost = cost + commission + slippage
                
                if total_cost <= self.capital:
                    self.position = shares
                    self.entry_price = current_price
                    self.entry_step = self.current_step
                    self.capital -= total_cost
                    
                    # Set ATR-based stop-loss and take-profit
                    self.stop_loss = current_price - sl_distance
                    self.take_profit = current_price + tp_distance
                    
                    self.total_commission += commission
                    self.total_slippage += slippage
                    
                    trade_info = {
                        'type': 'buy',
                        'price': current_price,
                        'shares': shares,
                        'stop_loss': self.stop_loss,
                        'take_profit': self.take_profit,
                        'sl_distance': sl_distance,
                        'tp_distance': tp_distance,
                        'risk_level': 'TIGHT' if action == Action.BUY_TIGHT else 'NORMAL' if action == Action.BUY_NORMAL else 'WIDE'
                    }
            
            elif is_sell and self.position > 0:
                reward = self._close_position(current_price, "signal")
        
        # Move to next step
        self.current_step += 1
        
        # Calculate portfolio value
        current_value = self._get_portfolio_value()
        self.equity_curve.append(current_value)
        
        # Check if episode is done
        terminated = self.current_step >= len(self.full_data_with_indicators) - 1
        truncated = False
        
        # Small reward for holding profitable position / penalty for losses
        if self.position > 0:
            unrealized_pnl = (current_price - self.entry_price) * self.position
            reward += unrealized_pnl * 0.0001  # Small shaping reward
        
        # Get next observation
        observation = self._get_observation()
        info = self._get_info()
        if trade_info:
            info['trade'] = trade_info
        
        return observation, reward, terminated, truncated, info
    
    def _close_position(self, price: float, reason: str) -> float:
        """
        Close current position and calculate reward.
        
        Args:
            price: Exit price.
            reason: Reason for closing (signal, stop_loss, take_profit).
            
        Returns:
            Reward (realized P&L).
        """
        if self.position == 0:
            return 0.0
        
        # Calculate proceeds
        proceeds = self.position * price
        commission = proceeds * config.trading.commission_rate
        slippage = proceeds * config.trading.slippage_rate
        net_proceeds = proceeds - commission - slippage
        
        self.capital += net_proceeds
        self.total_commission += commission
        self.total_slippage += slippage
        
        # Calculate P&L
        entry_cost = self.position * self.entry_price
        pnl = net_proceeds - entry_cost
        
        # Record trade (save SL/TP before reset)
        self.trades.append({
            'entry_step': self.entry_step,
            'exit_step': self.current_step,
            'entry_price': self.entry_price,
            'exit_price': price,
            'shares': self.position,
            'pnl': pnl,
            'pnl_pct': pnl / entry_cost * 100,
            'reason': reason,
            'stop_loss': self.stop_loss,
            'take_profit': self.take_profit
        })
        
        # Reset position
        self.position = 0
        self.entry_price = 0.0
        self.stop_loss = 0.0
        self.take_profit = 0.0
        
        # Reward is the realized P&L (normalized)
        return pnl / self.initial_capital * 100
    
    def _get_observation(self) -> np.ndarray:
        """
        Get current observation (state).
        
        Returns:
            Flattened numpy array of normalized features.
        """
        # Get historical data up to current step (non-repainting)
        start_idx = max(0, self.current_step - self.lookback_window + 1)
        end_idx = self.current_step + 1
        data = self.full_data_with_indicators.iloc[start_idx:end_idx]
        
        # Pad if not enough history
        if len(data) < self.lookback_window:
            padding = self.lookback_window - len(data)
            pad_df = pd.DataFrame(
                np.zeros((padding, len(data.columns))),
                columns=data.columns
            )
            data = pd.concat([pad_df, data], ignore_index=True)
        
        # Normalize OHLC by first close price in window
        ref_price = data['close'].iloc[0] if data['close'].iloc[0] != 0 else 1
        
        features = []
        for i in range(len(data)):
            row = data.iloc[i]
            bar_features = [
                # Normalized OHLCV
                row['open'] / ref_price - 1,
                row['high'] / ref_price - 1,
                row['low'] / ref_price - 1,
                row['close'] / ref_price - 1,
                np.log1p(row['volume']) / 10,  # Log-normalized volume
                
                # Normalized indicators
                (row['sma_short'] / ref_price - 1) if not np.isnan(row['sma_short']) else 0,
                (row['sma_long'] / ref_price - 1) if not np.isnan(row['sma_long']) else 0,
                (row['rsi'] - 50) / 50 if not np.isnan(row['rsi']) else 0,  # Normalize RSI to [-1, 1]
                row['macd_hist'] / ref_price if not np.isnan(row['macd_hist']) else 0,
                row['atr'] / ref_price if not np.isnan(row['atr']) else 0,
                (row['close'] - row['bb_lower']) / (row['bb_upper'] - row['bb_lower'] + 1e-8) - 0.5 
                    if not np.isnan(row['bb_lower']) else 0,
                row['trend'] / 2,  # Normalize to [-0.5, 0.5]
                
                # Position info (same for all bars in window)
                1 if self.position > 0 else 0,
                (row['close'] - self.entry_price) / ref_price if self.position > 0 else 0,
                (self._get_portfolio_value() / self.initial_capital - 1) 
            ]
            features.extend(bar_features)
        
        return np.array(features, dtype=np.float32)
    
    def _get_portfolio_value(self) -> float:
        """Calculate current portfolio value."""
        if self.position > 0 and self.current_step < len(self.full_data_with_indicators):
            current_price = self.full_data_with_indicators.iloc[self.current_step]['close']
            return self.capital + self.position * current_price
        return self.capital
    
    def _get_info(self) -> Dict[str, Any]:
        """Get current state info."""
        current_bar = self.full_data_with_indicators.iloc[self.current_step]
        portfolio_value = self._get_portfolio_value()
        
        return {
            'step': self.current_step,
            'date': self.full_data_with_indicators.index[self.current_step],
            'price': current_bar['close'],
            'position': self.position,
            'capital': self.capital,
            'portfolio_value': portfolio_value,
            'total_return': (portfolio_value / self.initial_capital - 1) * 100,
            'num_trades': len(self.trades),
            'stop_loss': self.stop_loss,
            'take_profit': self.take_profit,
            'trend': current_bar['trend'],
            'rsi': current_bar['rsi'],
            'atr': current_bar['atr']
        }
    
    def get_trade_statistics(self) -> Dict[str, float]:
        """Calculate trading performance statistics."""
        if len(self.trades) == 0:
            return {
                'total_trades': 0,
                'win_rate': 0,
                'avg_pnl': 0,
                'profit_factor': 0,
                'max_drawdown': 0
            }
        
        wins = [t for t in self.trades if t['pnl'] > 0]
        losses = [t for t in self.trades if t['pnl'] <= 0]
        
        total_profit = sum(t['pnl'] for t in wins)
        total_loss = abs(sum(t['pnl'] for t in losses))
        
        # Calculate max drawdown
        peak = self.equity_curve[0]
        max_dd = 0
        for value in self.equity_curve:
            if value > peak:
                peak = value
            dd = (peak - value) / peak * 100
            max_dd = max(max_dd, dd)
        
        return {
            'total_trades': len(self.trades),
            'winning_trades': len(wins),
            'losing_trades': len(losses),
            'win_rate': len(wins) / len(self.trades) * 100 if self.trades else 0,
            'avg_pnl': sum(t['pnl'] for t in self.trades) / len(self.trades),
            'total_profit': total_profit,
            'total_loss': total_loss,
            'profit_factor': total_profit / total_loss if total_loss > 0 else float('inf'),
            'max_drawdown': max_dd,
            'total_commission': self.total_commission,
            'total_slippage': self.total_slippage
        }
    
    def render(self):
        """Render current state (for debugging)."""
        if self.render_mode == 'human':
            info = self._get_info()
            print(f"Step {info['step']} | Price: {info['price']:.2f} | "
                  f"Position: {info['position']} | Value: ₹{info['portfolio_value']:.2f} | "
                  f"Return: {info['total_return']:.2f}%")


if __name__ == "__main__":
    # Test the environment
    from data_loader import load_adanitrans_data
    
    loader = load_adanitrans_data()
    env = TradingEnv(loader, render_mode='human')
    
    obs, info = env.reset()
    print(f"Observation shape: {obs.shape}")
    print(f"Initial info: {info}")
    
    # Run a few random steps
    for i in range(100):
        action = env.action_space.sample()
        obs, reward, terminated, truncated, info = env.step(action)
        
        if i % 20 == 0:
            env.render()
        
        if terminated:
            break
    
    stats = env.get_trade_statistics()
    print(f"\nTrade Statistics: {stats}")
