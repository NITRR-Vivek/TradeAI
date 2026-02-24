"""
Trading controller that orchestrates all components.
Manages data streaming, agent decisions, and UI updates.
"""

import threading
import time
from typing import Optional, Callable
from queue import Queue
from pathlib import Path
import numpy as np

from config import config
from data_loader import DataLoader
from trading_env import TradingEnv, Action
from dqn_agent import DQNAgent, HeuristicAgent


class TradingController:
    """
    Controller that connects all components of the trading system.
    
    Responsibilities:
    - Manage bar-by-bar data streaming
    - Feed observations to RL agent
    - Execute trades in environment
    - Emit updates for UI
    """
    
    def __init__(
        self,
        data_loader: DataLoader,
        on_update: Callable = None,
        on_trade: Callable = None,
        use_heuristic: bool = True,
        existing_dqn_agent = None
    ):
        """
        Initialize trading controller.
        
        Args:
            data_loader: DataLoader with OHLCV data.
            on_update: Callback for UI updates (receives update dict).
            on_trade: Callback when trade is executed (receives trade dict).
            use_heuristic: Use simple heuristic agent instead of DQN.
            existing_dqn_agent: Existing DQN agent for continuous training.
        """
        self.data_loader = data_loader
        self.on_update = on_update
        self.on_trade = on_trade
        self.use_heuristic = use_heuristic
        
        # Create trading environment
        self.env = TradingEnv(data_loader)
        
        # Create or reuse agent
        if use_heuristic:
            self.agent = HeuristicAgent()
            self.training_mode = False
        else:
            state_dim = self.env.observation_space.shape[0]
            action_dim = self.env.action_space.n
            
            # Check if existing agent is compatible (same state dimensions)
            if existing_dqn_agent is not None:
                if existing_dqn_agent.state_dim == state_dim:
                    self.agent = existing_dqn_agent
                    print(f"Reusing DQN agent (epsilon={self.agent.epsilon:.4f}, steps={self.agent.training_step})")
                else:
                    print(f"State dim mismatch ({existing_dqn_agent.state_dim} vs {state_dim}), creating new DQN agent")
                    self.agent = DQNAgent(state_dim, action_dim)
            else:
                self.agent = DQNAgent(state_dim, action_dim)
                print(f"Created new DQN agent (state_dim={state_dim})")
            self.training_mode = True
        
        # State
        self.current_obs: Optional[np.ndarray] = None
        self.current_info: dict = {}
        self.is_running = False
        self.is_paused = True
        self.speed = config.ui.default_speed  # bars per second
        
        # For DQN training
        self.last_obs: Optional[np.ndarray] = None
        self.last_action: Optional[int] = None
        self.total_reward = 0.0
        self.episode_rewards = []
        self.last_loss = 0.0
        
        # Model saving
        self.model_save_path = Path(__file__).parent / "models"
        self.model_save_path.mkdir(exist_ok=True)
        self.save_interval = 100  # Save every N training steps
        self.last_save_step = 0
        
        # Auto-load saved model if exists
        if self.training_mode:
            self._load_model()
        
        # Threading
        self._thread: Optional[threading.Thread] = None
        self._stop_event = threading.Event()
        
        # Signals and trade boxes for chart
        self.signals: list = []
        self.trade_boxes: list = []  # Completed trades for drawing SL/TP boxes
        
        # Reset to initial state
        self.reset()
    
    def reset(self):
        """Reset simulation to beginning."""
        self.current_obs, self.current_info = self.env.reset()
        self.signals = []
        self.trade_boxes = []
        self._recorded_exits = set()  # Reset exit tracking
        self.is_paused = True
        
        if self.on_update:
            self.on_update(self._get_update_data())
    
    def step(self) -> bool:
        """
        Execute one simulation step.
        
        Returns:
            True if episode continues, False if done.
        """
        if self.current_obs is None:
            return False
        
        # Get agent decision (training=True for DQN exploration)
        action = self.agent.select_action(self.current_obs, training=self.training_mode)
        q_values = self.agent.get_q_values(self.current_obs)
        confidence = self.agent.get_confidence(self.current_obs)
        
        # Execute in environment
        next_obs, reward, terminated, truncated, info = self.env.step(action)
        
        # Record trade if executed (entry)
        if 'trade' in info:
            trade = info['trade']
            signal_type = 'long' if trade['type'] == 'buy' else 'short'
            self.signals.append({
                'index': info['step'],
                'type': signal_type,
                'price': trade['price']
            })
            
            if self.on_trade:
                self.on_trade(trade)
        
        # Check if position was closed (by stop-loss, take-profit, or signal)
        # Note: exit_step was recorded BEFORE current_step was incremented in env.step()
        # So we compare with info['step'] - 1
        if len(self.env.trades) > 0:
            last_trade = self.env.trades[-1]
            exit_step = last_trade['exit_step']
            current_step = info['step']
            
            # Check if this is a new trade exit (not already recorded)
            # exit_step was set at current_step BEFORE the increment
            if not hasattr(self, '_recorded_exits'):
                self._recorded_exits = set()
            
            # The exit happened on the previous step (before increment)
            if exit_step == current_step - 1 and exit_step not in self._recorded_exits:
                self._recorded_exits.add(exit_step)
                
                # Record the long_closed signal
                close_type = 'long_closed'
                self.signals.append({
                    'index': exit_step,
                    'type': close_type,
                    'price': last_trade['exit_price']
                })
                print(f"[SIGNAL] Long Closed at step {exit_step}, price {last_trade['exit_price']:.2f}")
                
                # Add trade box for chart display
                is_win = last_trade['pnl'] > 0
                self.trade_boxes.append({
                    'entry_idx': last_trade['entry_step'],
                    'exit_idx': exit_step,
                    'entry_price': last_trade['entry_price'],
                    'stop_loss': last_trade.get('stop_loss', last_trade['entry_price'] * 0.98),
                    'take_profit': last_trade.get('take_profit', last_trade['entry_price'] * 1.04),
                    'exit_price': last_trade['exit_price'],
                    'is_win': is_win
                })
        
        # DQN Training - store transition and train
        if self.training_mode and hasattr(self.agent, 'store_transition'):
            # Store the transition
            done = terminated or truncated
            self.agent.store_transition(
                self.current_obs if self.current_obs is not None else next_obs,
                action, reward, next_obs, done
            )
            
            # Train on a batch (every step if buffer has enough samples)
            loss = self.agent.train_step()
            if loss is not None:
                self.last_loss = loss
            
            # Accumulate reward
            self.total_reward += reward
            
            # Auto-save model periodically
            if self.agent.training_step - self.last_save_step >= self.save_interval:
                self._save_model()
                self.last_save_step = self.agent.training_step
        
        # Update state
        self.current_obs = next_obs
        self.current_info = info
        
        # Emit update
        if self.on_update:
            update_data = self._get_update_data()
            update_data['action'] = action
            action_names = ['HOLD', 'BUY↓', 'BUY', 'BUY↑', 'SELL↓', 'SELL', 'SELL↑']  # ↓=Tight, =Normal, ↑=Wide
            update_data['action_name'] = action_names[action] if action < len(action_names) else 'HOLD'
            update_data['confidence'] = confidence
            update_data['q_values'] = q_values.tolist()
            update_data['reward'] = reward
            self.on_update(update_data)
        
        done = terminated or truncated
        return not done
    
    def _get_update_data(self) -> dict:
        """Get current state data for UI update."""
        info = self.current_info
        stats = self.env.get_trade_statistics()
        
        # Calculate unrealized P&L
        unrealized_pnl = 0
        if self.env.position > 0:
            current_price = info.get('price', 0)
            unrealized_pnl = (current_price - self.env.entry_price) * self.env.position
        
        return {
            'step': info.get('step', 0),
            'date': str(info.get('date', '')),
            'price': info.get('price', 0),
            'position': info.get('position', 0),
            'capital': info.get('capital', config.trading.initial_capital),
            'portfolio_value': info.get('portfolio_value', config.trading.initial_capital),
            'total_return': info.get('total_return', 0),
            'unrealized_pnl': unrealized_pnl,
            'signals': self.signals.copy(),
            'trade_boxes': self.trade_boxes.copy(),  # Add trade boxes
            'active_position': {
                'entry_price': self.env.entry_price,
                'stop_loss': self.env.stop_loss,
                'take_profit': self.env.take_profit,
                'shares': self.env.position,
                'entry_idx': self.env.entry_step  # Include entry index
            },
            'trend': info.get('trend', 0),
            'rsi': info.get('rsi', 50),
            'atr': info.get('atr', 0),
            # Trade statistics
            'total_trades': stats.get('total_trades', 0),
            'winning_trades': stats.get('winning_trades', 0),
            'losing_trades': stats.get('losing_trades', 0),
            'win_rate': stats.get('win_rate', 0),
            'profit_factor': stats.get('profit_factor', 0),
            'max_drawdown': stats.get('max_drawdown', 0),
            'avg_pnl': stats.get('avg_pnl', 0),
            'total_bars': len(self.env.full_data_with_indicators),
            # DQN Training stats
            'training_mode': self.training_mode,
            'epsilon': getattr(self.agent, 'epsilon', 0),
            'training_steps': getattr(self.agent, 'training_step', 0),
            'loss': getattr(self, 'last_loss', 0),
            'buffer_size': len(self.agent.replay_buffer) if hasattr(self.agent, 'replay_buffer') else 0,
            'episode_reward': self.total_reward
        }
    
    def play(self):
        """Start or resume simulation."""
        self.is_paused = False
        
        if not self.is_running:
            self.is_running = True
            self._stop_event.clear()
            self._thread = threading.Thread(target=self._run_loop, daemon=True)
            self._thread.start()
    
    def pause(self):
        """Pause simulation."""
        self.is_paused = True
    
    def stop(self):
        """Stop simulation completely."""
        self.is_running = False
        self._stop_event.set()
        
        if self._thread and self._thread.is_alive():
            self._thread.join(timeout=1.0)
    
    def _run_loop(self):
        """Main simulation loop (runs in separate thread)."""
        frame_counter = 0
        
        while self.is_running and not self._stop_event.is_set():
            if not self.is_paused:
                # Execute one step
                if not self.step():
                    # Episode ended
                    self.is_running = False
                    self.is_paused = True
                    break
                
                frame_counter += 1
                
                # Calculate delay based on speed
                # At high speeds, batch multiple steps before UI update
                if self.speed <= 5:
                    # Normal speed: update every frame
                    delay = 1.0 / self.speed
                    time.sleep(delay)
                else:
                    # High speed: skip some UI updates for smoothness
                    skip_frames = int(self.speed / 5)  # Update every N frames
                    if frame_counter % skip_frames == 0:
                        time.sleep(0.02)  # Minimal delay for UI responsiveness
                    # No sleep for skipped frames - just process quickly
            else:
                # Paused - just wait a bit
                time.sleep(0.1)
    
    def set_speed(self, speed: float):
        """Set simulation speed (bars per second)."""
        self.speed = max(config.ui.min_speed, min(speed, config.ui.max_speed))
    
    def get_data_for_chart(self):
        """Get data for chart widget."""
        return self.env.full_data_with_indicators
    
    def get_current_step(self) -> int:
        """Get current simulation step."""
        return self.current_info.get('step', 0)
    
    def get_total_steps(self) -> int:
        """Get total number of steps."""
        return len(self.env.full_data_with_indicators)
    
    def _save_model(self):
        """Save DQN model weights."""
        if self.training_mode and hasattr(self.agent, 'save'):
            model_path = self.model_save_path / f"dqn_model.pt"
            self.agent.save(str(model_path))
            print(f"[SAVE] Model saved at step {self.agent.training_step} to {model_path}")
    
    def _load_model(self):
        """Load DQN model weights if exists."""
        if self.training_mode and hasattr(self.agent, 'load'):
            model_path = self.model_save_path / f"dqn_model.pt"
            if model_path.exists():
                self.agent.load(str(model_path))
                self.last_save_step = self.agent.training_step
                print(f"[LOAD] Model loaded from {model_path} (step {self.agent.training_step})")
                return True
        return False


if __name__ == "__main__":
    # Test the controller
    from data_loader import load_adanitrans_data
    
    def on_update(data):
        print(f"Step {data['step']}: Price={data['price']:.2f}, "
              f"Position={data['position']}, Return={data['total_return']:.2f}%")
    
    def on_trade(trade):
        print(f"TRADE: {trade}")
    
    loader = load_adanitrans_data()
    controller = TradingController(
        loader,
        on_update=on_update,
        on_trade=on_trade,
        use_heuristic=True
    )
    
    print(f"Total bars: {controller.get_total_steps()}")
    print("Running 100 steps...")
    
    for _ in range(100):
        if not controller.step():
            break
    
    print("\nFinal Statistics:")
    stats = controller.env.get_trade_statistics()
    for key, value in stats.items():
        print(f"  {key}: {value}")
