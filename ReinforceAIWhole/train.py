"""
Headless DQN Training Script - Streaming Version.

Loads and trains on stocks ONE AT A TIME for:
- Better memory efficiency
- Live progress feedback
- No hanging on large datasets

Usage:
    python train.py --epochs 1
"""

import os
import sys
import yaml
import argparse
import logging
import time
import random
from pathlib import Path
from datetime import datetime
from typing import List, Dict, Optional, Generator
from dataclasses import dataclass

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.optim as optim
from tqdm import tqdm

# Local imports
from simple_trading_env import SimpleTradingEnv, Action
from replay_buffer import ReplayBuffer


# Setup logging - flush immediately
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s | %(levelname)s | %(message)s',
    datefmt='%H:%M:%S',
    handlers=[logging.StreamHandler(sys.stdout)]
)
logger = logging.getLogger(__name__)

# Force flush
for handler in logger.handlers:
    handler.flush()


REQUIRED_COLUMNS = ['date', 'open', 'high', 'low', 'close', 'volume']


def load_single_stock(csv_path: Path, min_bars: int = 500) -> Optional[pd.DataFrame]:
    """
    Load and validate a single stock CSV.
    Returns DataFrame if valid, None otherwise.
    """
    try:
        df = pd.read_csv(csv_path, low_memory=False)
        df.columns = df.columns.str.lower().str.strip()
        
        # Check required columns
        missing = set(REQUIRED_COLUMNS) - set(df.columns)
        if missing:
            return None
        
        # Parse date
        df['date'] = pd.to_datetime(df['date'], errors='coerce')
        df = df.dropna(subset=['date'])
        
        # Convert numeric
        for col in ['open', 'high', 'low', 'close', 'volume']:
            df[col] = pd.to_numeric(df[col], errors='coerce')
        
        df = df.dropna(subset=['open', 'high', 'low', 'close', 'volume'])
        
        if len(df) < min_bars:
            return None
        
        df = df.sort_values('date').reset_index(drop=True)
        return df[['date', 'open', 'high', 'low', 'close', 'volume']].copy()
        
    except Exception:
        return None


def iter_stocks(stocks_dir: str, shuffle: bool = True) -> Generator:
    """
    Iterate over stocks, loading one at a time.
    Yields (symbol, dataframe) tuples.
    """
    stocks_path = Path(stocks_dir)
    csv_files = list(stocks_path.glob("*.csv"))
    
    if shuffle:
        random.shuffle(csv_files)
    
    for csv_file in csv_files:
        symbol = csv_file.stem.upper()
        df = load_single_stock(csv_file)
        if df is not None:
            yield symbol, df


class QNetwork(nn.Module):
    """Neural network for Q-value approximation."""
    
    def __init__(self, state_dim: int, action_dim: int, hidden_layers: List[int]):
        super().__init__()
        
        layers = []
        prev_dim = state_dim
        
        for hidden_dim in hidden_layers:
            layers.extend([
                nn.Linear(prev_dim, hidden_dim),
                nn.LayerNorm(hidden_dim),
                nn.ReLU(),
                nn.Dropout(0.1)
            ])
            prev_dim = hidden_dim
        
        layers.append(nn.Linear(prev_dim, action_dim))
        self.network = nn.Sequential(*layers)
        self._init_weights()
    
    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                nn.init.zeros_(m.bias)
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.network(x)


class DQNTrainer:
    """DQN Trainer for streaming stock training."""
    
    def __init__(self, config: Dict):
        self.config = config
        
        # Device
        if config['device']['use_gpu'] and torch.cuda.is_available():
            self.device = torch.device('cuda')
            print(f"✓ Using GPU: {torch.cuda.get_device_name(0)}")
        else:
            self.device = torch.device('cpu')
            print("✓ Using CPU")
        sys.stdout.flush()
        
        # Training params
        self.batch_size = config['training']['batch_size']
        self.gamma = config['training']['gamma']
        self.epsilon = config['training']['epsilon_start']
        self.epsilon_end = config['training']['epsilon_end']
        self.epsilon_decay = config['training']['epsilon_decay']
        self.target_update_freq = config['training']['target_update_freq']
        
        # Dims
        lookback = config['data']['lookback_window']
        self.state_dim = 6 * lookback + 3
        self.action_dim = 7
        
        # Networks
        hidden = config['model']['hidden_layers']
        self.q_network = QNetwork(self.state_dim, self.action_dim, hidden).to(self.device)
        self.target_network = QNetwork(self.state_dim, self.action_dim, hidden).to(self.device)
        self.target_network.load_state_dict(self.q_network.state_dict())
        
        # Optimizer
        self.optimizer = optim.Adam(self.q_network.parameters(), lr=config['training']['learning_rate'])
        
        # Buffer
        self.buffer = ReplayBuffer(config['buffer']['size'])
        self.min_samples = config['buffer']['min_samples']
        
        # Save
        self.save_interval = config['model']['save_interval']
        self.save_path = Path(config['model']['save_path'])
        self.save_path.mkdir(exist_ok=True)
        
        # Stats
        self.training_step = 0
        self.total_episodes = 0
        self.last_save_step = 0
        
        # Performance tracking
        self.total_trades = 0
        self.winning_trades = 0
        self.total_pnl = 0.0
        self.total_reward = 0.0
        self.best_win_rate = 0.0  # Track best performance for saving best model
    
    def select_action(self, state: np.ndarray, training: bool = True) -> int:
        if training and random.random() < self.epsilon:
            return random.randint(0, self.action_dim - 1)
        
        with torch.no_grad():
            state_t = torch.FloatTensor(state).unsqueeze(0).to(self.device)
            return self.q_network(state_t).argmax(dim=1).item()
    
    def train_step(self) -> Optional[float]:
        if len(self.buffer) < self.min_samples:
            return None
        
        states, actions, rewards, next_states, dones = self.buffer.sample(self.batch_size)
        
        states = torch.FloatTensor(states).to(self.device)
        actions = torch.LongTensor(actions).to(self.device)
        rewards = torch.FloatTensor(rewards).to(self.device)
        next_states = torch.FloatTensor(next_states).to(self.device)
        dones = torch.FloatTensor(dones).to(self.device)
        
        current_q = self.q_network(states).gather(1, actions.unsqueeze(1))
        
        with torch.no_grad():
            next_actions = self.q_network(next_states).argmax(dim=1, keepdim=True)
            next_q = self.target_network(next_states).gather(1, next_actions)
            target_q = rewards.unsqueeze(1) + self.gamma * next_q * (1 - dones.unsqueeze(1))
        
        loss = nn.SmoothL1Loss()(current_q, target_q)
        
        self.optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(self.q_network.parameters(), 1.0)
        self.optimizer.step()
        
        self.training_step += 1
        if self.training_step % self.target_update_freq == 0:
            self._soft_update_target()
        
        self.epsilon = max(self.epsilon_end, self.epsilon * self.epsilon_decay)
        
        return loss.item()
    
    def _soft_update_target(self, tau: float = 0.005):
        for tp, p in zip(self.target_network.parameters(), self.q_network.parameters()):
            tp.data.copy_(tau * p.data + (1 - tau) * tp.data)
    
    def train_on_stock(self, symbol: str, df: pd.DataFrame, pbar: tqdm) -> Dict:
        """Train on a single stock with progress updates."""
        env = SimpleTradingEnv(
            data=df,
            initial_capital=self.config['trading']['initial_capital'],
            lookback_window=self.config['data']['lookback_window'],
            max_risk_per_trade=self.config['trading']['max_risk_per_trade'],
            commission_rate=self.config['trading']['commission_rate'],
            slippage_rate=self.config['trading']['slippage_rate']
        )
        
        state, _ = env.reset()
        episode_reward = 0.0
        episode_losses = []
        steps = 0
        
        max_steps = len(df) - self.config['data']['lookback_window'] - 1
        
        while True:
            action = self.select_action(state, training=True)
            next_state, reward, terminated, truncated, _ = env.step(action)
            done = terminated or truncated
            
            self.buffer.push(state, action, reward, next_state, done)
            
            loss = self.train_step()
            if loss is not None:
                episode_losses.append(loss)
            
            episode_reward += reward
            state = next_state
            steps += 1
            
            # Update progress bar
            pbar.set_postfix({
                'stock': symbol[:8],
                'step': f"{steps}/{max_steps}",
                'ε': f"{self.epsilon:.3f}",
                'buf': len(self.buffer),
                'train': self.training_step
            }, refresh=True)
            
            # Auto-save
            if self.training_step - self.last_save_step >= self.save_interval:
                self.save()
                self.last_save_step = self.training_step
            
            if done:
                break
        
        self.total_episodes += 1
        stats = env.get_statistics()
        
        # Accumulate performance stats
        self.total_trades += stats['total_trades']
        self.winning_trades += stats['winning_trades']
        self.total_pnl += stats['total_pnl']
        self.total_reward += episode_reward
        
        # Check and save best model (after enough data)
        if self.total_trades >= 100:  # Need at least 100 trades to evaluate
            current_win_rate = (self.winning_trades / self.total_trades) * 100
            if current_win_rate > self.best_win_rate:
                self.best_win_rate = current_win_rate
                self.save("best")
        
        return {
            'symbol': symbol,
            'reward': episode_reward,
            'trades': stats['total_trades'],
            'win_rate': stats['win_rate'],
            'pnl': stats['total_pnl'],
            'bars': len(df),
            'loss': np.mean(episode_losses) if episode_losses else 0
        }
    
    def save(self, suffix: str = None):
        """Save model. Files: dqn_latest.pt, dqn_best.pt, dqn_final.pt"""
        if suffix == "final":
            path = self.save_path / "dqn_final.pt"
        elif suffix == "best":
            path = self.save_path / "dqn_best.pt"
        else:
            path = self.save_path / "dqn_latest.pt"
        
        torch.save({
            'q_network': self.q_network.state_dict(),
            'target_network': self.target_network.state_dict(),
            'optimizer': self.optimizer.state_dict(),
            'training_step': self.training_step,
            'epsilon': self.epsilon,
            'total_episodes': self.total_episodes
        }, path)
        
        # Calculate metrics
        win_rate = (self.winning_trades / max(1, self.total_trades)) * 100
        avg_reward = self.total_reward / max(1, self.total_episodes)
        
        # Append to training log
        log_path = self.save_path / "training_log.txt"
        timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        log_entry = (
            f"[{timestamp}] "
            f"Model: {path.name} | "
            f"Steps: {self.training_step:,} | "
            f"Episodes: {self.total_episodes} | "
            f"Trades: {self.total_trades} | "
            f"Win Rate: {win_rate:.1f}% | "
            f"PnL: Rs.{self.total_pnl:,.0f} | "
            f"Avg Reward: {avg_reward:.2f} | "
            f"Epsilon: {self.epsilon:.4f}\n"
        )
        with open(log_path, 'a', encoding='utf-8') as f:
            f.write(log_entry)
        
        print(f"\n  💾 Model saved: {path.name} (step {self.training_step})")
        sys.stdout.flush()
        return path
    
    def load(self, path: str):
        checkpoint = torch.load(path, map_location=self.device)
        self.q_network.load_state_dict(checkpoint['q_network'])
        self.target_network.load_state_dict(checkpoint['target_network'])
        self.optimizer.load_state_dict(checkpoint['optimizer'])
        self.training_step = checkpoint['training_step']
        self.epsilon = checkpoint['epsilon']
        self.total_episodes = checkpoint.get('total_episodes', 0)
        self.last_save_step = self.training_step
        print(f"✓ Loaded checkpoint (step {self.training_step}, ε={self.epsilon:.3f})")
        sys.stdout.flush()


def load_config(path: str = None) -> Dict:
    if path is None:
        path = Path(__file__).parent / "training_config.yaml"
    with open(path, 'r') as f:
        return yaml.safe_load(f)


def main():
    parser = argparse.ArgumentParser(description='DQN Trading Training')
    parser.add_argument('--config', type=str, default=None)
    parser.add_argument('--epochs', type=int, default=None)
    parser.add_argument('--resume', type=str, default=None)
    parser.add_argument('--stocks-dir', type=str, default=None)
    args = parser.parse_args()
    
    config = load_config(args.config)
    
    if args.epochs:
        config['training']['epochs'] = args.epochs
    if args.stocks_dir:
        config['data']['stocks_dir'] = args.stocks_dir
    
    print("=" * 60)
    print("🚀 DQN MULTI-STOCK TRAINING (Streaming)")
    print("=" * 60)
    sys.stdout.flush()
    
    # Count stocks
    stocks_path = Path(config['data']['stocks_dir'])
    csv_files = list(stocks_path.glob("*.csv"))
    total_files = len(csv_files)
    print(f"📁 Found {total_files} CSV files in {stocks_path}")
    sys.stdout.flush()
    
    # Initialize trainer
    print("\n🔧 Initializing DQN trainer...")
    sys.stdout.flush()
    trainer = DQNTrainer(config)
    
    # Load checkpoint if exists
    latest = trainer.save_path / "dqn_latest.pt"
    if args.resume:
        trainer.load(args.resume)
    elif latest.exists():
        trainer.load(str(latest))
    
    # Training
    epochs = config['training']['epochs']
    print(f"\n📊 Training for {epochs} epoch(s)")
    print(f"   Batch size: {config['training']['batch_size']}")
    print(f"   Learning rate: {config['training']['learning_rate']}")
    print(f"   Save interval: {config['model']['save_interval']} steps")
    print()
    sys.stdout.flush()
    
    start_time = time.time()
    total_stocks_trained = 0
    total_trades = 0
    total_pnl = 0
    
    try:
        for epoch in range(epochs):
            print(f"\n{'='*60}")
            print(f"📈 EPOCH {epoch + 1}/{epochs}")
            print(f"{'='*60}")
            sys.stdout.flush()
            
            epoch_stats = []
            valid_count = 0
            skip_count = 0
            
            # Progress bar for this epoch
            pbar = tqdm(total=total_files, desc=f"Epoch {epoch+1}", unit="stock", 
                       dynamic_ncols=True, leave=True)
            
            for symbol, df in iter_stocks(config['data']['stocks_dir'], shuffle=True):
                valid_count += 1
                
                # Train on this stock
                result = trainer.train_on_stock(symbol, df, pbar)
                epoch_stats.append(result)
                
                total_stocks_trained += 1
                total_trades += result['trades']
                total_pnl += result['pnl']
                
                pbar.update(1)
            
            # Count skipped
            skip_count = total_files - valid_count
            pbar.close()
            
            # Epoch summary
            if epoch_stats:
                avg_reward = np.mean([s['reward'] for s in epoch_stats])
                avg_win = np.mean([s['win_rate'] for s in epoch_stats])
                epoch_pnl = sum([s['pnl'] for s in epoch_stats])
                epoch_trades = sum([s['trades'] for s in epoch_stats])
                
                print(f"\n📊 Epoch {epoch+1} Summary:")
                print(f"   Valid stocks: {valid_count}, Skipped: {skip_count}")
                print(f"   Avg Reward: {avg_reward:.2f}")
                print(f"   Total Trades: {epoch_trades}")
                print(f"   Avg Win Rate: {avg_win:.1f}%")
                print(f"   Epoch PnL: ₹{epoch_pnl:,.0f}")
                print(f"   Training Steps: {trainer.training_step:,}")
                print(f"   Epsilon: {trainer.epsilon:.4f}")
                print(f"   Buffer: {len(trainer.buffer):,}")
                sys.stdout.flush()
    
    except KeyboardInterrupt:
        print("\n\n⚠️ Training interrupted!")
    
    finally:
        trainer.save("final")
        elapsed = time.time() - start_time
        
        print(f"\n{'='*60}")
        print("✅ TRAINING COMPLETE")
        print(f"{'='*60}")
        print(f"   Duration: {elapsed/60:.1f} minutes")
        print(f"   Stocks trained: {total_stocks_trained}")
        print(f"   Total trades: {total_trades}")
        print(f"   Total PnL: ₹{total_pnl:,.0f}")
        print(f"   Training steps: {trainer.training_step:,}")
        print(f"   Final epsilon: {trainer.epsilon:.4f}")
        print(f"   Model saved to: {trainer.save_path}")
        sys.stdout.flush()


if __name__ == "__main__":
    main()
