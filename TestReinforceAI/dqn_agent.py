"""
Deep Q-Network (DQN) Agent for trading.
Implements Double DQN with experience replay.
"""

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F
from typing import Tuple, Optional
import random

from config import config
from replay_buffer import ReplayBuffer


class QNetwork(nn.Module):
    """Neural network for Q-value approximation."""
    
    def __init__(self, state_dim: int, action_dim: int, hidden_layers: list = None):
        """
        Initialize Q-network.
        
        Args:
            state_dim: Dimension of state space.
            action_dim: Number of actions.
            hidden_layers: List of hidden layer sizes.
        """
        super().__init__()
        
        if hidden_layers is None:
            hidden_layers = config.rl.hidden_layers
        
        layers = []
        prev_dim = state_dim
        
        for hidden_dim in hidden_layers:
            layers.append(nn.Linear(prev_dim, hidden_dim))
            layers.append(nn.ReLU())
            layers.append(nn.LayerNorm(hidden_dim))
            prev_dim = hidden_dim
        
        layers.append(nn.Linear(prev_dim, action_dim))
        
        self.network = nn.Sequential(*layers)
        
        # Initialize weights
        self._init_weights()
    
    def _init_weights(self):
        """Initialize network weights."""
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass."""
        return self.network(x)


class DQNAgent:
    """
    Double DQN Agent with experience replay.
    
    Features:
    - Double DQN to reduce overestimation
    - Soft target network updates
    - Epsilon-greedy exploration
    - Experience replay
    """
    
    def __init__(
        self,
        state_dim: int,
        action_dim: int,
        device: str = None
    ):
        """
        Initialize DQN agent.
        
        Args:
            state_dim: Dimension of state space.
            action_dim: Number of actions.
            device: Device to use ('cuda' or 'cpu').
        """
        self.state_dim = state_dim
        self.action_dim = action_dim
        self.device = device or ('cuda' if torch.cuda.is_available() else 'cpu')
        
        # Configuration
        self.gamma = config.rl.gamma
        self.epsilon = config.rl.epsilon_start
        self.epsilon_end = config.rl.epsilon_end
        self.epsilon_decay = config.rl.epsilon_decay
        self.tau = config.rl.tau
        self.batch_size = config.rl.batch_size
        
        # Networks
        self.q_network = QNetwork(state_dim, action_dim).to(self.device)
        self.target_network = QNetwork(state_dim, action_dim).to(self.device)
        self.target_network.load_state_dict(self.q_network.state_dict())
        self.target_network.eval()
        
        # Optimizer
        self.optimizer = optim.Adam(
            self.q_network.parameters(),
            lr=config.rl.learning_rate
        )
        
        # Replay buffer
        self.replay_buffer = ReplayBuffer(config.rl.replay_buffer_size)
        
        # Training stats
        self.training_step = 0
        self.losses = []
    
    def select_action(self, state: np.ndarray, training: bool = True) -> int:
        """
        Select action using epsilon-greedy policy.
        
        Args:
            state: Current state observation.
            training: If True, use exploration. If False, use greedy.
            
        Returns:
            Selected action index.
        """
        if training and random.random() < self.epsilon:
            return random.randint(0, self.action_dim - 1)
        
        with torch.no_grad():
            state_tensor = torch.FloatTensor(state).unsqueeze(0).to(self.device)
            q_values = self.q_network(state_tensor)
            return q_values.argmax(dim=1).item()
    
    def get_q_values(self, state: np.ndarray) -> np.ndarray:
        """
        Get Q-values for a state.
        
        Args:
            state: Current state observation.
            
        Returns:
            Array of Q-values for each action.
        """
        with torch.no_grad():
            state_tensor = torch.FloatTensor(state).unsqueeze(0).to(self.device)
            q_values = self.q_network(state_tensor)
            return q_values.cpu().numpy()[0]
    
    def store_transition(
        self,
        state: np.ndarray,
        action: int,
        reward: float,
        next_state: np.ndarray,
        done: bool
    ):
        """Store transition in replay buffer."""
        self.replay_buffer.push(state, action, reward, next_state, done)
    
    def train_step(self) -> Optional[float]:
        """
        Perform one training step.
        
        Returns:
            Loss value if training occurred, None otherwise.
        """
        if not self.replay_buffer.is_ready(self.batch_size):
            return None
        
        # Sample batch
        states, actions, rewards, next_states, dones = self.replay_buffer.sample(
            self.batch_size
        )
        
        # Convert to tensors
        states = torch.FloatTensor(states).to(self.device)
        actions = torch.LongTensor(actions).to(self.device)
        rewards = torch.FloatTensor(rewards).to(self.device)
        next_states = torch.FloatTensor(next_states).to(self.device)
        dones = torch.FloatTensor(dones).to(self.device)
        
        # Current Q values
        current_q_values = self.q_network(states).gather(1, actions.unsqueeze(1))
        
        # Double DQN: use online network to select action, target network to evaluate
        with torch.no_grad():
            next_actions = self.q_network(next_states).argmax(dim=1, keepdim=True)
            next_q_values = self.target_network(next_states).gather(1, next_actions)
            target_q_values = rewards.unsqueeze(1) + (
                self.gamma * next_q_values * (1 - dones.unsqueeze(1))
            )
        
        # Compute loss
        loss = F.smooth_l1_loss(current_q_values, target_q_values)
        
        # Optimize
        self.optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(self.q_network.parameters(), 1.0)
        self.optimizer.step()
        
        # Soft update target network
        self._soft_update_target()
        
        # Decay epsilon
        self.epsilon = max(self.epsilon_end, self.epsilon * self.epsilon_decay)
        
        self.training_step += 1
        loss_value = loss.item()
        self.losses.append(loss_value)
        
        return loss_value
    
    def _soft_update_target(self):
        """Soft update target network weights."""
        for target_param, local_param in zip(
            self.target_network.parameters(),
            self.q_network.parameters()
        ):
            target_param.data.copy_(
                self.tau * local_param.data + (1.0 - self.tau) * target_param.data
            )
    
    def save(self, path: str):
        """Save model weights."""
        torch.save({
            'q_network': self.q_network.state_dict(),
            'target_network': self.target_network.state_dict(),
            'optimizer': self.optimizer.state_dict(),
            'epsilon': self.epsilon,
            'training_step': self.training_step
        }, path)
    
    def load(self, path: str):
        """Load model weights."""
        checkpoint = torch.load(path, map_location=self.device)
        self.q_network.load_state_dict(checkpoint['q_network'])
        self.target_network.load_state_dict(checkpoint['target_network'])
        self.optimizer.load_state_dict(checkpoint['optimizer'])
        self.epsilon = checkpoint['epsilon']
        self.training_step = checkpoint['training_step']
    
    def get_confidence(self, state: np.ndarray) -> float:
        """
        Get confidence score for current decision.
        Based on the difference between best and second-best Q-values.
        
        Returns:
            Confidence score between 0 and 1.
        """
        q_values = self.get_q_values(state)
        sorted_q = np.sort(q_values)[::-1]
        
        # Confidence based on gap between best and second-best
        if len(sorted_q) >= 2:
            gap = sorted_q[0] - sorted_q[1]
            # Sigmoid-like normalization
            confidence = 1 / (1 + np.exp(-gap))
        else:
            confidence = 0.5
        
        return confidence


class HeuristicAgent:
    """
    Simple rule-based agent for baseline comparison.
    Uses technical indicators for trading decisions.
    More aggressive version for visible trades.
    """
    
    def __init__(self):
        """Initialize heuristic agent."""
        self.action_dim = 3
        self.bars_since_entry = 0
        self.last_action = 0
    
    def select_action(self, state: np.ndarray, training: bool = True, info: dict = None) -> int:
        """
        Select action based on aggressive rules.
        
        Uses RSI, trend, and MACD from last observation.
        More aggressive to generate visible trades.
        """
        # Extract last bar's features from state
        # State is flattened: 16 features per bar * lookback_window
        features_per_bar = 16
        last_bar_start = len(state) - features_per_bar
        
        if last_bar_start < 0:
            return 0  # HOLD
        
        # Feature indices in each bar (from trading_env.py):
        # 0-4: OHLCV normalized
        # 5: sma_short, 6: sma_long, 7: RSI
        # 8: MACD, 9: MACD signal, 10: MACD hist
        # 11: trend (-0.5, 0, 0.5)
        # 12: has_position (0 or 1)
        
        rsi_normalized = state[last_bar_start + 7]
        macd_hist = state[last_bar_start + 10]
        trend = state[last_bar_start + 11]
        has_position = state[last_bar_start + 12]
        
        # Convert RSI back to original scale (approximately)
        rsi = (rsi_normalized * 50) + 50
        
        if has_position == 0:
            # No position - AGGRESSIVE buy signals
            self.bars_since_entry = 0
            
            # Strong buy: Uptrend + oversold
            if trend > 0 and rsi < 45:
                return 2  # BUY_NORMAL
            
            # Moderate buy: Uptrend + MACD positive
            if trend > 0 and macd_hist > 0:
                return 2  # BUY_NORMAL
            
            # Weak buy: Any uptrend with 60% chance
            if trend > 0:
                return 2 if random.random() < 0.6 else 0  # BUY_NORMAL
            
            # Sideways with oversold - try to catch bounce
            if trend == 0 and rsi < 35:
                return 2  # BUY_NORMAL
            
            # Random entry 10% of time for testing
            if random.random() < 0.1:
                return 2  # BUY_NORMAL
                
        else:
            # Has position - track holding time
            self.bars_since_entry += 1
            
            # Quick exit on overbought
            if rsi > 65:
                return 5  # SELL_NORMAL
            
            # Exit on downtrend
            if trend < 0:
                return 5  # SELL_NORMAL
            
            # Exit if MACD turns negative
            if macd_hist < -0.1:
                return 5  # SELL_NORMAL
            
            # Time-based exit: sell after 20 bars if not profitable looking
            if self.bars_since_entry > 20 and rsi > 55:
                return 5  # SELL_NORMAL
            
            # Random exit 5% for testing
            if random.random() < 0.05:
                return 5  # SELL_NORMAL
        
        return 0  # HOLD
    
    def get_q_values(self, state: np.ndarray) -> np.ndarray:
        """Return dummy Q-values for compatibility (7 actions)."""
        return np.array([0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0])
    
    def get_confidence(self, state: np.ndarray) -> float:
        """Return fixed confidence."""
        return 0.5


if __name__ == "__main__":
    # Test the DQN agent
    state_dim = 16 * 20  # 16 features * 20 lookback
    action_dim = 3
    
    agent = DQNAgent(state_dim, action_dim)
    print(f"Device: {agent.device}")
    print(f"Network: {agent.q_network}")
    
    # Test with random state
    state = np.random.randn(state_dim).astype(np.float32)
    action = agent.select_action(state)
    q_values = agent.get_q_values(state)
    
    print(f"\nTest state action: {action}")
    print(f"Q-values: {q_values}")
    print(f"Confidence: {agent.get_confidence(state):.2f}")
