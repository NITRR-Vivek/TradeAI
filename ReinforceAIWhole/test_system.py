"""
Quick test script to verify all components work.
Run this before starting the main application.
"""

import sys
from pathlib import Path

# Add current directory to path
sys.path.insert(0, str(Path(__file__).parent))

def test_imports():
    """Test that all modules can be imported."""
    print("Testing imports...")
    
    try:
        from config import config
        print("  ✓ config.py")
    except ImportError as e:
        print(f"  ✗ config.py: {e}")
        return False
    
    try:
        from data_loader import DataLoader, load_adanitrans_data
        print("  ✓ data_loader.py")
    except ImportError as e:
        print(f"  ✗ data_loader.py: {e}")
        return False
    
    try:
        from indicators import TechnicalIndicators
        print("  ✓ indicators.py")
    except ImportError as e:
        print(f"  ✗ indicators.py: {e}")
        return False
    
    try:
        from replay_buffer import ReplayBuffer
        print("  ✓ replay_buffer.py")
    except ImportError as e:
        print(f"  ✗ replay_buffer.py: {e}")
        return False
    
    try:
        from trading_env import TradingEnv
        print("  ✓ trading_env.py")
    except ImportError as e:
        print(f"  ✗ trading_env.py: {e}")
        return False
    
    try:
        from dqn_agent import DQNAgent, HeuristicAgent
        print("  ✓ dqn_agent.py")
    except ImportError as e:
        print(f"  ✗ dqn_agent.py: {e}")
        return False
    
    return True


def test_data_loading():
    """Test data loading."""
    print("\nTesting data loading...")
    
    from data_loader import load_adanitrans_data
    
    loader = load_adanitrans_data()
    print(f"  ✓ Loaded {loader.total_bars:,} bars")
    print(f"  ✓ Date range: {loader.date_range[0]} to {loader.date_range[1]}")
    
    # Check data structure
    sample = loader.get_bar(100)
    print(f"  ✓ Sample bar columns: {list(sample.index)}")
    
    return True


def test_indicators():
    """Test indicator calculations."""
    print("\nTesting indicators...")
    
    from data_loader import load_adanitrans_data
    from indicators import TechnicalIndicators
    
    loader = load_adanitrans_data()
    df = loader.get_bars(0, 100)
    
    indicators = TechnicalIndicators()
    df_with_indicators = indicators.calculate_all(df)
    
    print(f"  ✓ Calculated {len(df_with_indicators.columns)} columns")
    print(f"  ✓ Indicators: {[c for c in df_with_indicators.columns if c not in ['open', 'high', 'low', 'close', 'volume']]}")
    
    return True


def test_environment():
    """Test trading environment."""
    print("\nTesting trading environment...")
    
    from data_loader import load_adanitrans_data
    from trading_env import TradingEnv, Action
    
    loader = load_adanitrans_data()
    env = TradingEnv(loader)
    
    obs, info = env.reset()
    print(f"  ✓ Observation shape: {obs.shape}")
    print(f"  ✓ Action space: {env.action_space}")
    
    # Take a few random actions
    total_reward = 0
    for i in range(50):
        action = env.action_space.sample()
        obs, reward, terminated, truncated, info = env.step(action)
        total_reward += reward
        if terminated:
            break
    
    print(f"  ✓ Ran 50 steps, total reward: {total_reward:.4f}")
    
    stats = env.get_trade_statistics()
    print(f"  ✓ Trades executed: {stats['total_trades']}")
    
    return True


def test_agent():
    """Test DQN agent."""
    print("\nTesting DQN agent...")
    
    import numpy as np
    from dqn_agent import DQNAgent, HeuristicAgent
    
    state_dim = 16 * 20  # 16 features * 20 lookback
    action_dim = 3
    
    # Test heuristic agent
    heuristic = HeuristicAgent()
    state = np.random.randn(state_dim).astype(np.float32)
    action = heuristic.select_action(state)
    print(f"  ✓ Heuristic agent action: {action}")
    
    # Test DQN agent
    agent = DQNAgent(state_dim, action_dim)
    action = agent.select_action(state, training=False)
    q_values = agent.get_q_values(state)
    confidence = agent.get_confidence(state)
    
    print(f"  ✓ DQN agent action: {action}")
    print(f"  ✓ Q-values: [{q_values[0]:.3f}, {q_values[1]:.3f}, {q_values[2]:.3f}]")
    print(f"  ✓ Confidence: {confidence:.2f}")
    
    return True


def test_ui_components():
    """Test UI component imports (without actually creating windows)."""
    print("\nTesting UI component imports...")
    
    try:
        import tkinter as tk
        print("  ✓ tkinter available")
    except ImportError:
        print("  ✗ tkinter not available")
        return False
    
    try:
        import matplotlib
        print("  ✓ matplotlib available")
    except ImportError:
        print("  ✗ matplotlib not available")
        return False
    
    try:
        import mplfinance
        print("  ✓ mplfinance available")
    except ImportError:
        print("  ✗ mplfinance not available")
        return False
    
    try:
        from chart_widget import ChartWidget
        from metrics_panel import MetricsPanel
        from control_panel import ControlPanel
        print("  ✓ UI widgets importable")
    except ImportError as e:
        print(f"  ✗ UI widgets import failed: {e}")
        return False
    
    return True


def main():
    """Run all tests."""
    print("=" * 50)
    print("RL Trading System - Component Tests")
    print("=" * 50)
    
    all_passed = True
    
    if not test_imports():
        all_passed = False
        print("\n⚠ Import tests failed. Cannot continue.")
        return
    
    if not test_data_loading():
        all_passed = False
    
    if not test_indicators():
        all_passed = False
    
    if not test_environment():
        all_passed = False
    
    if not test_agent():
        all_passed = False
    
    if not test_ui_components():
        all_passed = False
    
    print("\n" + "=" * 50)
    if all_passed:
        print("✓ All tests passed! Ready to run main_app.py")
    else:
        print("✗ Some tests failed. Check output above.")
    print("=" * 50)
    
    return all_passed


if __name__ == "__main__":
    success = main()
    sys.exit(0 if success else 1)
