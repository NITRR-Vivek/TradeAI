"""
Trading metrics panel for displaying performance statistics.
Shows real-time portfolio value, returns, and trade statistics.
Uses tk.Frame for reliable background colors.
"""

import tkinter as tk
from tkinter import ttk
from typing import Dict, Any
from config import config


class MetricsPanel(tk.Frame):
    """
    Panel displaying trading performance metrics.
    Uses tk.Frame for reliable dark theme backgrounds.
    """
    
    # Fixed width for value labels
    VALUE_WIDTH = 12
    
    def __init__(self, parent, **kwargs):
        """Initialize metrics panel."""
        self.cfg = config.ui
        
        # Use tk.Frame for reliable bg color
        super().__init__(parent, bg=self.cfg.panel_bg, **kwargs)
        
        # Create sections
        self._create_sections()
        
        # Initialize with defaults
        self.update_metrics({})
    
    def _create_header(self, parent, text: str):
        """Create a section header."""
        header = tk.Label(
            parent,
            text=text,
            bg=self.cfg.accent_color,
            fg='#1e1e2e',
            font=('Segoe UI', 10, 'bold'),
            anchor='w',
            padx=10,
            pady=4
        )
        header.pack(fill=tk.X, pady=(0, 5))
        return header
    
    def _create_metric_row(self, parent, label_text: str):
        """Create a label-value pair."""
        frame = tk.Frame(parent, bg=self.cfg.panel_bg)
        
        label = tk.Label(
            frame,
            text=label_text,
            bg=self.cfg.panel_bg,
            fg='#888888',
            font=('Segoe UI', 9),
            anchor='w'
        )
        label.pack(side=tk.LEFT)
        
        value = tk.Label(
            frame,
            text="--",
            bg=self.cfg.panel_bg,
            fg='#ffffff',
            font=('Consolas', 10, 'bold'),
            width=self.VALUE_WIDTH,
            anchor='e'
        )
        value.pack(side=tk.RIGHT)
        
        return frame, value
    
    def _create_sections(self):
        """Create all metric sections."""
        # Main container
        container = tk.Frame(self, bg=self.cfg.panel_bg)
        container.pack(fill=tk.BOTH, expand=True, padx=8, pady=8)
        
        # === PORTFOLIO SECTION ===
        self._create_header(container, "📊 PORTFOLIO")
        
        port_frame = tk.Frame(container, bg=self.cfg.panel_bg)
        port_frame.pack(fill=tk.X, pady=(0, 5))
        
        # Capital label
        tk.Label(
            port_frame, text="Capital",
            bg=self.cfg.panel_bg, fg='#888888',
            font=('Segoe UI', 9)
        ).pack(fill=tk.X)
        
        # Portfolio value (large) - this IS the capital
        self.portfolio_display = tk.Label(
            port_frame,
            text="₹1,00,000",
            bg=self.cfg.panel_bg,
            fg='#ffffff',
            font=('Consolas', 18, 'bold'),
            anchor='center'
        )
        self.portfolio_display.pack(fill=tk.X, pady=2)
        
        # Return (large)
        self.return_display = tk.Label(
            port_frame,
            text="+0.00%",
            bg=self.cfg.panel_bg,
            fg=self.cfg.bullish_color,
            font=('Consolas', 14, 'bold'),
            anchor='center'
        )
        self.return_display.pack(fill=tk.X)
        
        # Separator
        tk.Frame(container, bg='#444444', height=1).pack(fill=tk.X, pady=8)
        
        # === PERFORMANCE SECTION ===
        self._create_header(container, "📈 PERFORMANCE")
        
        perf_frame = tk.Frame(container, bg=self.cfg.panel_bg)
        perf_frame.pack(fill=tk.X, pady=(0, 5))
        
        frame, self.winrate_value = self._create_metric_row(perf_frame, "Win Rate")
        frame.pack(fill=tk.X, pady=2)
        
        frame, self.pf_value = self._create_metric_row(perf_frame, "Profit Factor")
        frame.pack(fill=tk.X, pady=2)
        
        frame, self.drawdown_value = self._create_metric_row(perf_frame, "Max Drawdown")
        frame.pack(fill=tk.X, pady=2)
        
        frame, self.sharpe_value = self._create_metric_row(perf_frame, "Sharpe Ratio")
        frame.pack(fill=tk.X, pady=2)
        
        # Separator
        tk.Frame(container, bg='#444444', height=1).pack(fill=tk.X, pady=8)
        
        # === TRADES SECTION ===
        self._create_header(container, "💹 TRADES")
        
        trade_frame = tk.Frame(container, bg=self.cfg.panel_bg)
        trade_frame.pack(fill=tk.X, pady=(0, 5))
        
        frame, self.trades_value = self._create_metric_row(trade_frame, "Total Trades")
        frame.pack(fill=tk.X, pady=2)
        
        frame, self.wins_value = self._create_metric_row(trade_frame, "Wins")
        frame.pack(fill=tk.X, pady=2)
        
        frame, self.losses_value = self._create_metric_row(trade_frame, "Losses")
        frame.pack(fill=tk.X, pady=2)
        
        frame, self.avg_pnl_value = self._create_metric_row(trade_frame, "Avg P&L")
        frame.pack(fill=tk.X, pady=2)
        
        # Separator
        tk.Frame(container, bg='#444444', height=1).pack(fill=tk.X, pady=8)
        
        # === DQN TRAINING SECTION ===
        self._create_header(container, "🧠 DQN TRAINING")
        
        self.training_frame = tk.Frame(container, bg=self.cfg.panel_bg)
        self.training_frame.pack(fill=tk.X, pady=(0, 5))
        
        frame, self.epsilon_value = self._create_metric_row(self.training_frame, "Epsilon")
        frame.pack(fill=tk.X, pady=1)
        
        frame, self.training_steps_value = self._create_metric_row(self.training_frame, "Train Steps")
        frame.pack(fill=tk.X, pady=1)
        
        frame, self.loss_value = self._create_metric_row(self.training_frame, "Loss")
        frame.pack(fill=tk.X, pady=1)
        
        frame, self.buffer_value = self._create_metric_row(self.training_frame, "Buffer Size")
        frame.pack(fill=tk.X, pady=1)
        
        frame, self.ep_reward_value = self._create_metric_row(self.training_frame, "Ep Reward")
        frame.pack(fill=tk.X, pady=1)
    
    def update_metrics(self, metrics: Dict[str, Any]):
        """Update all displayed metrics."""
        # Portfolio section
        capital = metrics.get('capital', 100000)
        portfolio = metrics.get('portfolio_value', capital)
        total_return = metrics.get('total_return', 0)
        
        self.portfolio_display.configure(text=f"₹{portfolio:,.0f}")
        
        return_color = self.cfg.bullish_color if total_return >= 0 else self.cfg.bearish_color
        return_text = f"{'+' if total_return >= 0 else ''}{total_return:.2f}%"
        self.return_display.configure(text=return_text, fg=return_color)
        
        # Performance section
        win_rate = metrics.get('win_rate', 0)
        profit_factor = metrics.get('profit_factor', 0)
        max_dd = metrics.get('max_drawdown', 0)
        sharpe = metrics.get('sharpe_ratio', 0)
        
        self.winrate_value.configure(text=f"{win_rate:>10.1f}%")
        
        pf_text = f"{profit_factor:>10.2f}" if profit_factor != float('inf') else "∞".rjust(10)
        self.pf_value.configure(text=pf_text)
        
        dd_color = self.cfg.bearish_color if max_dd > 5 else '#ffffff'
        self.drawdown_value.configure(text=f"{max_dd:>10.2f}%", fg=dd_color)
        
        self.sharpe_value.configure(text=f"{sharpe:>10.2f}")
        
        # Trade section
        self.trades_value.configure(text=f"{metrics.get('total_trades', 0):>10}")
        
        wins = metrics.get('winning_trades', 0)
        self.wins_value.configure(text=f"{wins:>10}", fg=self.cfg.bullish_color)
        
        losses = metrics.get('losing_trades', 0)
        self.losses_value.configure(text=f"{losses:>10}", fg=self.cfg.bearish_color)
        
        avg_pnl = metrics.get('avg_pnl', 0)
        avg_color = self.cfg.bullish_color if avg_pnl >= 0 else self.cfg.bearish_color
        self.avg_pnl_value.configure(text=f"₹{avg_pnl:>+9,.0f}", fg=avg_color)
        
        # DQN Training section - always show values
        epsilon = metrics.get('epsilon', 1.0)
        training_steps = metrics.get('training_steps', 0)
        loss = metrics.get('loss', 0)
        buffer_size = metrics.get('buffer_size', 0)
        ep_reward = metrics.get('episode_reward', 0)
        
        self.epsilon_value.configure(text=f"{epsilon:>10.4f}")
        self.training_steps_value.configure(text=f"{training_steps:>10,}")
        self.loss_value.configure(text=f"{loss:>10.6f}")
        self.buffer_value.configure(text=f"{buffer_size:>10,}")
        
        reward_color = self.cfg.bullish_color if ep_reward >= 0 else self.cfg.bearish_color
        self.ep_reward_value.configure(text=f"{ep_reward:>+10.2f}", fg=reward_color)


class AIDecisionBar(tk.Frame):
    """Horizontal bar showing current AI decision and status in single centered line."""
    
    def __init__(self, parent, **kwargs):
        """Initialize AI decision bar."""
        self.cfg = config.ui
        
        super().__init__(parent, bg=self.cfg.panel_bg, **kwargs)
        
        # Single centered container
        self.content_label = tk.Label(
            self,
            text="AI: HOLD   Conf: 50%   Trend: SIDEWAYS   Position: FLAT   Unrealized: ₹0",
            bg=self.cfg.panel_bg,
            fg=self.cfg.fg_color,
            font=('Consolas', 10),
            anchor='center'
        )
        self.content_label.pack(expand=True, fill=tk.X, pady=5)
        
        # Store current values for coloring
        self.current_decision = "HOLD"
        self.current_regime = 0
        self.current_position = 0
        self.current_pnl = 0
    
    def update(
        self,
        decision: str = "HOLD",
        confidence: float = 0.5,
        regime: int = 0,
        position: int = 0,
        unrealized_pnl: float = 0
    ):
        """Update the decision bar display."""
        self.current_decision = decision
        self.current_regime = regime
        self.current_position = position
        self.current_pnl = unrealized_pnl
        
        regime_text = {1: 'UPTREND', -1: 'DOWNTREND', 0: 'SIDEWAYS'}
        pos_text = f"{position}sh" if position > 0 else "FLAT"
        
        # Build single line text
        text = f"AI: {decision}   Conf: {confidence*100:.0f}%   Trend: {regime_text.get(regime, 'UNKNOWN')}   Position: {pos_text}   Unrealized: ₹{unrealized_pnl:+,.0f}"
        
        # Determine dominant color based on decision
        decision_colors = {
            'BUY': self.cfg.long_color,
            'SELL': self.cfg.short_color,
            'HOLD': self.cfg.fg_color
        }
        color = decision_colors.get(decision, self.cfg.fg_color)
        
        self.content_label.configure(text=text, fg=color)



if __name__ == "__main__":
    root = tk.Tk()
    root.title("Metrics Panel Test")
    root.geometry("300x700")
    root.configure(bg=config.ui.bg_color)
    
    panel = MetricsPanel(root, width=280)
    panel.pack(fill=tk.BOTH, expand=True)
    panel.pack_propagate(False)
    
    panel.update_metrics({
        'capital': 98500,
        'portfolio_value': 105234,
        'total_return': 5.23,
        'win_rate': 60.5,
        'profit_factor': 1.5,
        'max_drawdown': 3.2,
        'sharpe_ratio': 1.25,
        'total_trades': 25,
        'winning_trades': 15,
        'losing_trades': 10,
        'avg_pnl': 234,
        'decision': 'BUY',
        'confidence': 0.87,
        'regime': 1,
        'position': 100
    })
    
    root.mainloop()
