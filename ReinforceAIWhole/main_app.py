"""
Main application entry point for RL Trading System.
Creates and manages the complete Tkinter UI with stock selection.
"""

import tkinter as tk
from tkinter import ttk, messagebox
import sys
from pathlib import Path

# Add current directory to path for imports
sys.path.insert(0, str(Path(__file__).parent))

from config import config
from data_loader import load_stock_data
from chart_widget import ChartWidget
from metrics_panel import MetricsPanel, AIDecisionBar
from control_panel import ControlPanel
from stock_selector import StockSelector
from trading_controller import TradingController


class TradingApp:
    """
    Main application class for the RL Trading System.
    
    Creates and manages:
    - Stock selector dropdown
    - Candlestick chart with signals
    - Metrics panel
    - Control panel
    - Trading controller
    """
    
    # Default stock to load
    DEFAULT_STOCK = "AXISBANK"
    
    def __init__(self):
        """Initialize the application."""
        # Create main window
        self.root = tk.Tk()
        self.root.title(config.ui.window_title)
        self.root.geometry(f"{config.ui.window_width}x{config.ui.window_height}")
        self.root.configure(bg=config.ui.bg_color)
        
        # Set minimum size
        self.root.minsize(1000, 600)
        
        # Configure grid weights
        self.root.columnconfigure(0, weight=3)  # Chart column
        self.root.columnconfigure(1, weight=0)  # Metrics column (fixed width)
        self.root.rowconfigure(0, weight=0)     # Stock selector (fixed height)
        self.root.rowconfigure(1, weight=1)     # Main content
        self.root.rowconfigure(2, weight=0)     # AI bar (fixed height)
        self.root.rowconfigure(3, weight=0)     # Control panel (fixed height)
        
        # Current stock name
        self.current_stock = self.DEFAULT_STOCK
        
        # Loading state
        self.is_loading = False
        
        # Create UI components (including stock selector)
        self._create_ui()
        
        # Load initial data
        self._load_data(self.current_stock)
        
        # Create controller
        self._create_controller()
        
        # Bind events
        self._bind_events()
        
        # Initial update
        self._initial_update()
    
    def _load_data(self, stock_name: str):
        """Load trading data for a stock."""
        try:
            self.data_loader = load_stock_data(stock_name)
            self.current_stock = stock_name
            print(f"Loaded {self.data_loader.total_bars} bars for {stock_name}")
            
            # Update window title
            self.root.title(f"{config.ui.window_title} - {stock_name}")
            
        except Exception as e:
            messagebox.showerror("Data Error", f"Failed to load {stock_name}: {e}")
            raise
    
    def _create_ui(self):
        """Create all UI components."""
        # Top bar with stock selector and agent selector
        top_bar = ttk.Frame(self.root)
        top_bar.grid(row=0, column=0, columnspan=2, sticky='ew', padx=5, pady=5)
        
        # Stock selector
        self.stock_selector = StockSelector(
            top_bar,
            on_stock_change=self._on_stock_change
        )
        self.stock_selector.pack(side=tk.LEFT)
        
        # Separator
        ttk.Label(top_bar, text="  |  ", foreground='#666666').pack(side=tk.LEFT)
        
        # Agent selector
        agent_frame = ttk.Frame(top_bar)
        agent_frame.pack(side=tk.LEFT, padx=5)
        
        ttk.Label(
            agent_frame, text="Agent:",
            foreground=config.ui.fg_color,
            font=('Segoe UI', 9)
        ).pack(side=tk.LEFT, padx=(0, 5))
        
        self.agent_var = tk.StringVar(value="Heuristic Baseline")
        self.agent_dropdown = ttk.Combobox(
            agent_frame,
            textvariable=self.agent_var,
            values=["Heuristic Baseline", "DQN (Training)"],
            state='readonly',
            width=18
        )
        self.agent_dropdown.pack(side=tk.LEFT)
        self.agent_dropdown.bind('<<ComboboxSelected>>', self._on_agent_change)
        
        # Loading indicator
        self.loading_label = ttk.Label(
            top_bar,
            text="",
            foreground=config.ui.accent_color,
            background=config.ui.panel_bg,
            font=('Segoe UI', 9)
        )
        self.loading_label.pack(side=tk.LEFT, padx=20)
        
        # Main content frame (chart + metrics)
        content_frame = tk.Frame(self.root, bg=config.ui.bg_color)
        content_frame.grid(row=1, column=0, columnspan=2, sticky='nsew', padx=5, pady=5)
        content_frame.columnconfigure(0, weight=1)
        content_frame.columnconfigure(1, weight=0, minsize=280)
        content_frame.rowconfigure(0, weight=1)
        
        # Chart widget
        self.chart = ChartWidget(content_frame)
        self.chart.grid(row=0, column=0, sticky='nsew', padx=(0, 8))
        
        # Metrics panel - with fixed width frame wrapper
        metrics_wrapper = tk.Frame(content_frame, bg=config.ui.panel_bg, width=280)
        metrics_wrapper.grid(row=0, column=1, sticky='nsew')
        metrics_wrapper.grid_propagate(False)
        
        self.metrics = MetricsPanel(metrics_wrapper)
        self.metrics.pack(fill=tk.BOTH, expand=True)
        
        # AI Decision bar
        self.ai_bar = AIDecisionBar(self.root)
        self.ai_bar.grid(row=2, column=0, columnspan=2, sticky='ew', padx=5)
        
        # Control panel
        self.controls = ControlPanel(
            self.root,
            on_play=self._on_play,
            on_pause=self._on_pause,
            on_reset=self._on_reset,
            on_speed_change=self._on_speed_change
        )
        self.controls.grid(row=3, column=0, columnspan=2, sticky='ew', padx=5, pady=5)
    
    def _create_controller(self, preserve_dqn: bool = False):
        """Create trading controller with current agent type."""
        use_heuristic = self.agent_var.get() == "Heuristic Baseline"
        
        # Get existing DQN agent if preserving
        existing_dqn = None
        if preserve_dqn and hasattr(self, 'dqn_agent'):
            existing_dqn = self.dqn_agent
        
        self.controller = TradingController(
            self.data_loader,
            on_update=self._on_controller_update,
            on_trade=self._on_trade,
            use_heuristic=use_heuristic,
            existing_dqn_agent=existing_dqn
        )
        
        # Keep reference to DQN agent for persistence
        if not use_heuristic:
            self.dqn_agent = self.controller.agent
        
        # Set chart data
        self.chart.set_data(self.controller.get_data_for_chart())
        
        # Set initial progress
        self.controls.set_total_bars(self.controller.get_total_steps())
    
    def _on_stock_change(self, stock_name: str):
        """Handle stock selection change."""
        if stock_name == self.current_stock or self.is_loading:
            return
        
        self.is_loading = True
        self.loading_label.configure(text=f"Loading {stock_name}...")
        self.root.update()
        
        try:
            # Stop current simulation
            if hasattr(self, 'controller'):
                self.controller.stop()
            
            # Load new stock data
            self._load_data(stock_name)
            
            # Recreate controller with new data (preserve DQN agent)
            self._create_controller(preserve_dqn=True)
            
            # Reset UI
            self.chart.signals = []
            self._initial_update()
            
            self.loading_label.configure(
                text=f"Loaded {self.data_loader.total_bars:,} bars"
            )
            
            # Clear loading text after 3 seconds
            self.root.after(3000, lambda: self.loading_label.configure(text=""))
            
        except Exception as e:
            messagebox.showerror("Error", f"Failed to load {stock_name}: {e}")
            self.loading_label.configure(text="")
        finally:
            self.is_loading = False
    
    def _bind_events(self):
        """Bind keyboard and window events."""
        self.root.bind('<space>', lambda e: self._toggle_play())
        self.root.bind('<r>', lambda e: self._on_reset())
        self.root.bind('<Escape>', lambda e: self._on_pause())
        self.root.protocol("WM_DELETE_WINDOW", self._on_close)
    
    def _on_agent_change(self, event=None):
        """Handle agent type selection change."""
        agent_type = self.agent_var.get()
        
        # Stop current simulation
        if hasattr(self, 'controller'):
            self.controller.stop()
        
        # Recreate controller with new agent type (preserve DQN if switching back)
        self._create_controller(preserve_dqn=True)
        
        # Reset chart signals but keep DQN training data
        self.chart.signals = []
        self.chart.trade_boxes = []
        self._initial_update()
        
        # Update loading label
        if agent_type == "DQN (Training)":
            self.loading_label.configure(text="DQN Training Mode - Agent is learning!")
        else:
            self.loading_label.configure(text="Heuristic Baseline Mode")
        self.root.after(3000, lambda: self.loading_label.configure(text=""))
    
    def _initial_update(self):
        """Perform initial UI update."""
        # Update chart to show first bars
        initial_step = self.controller.get_current_step()
        self.chart.update_chart(
            initial_step,
            signals=[],
            position={'shares': 0}
        )
        
        # Update metrics
        self.metrics.update_metrics({
            'capital': config.trading.initial_capital,
            'portfolio_value': config.trading.initial_capital,
            'total_return': 0,
            'decision': 'HOLD',
            'confidence': 0.5,
            'regime': 0,
            'position': 0
        })
    
    def _on_play(self):
        """Handle play button."""
        self.controller.play()
    
    def _on_pause(self):
        """Handle pause button."""
        self.controller.pause()
    
    def _on_reset(self):
        """Handle reset button."""
        self.controller.stop()
        self.controller.reset()
        self.chart.signals = []
        self._initial_update()
    
    def _on_speed_change(self, speed: float):
        """Handle speed slider change."""
        self.controller.set_speed(speed)
    
    def _toggle_play(self):
        """Toggle between play and pause."""
        if self.controller.is_paused:
            self._on_play()
            self.controls._play()
        else:
            self._on_pause()
            self.controls._pause()
    
    def _on_controller_update(self, data: dict):
        """
        Handle update from trading controller.
        
        This is called from a background thread, so we need to
        use `after` to update UI on main thread.
        """
        self.root.after(0, self._update_ui, data)
    
    def _update_ui(self, data: dict):
        """Update all UI components with new data."""
        # Update trade boxes on chart
        trade_boxes = data.get('trade_boxes', [])
        if len(trade_boxes) > len(self.chart.trade_boxes):
            # Add new trade boxes
            for i in range(len(self.chart.trade_boxes), len(trade_boxes)):
                box = trade_boxes[i]
                self.chart.add_trade_box(
                    entry_idx=box['entry_idx'],
                    exit_idx=box['exit_idx'],
                    entry_price=box['entry_price'],
                    stop_loss=box['stop_loss'],
                    take_profit=box['take_profit'],
                    exit_price=box['exit_price'],
                    is_win=box['is_win']
                )
        
        # Clear old signals for memory only every 20 steps (and keep larger buffer)
        current_step = data['step']
        if current_step % 20 == 0:
            visible_start = max(0, current_step - config.ui.chart_visible_bars - 100)
            self.chart.clear_old_signals(visible_start)
        
        # Update chart
        self.chart.update_chart(
            data['step'],
            signals=data.get('signals', []),
            position=data.get('active_position')
        )
        
        # Update metrics
        self.metrics.update_metrics({
            'capital': data.get('capital', 0),
            'portfolio_value': data.get('portfolio_value', 0),
            'total_return': data.get('total_return', 0),
            'win_rate': data.get('win_rate', 0),
            'profit_factor': data.get('profit_factor', 0),
            'max_drawdown': data.get('max_drawdown', 0),
            'sharpe_ratio': 0,  # TODO: Calculate
            'total_trades': data.get('total_trades', 0),
            'winning_trades': data.get('winning_trades', 0),
            'losing_trades': data.get('losing_trades', 0),
            'avg_pnl': data.get('avg_pnl', 0),
            'decision': data.get('action_name', 'HOLD'),
            'confidence': data.get('confidence', 0.5),
            'regime': data.get('trend', 0),
            'position': data.get('position', 0),
            # DQN Training stats
            'training_mode': data.get('training_mode', False),
            'epsilon': data.get('epsilon', 1.0),
            'training_steps': data.get('training_steps', 0),
            'loss': data.get('loss', 0),
            'buffer_size': data.get('buffer_size', 0),
            'episode_reward': data.get('episode_reward', 0)
        })
        
        # Update AI bar
        self.ai_bar.update(
            decision=data.get('action_name', 'HOLD'),
            confidence=data.get('confidence', 0.5),
            regime=data.get('trend', 0),
            position=data.get('position', 0),
            unrealized_pnl=data.get('unrealized_pnl', 0)
        )
        
        # Update progress
        self.controls.update_progress(
            data['step'],
            data.get('total_bars', 0),
            data.get('date', '')
        )
    
    def _on_trade(self, trade: dict):
        """Handle trade execution."""
        print(f"Trade executed: {trade}")
    
    def _on_close(self):
        """Handle window close."""
        self.controller.stop()
        self.root.destroy()
    
    def run(self):
        """Start the application main loop."""
        self.root.mainloop()


def main():
    """Main entry point."""
    print("Starting RL Trading System...")
    print("=" * 50)
    print("Controls:")
    print("  Space  - Play/Pause")
    print("  R      - Reset")
    print("  Escape - Pause")
    print("  Stock dropdown - Search and select any stock")
    print("=" * 50)
    
    app = TradingApp()
    app.run()


if __name__ == "__main__":
    main()
