"""
Candlestick chart widget using Matplotlib embedded in Tkinter.
Displays OHLCV data with trading signals and position markers.
Optimized for fixed bar window with trade boxes.
"""

import tkinter as tk
from tkinter import ttk
import matplotlib
matplotlib.use('TkAgg')

import matplotlib.pyplot as plt
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
from matplotlib.figure import Figure
from matplotlib.patches import Rectangle
import pandas as pd
import numpy as np
from typing import List, Dict, Optional
from datetime import datetime

from config import config


class ChartWidget(ttk.Frame):
    """
    Candlestick chart widget with real-time updates.
    
    Features:
    - OHLCV candlestick display
    - Volume bars subplot
    - Buy/Sell signal markers with labels
    - Trade boxes showing SL/TP for duration of trade
    - Fixed bar window with old data clearing
    """
    
    def __init__(self, parent, **kwargs):
        """Initialize chart widget."""
        super().__init__(parent, **kwargs)
        
        self.cfg = config.ui
        self.visible_bars = self.cfg.chart_visible_bars
        
        # Data storage
        self.data: Optional[pd.DataFrame] = None
        self.current_index = 0
        self.signals: List[Dict] = []
        self.active_position: Optional[Dict] = None
        self.trade_boxes: List[Dict] = []  # Store completed trade info for drawing boxes
        
        # Setup matplotlib figure
        self._setup_figure()
        self._setup_canvas()
    
    def _setup_figure(self):
        """Setup matplotlib figure with dark theme."""
        self.fig = Figure(figsize=(10, 6), facecolor=self.cfg.bg_color)
        
        # Create gridspec for price (75%) and volume (25%)
        gs = self.fig.add_gridspec(4, 1, hspace=0.05)
        
        self.ax_price = self.fig.add_subplot(gs[:3, 0])
        self.ax_volume = self.fig.add_subplot(gs[3, 0], sharex=self.ax_price)
        
        # Style axes
        for ax in [self.ax_price, self.ax_volume]:
            ax.set_facecolor(self.cfg.bg_color)
            ax.tick_params(colors=self.cfg.fg_color, labelsize=8)
            ax.spines['top'].set_visible(False)
            ax.spines['right'].set_visible(False)
            ax.spines['bottom'].set_color(self.cfg.fg_color)
            ax.spines['left'].set_color(self.cfg.fg_color)
            ax.yaxis.label.set_color(self.cfg.fg_color)
            ax.xaxis.label.set_color(self.cfg.fg_color)
            ax.grid(True, alpha=0.2, color=self.cfg.fg_color)
        
        # Hide x-axis labels on price chart
        plt.setp(self.ax_price.get_xticklabels(), visible=False)
        
        self.ax_price.set_ylabel('Price (₹)', fontsize=9)
        self.ax_volume.set_ylabel('Volume', fontsize=8)
    
    def _setup_canvas(self):
        """Embed matplotlib figure in Tkinter."""
        self.canvas = FigureCanvasTkAgg(self.fig, master=self)
        self.canvas_widget = self.canvas.get_tk_widget()
        self.canvas_widget.pack(fill=tk.BOTH, expand=True)
    
    def set_data(self, data: pd.DataFrame):
        """Set the full dataset for the chart."""
        self.data = data.copy()
        self.current_index = 0
        self.signals = []
        self.active_position = None
        self.trade_boxes = []
    
    def add_trade_box(self, entry_idx: int, exit_idx: int, entry_price: float, 
                      stop_loss: float, take_profit: float, exit_price: float, is_win: bool):
        """Add a completed trade box to display."""
        self.trade_boxes.append({
            'entry_idx': entry_idx,
            'exit_idx': exit_idx,
            'entry_price': entry_price,
            'stop_loss': stop_loss,
            'take_profit': take_profit,
            'exit_price': exit_price,
            'is_win': is_win
        })
    
    def update_chart(
        self,
        current_index: int,
        signals: List[Dict] = None,
        position: Dict = None
    ):
        """Update chart to show data up to current_index."""
        if self.data is None or len(self.data) == 0:
            return
        
        self.current_index = current_index
        
        if signals is not None:
            self.signals = signals
        if position is not None:
            self.active_position = position
        
        # Calculate visible range (fixed window)
        start_idx = max(0, current_index - self.visible_bars + 1)
        end_idx = current_index + 1
        
        visible_data = self.data.iloc[start_idx:end_idx].copy()
        
        if len(visible_data) == 0:
            return
        
        # Clear axes
        self.ax_price.clear()
        self.ax_volume.clear()
        
        # Re-apply styling
        for ax in [self.ax_price, self.ax_volume]:
            ax.set_facecolor(self.cfg.bg_color)
            ax.tick_params(colors=self.cfg.fg_color, labelsize=8)
            ax.grid(True, alpha=0.2, color=self.cfg.fg_color)
        
        # Draw candlesticks
        self._draw_candlesticks(visible_data, start_idx)
        
        # Draw volume bars
        self._draw_volume(visible_data, start_idx)
        
        # Draw completed trade boxes (SL/TP lines for trade duration)
        self._draw_trade_boxes(start_idx, end_idx)
        
        # Draw active position lines
        self._draw_active_position(start_idx, end_idx)
        
        # Draw signals
        self._draw_signals(start_idx, end_idx)
        
        # Update labels
        self.ax_price.set_ylabel('Price (₹)', fontsize=9, color=self.cfg.fg_color)
        self.ax_volume.set_ylabel('Vol', fontsize=8, color=self.cfg.fg_color)
        
        # Format x-axis
        self._format_xaxis(visible_data, start_idx)
        
        # Refresh canvas
        try:
            self.fig.tight_layout()
        except Exception:
            pass
        self.canvas.draw_idle()
    
    def _draw_candlesticks(self, data: pd.DataFrame, start_idx: int):
        """Draw candlestick bars."""
        width = 0.6
        
        for i, (idx, row) in enumerate(data.iterrows()):
            x = start_idx + i
            
            is_bullish = row['close'] >= row['open']
            color = self.cfg.bullish_color if is_bullish else self.cfg.bearish_color
            
            # Draw wick
            self.ax_price.plot([x, x], [row['low'], row['high']], color=color, linewidth=1)
            
            # Draw body
            body_bottom = min(row['open'], row['close'])
            body_height = abs(row['close'] - row['open'])
            
            if body_height == 0:
                body_height = 0.01
            
            rect = Rectangle(
                (x - width/2, body_bottom), width, body_height,
                facecolor=color if is_bullish else self.cfg.bg_color,
                edgecolor=color, linewidth=1
            )
            self.ax_price.add_patch(rect)
        
        # Set y-axis limits
        price_min = data['low'].min()
        price_max = data['high'].max()
        padding = (price_max - price_min) * 0.1
        self.ax_price.set_ylim(price_min - padding, price_max + padding)
        
        # Set x-axis limits
        self.ax_price.set_xlim(start_idx - 0.5, start_idx + len(data) + 0.5)
    
    def _draw_volume(self, data: pd.DataFrame, start_idx: int):
        """Draw volume bars."""
        width = 0.6
        
        for i, (idx, row) in enumerate(data.iterrows()):
            x = start_idx + i
            is_bullish = row['close'] >= row['open']
            color = self.cfg.bullish_color if is_bullish else self.cfg.bearish_color
            
            self.ax_volume.bar(x, row['volume'], width=width, color=color, alpha=0.7)
        
        self.ax_volume.set_xlim(start_idx - 0.5, start_idx + len(data) + 0.5)
    
    def _draw_signals(self, start_idx: int, end_idx: int):
        """Draw trading signal markers (arrows only)."""
        for signal in self.signals:
            sig_idx = signal['index']
            if start_idx <= sig_idx < end_idx:
                price = signal['price']
                sig_type = signal['type']
                
                if sig_type == 'long' or sig_type == 'buy':
                    # Blue up arrow - Long Entry
                    self.ax_price.annotate(
                        '↑', (sig_idx, price * 0.992),
                        ha='center', va='top',
                        fontsize=20, fontweight='bold',
                        color=self.cfg.long_color
                    )
                    
                elif sig_type == 'long_closed' or sig_type == 'sell':
                    # Orange down arrow - Long Exit
                    self.ax_price.annotate(
                        '↓', (sig_idx, price * 1.008),
                        ha='center', va='bottom',
                        fontsize=20, fontweight='bold',
                        color=self.cfg.short_color
                    )
                    
                elif sig_type == 'short':
                    # Orange down arrow - Short Entry
                    self.ax_price.annotate(
                        '↓', (sig_idx, price * 1.008),
                        ha='center', va='bottom',
                        fontsize=20, fontweight='bold',
                        color=self.cfg.short_color
                    )
                    
                elif sig_type == 'short_closed':
                    # Blue up arrow - Short Exit
                    self.ax_price.annotate(
                        '↑', (sig_idx, price * 0.992),
                        ha='center', va='top',
                        fontsize=20, fontweight='bold',
                        color=self.cfg.long_color
                    )
    
    def _draw_trade_boxes(self, start_idx: int, end_idx: int):
        """Draw SL/TP lines for completed trades within visible range."""
        for trade in self.trade_boxes:
            entry_idx = trade['entry_idx']
            exit_idx = trade['exit_idx'] + 3  # Extend a few bars past exit
            
            # Check if any part of trade is visible
            if exit_idx < start_idx or entry_idx >= end_idx:
                continue
            
            # Clip to visible range
            draw_start = max(entry_idx, start_idx)
            draw_end = min(exit_idx, end_idx - 1)
            
            stop_loss = trade['stop_loss']
            take_profit = trade['take_profit']
            entry_price = trade['entry_price']
            is_win = trade['is_win']
            
            # Draw entry line (solid blue)
            self.ax_price.hlines(
                y=entry_price, xmin=draw_start, xmax=draw_end,
                colors=self.cfg.accent_color, linestyles='-',
                linewidth=1.5, alpha=0.8
            )
            
            # Draw SL line (dashed red)
            self.ax_price.hlines(
                y=stop_loss, xmin=draw_start, xmax=draw_end,
                colors=self.cfg.bearish_color, linestyles='--',
                linewidth=1.5, alpha=0.6
            )
            
            # Draw TP line (dashed green)
            self.ax_price.hlines(
                y=take_profit, xmin=draw_start, xmax=draw_end,
                colors=self.cfg.bullish_color, linestyles='--',
                linewidth=1.5, alpha=0.6
            )
            
            # Shade the trade zone
            shade_color = self.cfg.bullish_color if is_win else self.cfg.bearish_color
            self.ax_price.fill_between(
                [draw_start, draw_end],
                [stop_loss, stop_loss],
                [take_profit, take_profit],
                alpha=0.05, color=shade_color
            )
    
    def _draw_active_position(self, start_idx: int, end_idx: int):
        """Draw SL/TP lines for active position."""
        if self.active_position is None:
            return
        
        if self.active_position.get('shares', 0) <= 0:
            return
        
        entry_price = self.active_position.get('entry_price', 0)
        stop_loss = self.active_position.get('stop_loss', 0)
        take_profit = self.active_position.get('take_profit', 0)
        entry_idx = self.active_position.get('entry_idx', start_idx)
        
        # Draw from entry to current
        draw_start = max(entry_idx, start_idx)
        draw_end = end_idx - 1
        
        if entry_price > 0:
            self.ax_price.hlines(
                y=entry_price, xmin=draw_start, xmax=draw_end,
                colors=self.cfg.accent_color, linestyles='-',
                linewidth=2, alpha=0.9, label=f'Entry: ₹{entry_price:.0f}'
            )
        
        if stop_loss > 0:
            self.ax_price.hlines(
                y=stop_loss, xmin=draw_start, xmax=draw_end,
                colors=self.cfg.bearish_color, linestyles='--',
                linewidth=2, alpha=0.9, label=f'SL: ₹{stop_loss:.0f}'
            )
        
        if take_profit > 0:
            self.ax_price.hlines(
                y=take_profit, xmin=draw_start, xmax=draw_end,
                colors=self.cfg.bullish_color, linestyles='--',
                linewidth=2, alpha=0.9, label=f'TP: ₹{take_profit:.0f}'
            )
        
        # Add legend for active position
        self.ax_price.legend(
            loc='upper left', fontsize=8,
            facecolor=self.cfg.panel_bg,
            labelcolor=self.cfg.fg_color,
            framealpha=0.9
        )
    
    def _format_xaxis(self, data: pd.DataFrame, start_idx: int):
        """Format x-axis with date labels."""
        n_labels = min(8, len(data))
        step = max(1, len(data) // n_labels)
        
        tick_positions = []
        tick_labels = []
        
        for i in range(0, len(data), step):
            tick_positions.append(start_idx + i)
            date = data.index[i]
            if isinstance(date, pd.Timestamp):
                tick_labels.append(date.strftime('%m/%d\n%H:%M'))
            else:
                tick_labels.append(str(i))
        
        self.ax_volume.set_xticks(tick_positions)
        self.ax_volume.set_xticklabels(tick_labels, fontsize=7, rotation=0)
    
    def clear_old_signals(self, before_idx: int):
        """Clear signals before a certain index to save memory, but keep trade-related signals visible."""
        # Find the earliest visible trade entry
        min_trade_entry = before_idx
        for trade in self.trade_boxes:
            if trade['exit_idx'] >= before_idx - 20:  # Trade still visible
                min_trade_entry = min(min_trade_entry, trade['entry_idx'])
        
        # Keep signals from the min of visible range or earliest visible trade
        keep_from = min(before_idx, min_trade_entry)
        self.signals = [s for s in self.signals if s['index'] >= keep_from]
        
        # Only remove trade boxes that are completely out of view
        self.trade_boxes = [t for t in self.trade_boxes if t['exit_idx'] >= before_idx - 50]


if __name__ == "__main__":
    from data_loader import load_stock_data
    
    root = tk.Tk()
    root.title("Chart Widget Test")
    root.geometry("1200x700")
    root.configure(bg=config.ui.bg_color)
    
    chart = ChartWidget(root)
    chart.pack(fill=tk.BOTH, expand=True, padx=10, pady=10)
    
    loader = load_stock_data("AXISBANK")
    data = loader.data
    chart.set_data(data)
    
    # Test signals
    chart.signals = [
        {'index': 150, 'type': 'long', 'price': data.iloc[150]['close']},
        {'index': 200, 'type': 'long_closed', 'price': data.iloc[200]['close']}
    ]
    
    # Test trade box
    chart.add_trade_box(
        entry_idx=150, exit_idx=200,
        entry_price=data.iloc[150]['close'],
        stop_loss=data.iloc[150]['close'] * 0.98,
        take_profit=data.iloc[150]['close'] * 1.04,
        exit_price=data.iloc[200]['close'],
        is_win=True
    )
    
    chart.update_chart(250)
    
    root.mainloop()
