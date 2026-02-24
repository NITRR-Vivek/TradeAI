"""
Stock selector widget with searchable dropdown.
Allows users to select any stock from the Stocks folder.
"""

import tkinter as tk
from tkinter import ttk
from pathlib import Path
from typing import Callable, List, Optional
from config import config


class StockSelector(ttk.Frame):
    """
    Searchable dropdown for stock selection.
    
    Features:
    - Combobox with search/filter
    - Pre-loads all stocks from Stocks folder
    - Callback when selection changes
    """
    
    # Default stocks folder path
    STOCKS_FOLDER = Path(__file__).parent.parent / "Stocks"
    DEFAULT_STOCK = "AXISBANK"
    
    def __init__(
        self,
        parent,
        on_stock_change: Callable[[str], None] = None,
        **kwargs
    ):
        """
        Initialize stock selector.
        
        Args:
            parent: Parent Tkinter widget.
            on_stock_change: Callback when stock selection changes. 
                             Receives stock name (without .csv extension).
        """
        super().__init__(parent, **kwargs)
        
        self.on_stock_change = on_stock_change
        self.cfg = config.ui
        
        # Discover available stocks
        self.stocks = self._discover_stocks()
        
        # Setup styles
        self._setup_styles()
        
        # Create widgets
        self._create_widgets()
        
        # Set default selection
        self._set_default_stock()
    
    def _discover_stocks(self) -> List[str]:
        """Discover all available stock CSV files."""
        stocks = []
        
        if self.STOCKS_FOLDER.exists():
            for csv_file in self.STOCKS_FOLDER.glob("*.csv"):
                stock_name = csv_file.stem
                stocks.append(stock_name)
        
        # Sort alphabetically
        stocks.sort()
        
        return stocks
    
    def _setup_styles(self):
        """Setup ttk styles."""
        self.style = ttk.Style()
        
        self.style.configure(
            'StockSelector.TFrame',
            background=self.cfg.panel_bg
        )
        self.style.configure(
            'StockSelector.TLabel',
            background=self.cfg.panel_bg,
            foreground=self.cfg.fg_color,
            font=('Segoe UI', 10, 'bold')
        )
        self.style.configure(
            'StockSelector.TCombobox',
            font=('Consolas', 10)
        )
        
        self.configure(style='StockSelector.TFrame', padding=5)
    
    def _create_widgets(self):
        """Create selector widgets."""
        # Label
        label = ttk.Label(
            self,
            text="📈 Stock:",
            style='StockSelector.TLabel'
        )
        label.pack(side=tk.LEFT, padx=(0, 5))
        
        # Searchable Combobox
        self.stock_var = tk.StringVar()
        self.combobox = ttk.Combobox(
            self,
            textvariable=self.stock_var,
            values=self.stocks,
            state='normal',  # Allow typing for search
            width=20,
            font=('Consolas', 10)
        )
        self.combobox.pack(side=tk.LEFT, padx=5)
        
        # Bind events
        self.combobox.bind('<<ComboboxSelected>>', self._on_selection)
        self.combobox.bind('<KeyRelease>', self._on_key_release)
        self.combobox.bind('<Return>', self._on_enter)
        
        # Stock count label
        self.count_label = ttk.Label(
            self,
            text=f"({len(self.stocks)} stocks)",
            style='StockSelector.TLabel'
        )
        self.count_label.pack(side=tk.LEFT, padx=5)
    
    def _set_default_stock(self):
        """Set default stock selection."""
        if self.DEFAULT_STOCK in self.stocks:
            self.stock_var.set(self.DEFAULT_STOCK)
        elif self.stocks:
            self.stock_var.set(self.stocks[0])
    
    def _on_selection(self, event=None):
        """Handle combobox selection."""
        selected = self.stock_var.get()
        if selected in self.stocks:
            if self.on_stock_change:
                self.on_stock_change(selected)
    
    def _on_key_release(self, event):
        """Handle key release for filtering."""
        # Get current text
        typed = self.stock_var.get().upper()
        
        if not typed:
            # Show all stocks if empty
            self.combobox['values'] = self.stocks
            return
        
        # Filter stocks that start with or contain the typed text
        # Prioritize stocks that start with the text
        starts_with = [s for s in self.stocks if s.startswith(typed)]
        contains = [s for s in self.stocks if typed in s and s not in starts_with]
        
        filtered = starts_with + contains
        
        if filtered:
            self.combobox['values'] = filtered
            # Try to open dropdown if we have matches
            if len(filtered) <= 20 and event.keysym not in ('Down', 'Up', 'Return', 'Escape'):
                self.combobox.event_generate('<Down>')
        else:
            self.combobox['values'] = self.stocks
    
    def _on_enter(self, event):
        """Handle Enter key to confirm selection."""
        typed = self.stock_var.get().upper()
        
        # Find exact match or first matching stock
        if typed in self.stocks:
            self.stock_var.set(typed)
            self._on_selection()
        else:
            # Find first stock that starts with typed text
            matches = [s for s in self.stocks if s.startswith(typed)]
            if matches:
                self.stock_var.set(matches[0])
                self._on_selection()
    
    def get_stock_path(self, stock_name: str = None) -> Path:
        """
        Get full path to stock CSV file.
        
        Args:
            stock_name: Stock name (without .csv). Uses current selection if None.
            
        Returns:
            Path to CSV file.
        """
        if stock_name is None:
            stock_name = self.stock_var.get()
        
        return self.STOCKS_FOLDER / f"{stock_name}.csv"
    
    def get_selected_stock(self) -> str:
        """Get currently selected stock name."""
        return self.stock_var.get()
    
    def set_stock(self, stock_name: str):
        """Set stock selection programmatically."""
        if stock_name in self.stocks:
            self.stock_var.set(stock_name)


if __name__ == "__main__":
    # Test the stock selector
    root = tk.Tk()
    root.title("Stock Selector Test")
    root.geometry("600x100")
    root.configure(bg=config.ui.bg_color)
    
    def on_change(stock):
        print(f"Selected: {stock}")
    
    selector = StockSelector(root, on_stock_change=on_change)
    selector.pack(fill=tk.X, padx=10, pady=20)
    
    print(f"Default stock path: {selector.get_stock_path()}")
    
    root.mainloop()
