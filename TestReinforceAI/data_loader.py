"""
Data loading and preprocessing for OHLCV data.
Handles CSV loading, timezone parsing, and bar-by-bar streaming.
"""

import pandas as pd
import numpy as np
from pathlib import Path
from typing import Generator, Optional, Tuple
from datetime import datetime


class DataLoader:
    """Loads and preprocesses OHLCV data from CSV files."""
    
    def __init__(self, file_path: str):
        """
        Initialize data loader with CSV file path.
        
        Args:
            file_path: Path to the CSV file containing OHLCV data.
        """
        self.file_path = Path(file_path)
        self.data: Optional[pd.DataFrame] = None
        self.current_index: int = 0
        
    def load(self, filter_zero_volume: bool = False) -> pd.DataFrame:
        """
        Load and preprocess the CSV data.
        
        Args:
            filter_zero_volume: If True, remove bars with zero volume.
            
        Returns:
            DataFrame with OHLCV data and datetime index.
        """
        # Load CSV with date parsing
        self.data = pd.read_csv(
            self.file_path,
            parse_dates=['date'],
            index_col='date'
        )
        
        # Ensure column names are lowercase
        self.data.columns = self.data.columns.str.lower()
        
        # Convert timezone-aware to naive if needed (keep as IST)
        if self.data.index.tz is not None:
            self.data.index = self.data.index.tz_localize(None)
        
        # Sort by date
        self.data.sort_index(inplace=True)
        
        # Remove rows with all same OHLC (flat bars with no movement)
        flat_mask = (
            (self.data['open'] == self.data['high']) &
            (self.data['high'] == self.data['low']) &
            (self.data['low'] == self.data['close'])
        )
        
        # Optionally filter zero volume
        if filter_zero_volume:
            self.data = self.data[self.data['volume'] > 0]
        
        # Reset current index
        self.current_index = 0
        
        return self.data
    
    def get_bar(self, index: int) -> Optional[pd.Series]:
        """
        Get a single bar by index.
        
        Args:
            index: Bar index (0-based).
            
        Returns:
            Series with OHLCV data, or None if index out of range.
        """
        if self.data is None:
            raise ValueError("Data not loaded. Call load() first.")
        
        if 0 <= index < len(self.data):
            return self.data.iloc[index]
        return None
    
    def get_bars(self, start: int, end: int) -> pd.DataFrame:
        """
        Get a range of bars.
        
        Args:
            start: Start index (inclusive).
            end: End index (exclusive).
            
        Returns:
            DataFrame with OHLCV data for the range.
        """
        if self.data is None:
            raise ValueError("Data not loaded. Call load() first.")
        
        return self.data.iloc[start:end]
    
    def stream_bars(self, start_index: int = 0) -> Generator[Tuple[int, pd.Series], None, None]:
        """
        Generator that yields bars one at a time for simulation.
        
        Args:
            start_index: Index to start streaming from.
            
        Yields:
            Tuple of (index, bar_data) for each bar.
        """
        if self.data is None:
            raise ValueError("Data not loaded. Call load() first.")
        
        for i in range(start_index, len(self.data)):
            yield i, self.data.iloc[i]
    
    def get_history_for_indicators(self, current_index: int, lookback: int) -> pd.DataFrame:
        """
        Get historical data up to current index for indicator calculation.
        This ensures no future data leakage (non-repainting).
        
        Args:
            current_index: Current bar index.
            lookback: Number of historical bars needed.
            
        Returns:
            DataFrame with historical OHLCV data.
        """
        if self.data is None:
            raise ValueError("Data not loaded. Call load() first.")
        
        start = max(0, current_index - lookback + 1)
        end = current_index + 1  # Include current bar
        return self.data.iloc[start:end]
    
    @property
    def total_bars(self) -> int:
        """Total number of bars in the dataset."""
        return len(self.data) if self.data is not None else 0
    
    @property
    def date_range(self) -> Tuple[datetime, datetime]:
        """Start and end dates of the dataset."""
        if self.data is None or len(self.data) == 0:
            raise ValueError("Data not loaded or empty.")
        return self.data.index[0], self.data.index[-1]


def load_stock_data(stock_name: str = "AXISBANK") -> DataLoader:
    """
    Load stock data from Stocks folder.
    
    Args:
        stock_name: Stock symbol (e.g., 'AXISBANK', 'ADANITRANS').
        
    Returns:
        DataLoader instance with data loaded.
    """
    stocks_folder = Path(__file__).parent.parent / "Stocks"
    file_path = stocks_folder / f"{stock_name}.csv"
    
    if not file_path.exists():
        raise FileNotFoundError(f"Stock file not found: {file_path}")
    
    loader = DataLoader(str(file_path))
    loader.load()
    return loader


def load_adanitrans_data(base_path: Optional[str] = None) -> DataLoader:
    """
    Convenience function to load ADANITRANS data (legacy support).
    
    Args:
        base_path: Base path to data directory. If None, uses Stocks folder.
        
    Returns:
        DataLoader instance with data loaded.
    """
    return load_stock_data("ADANITRANS")


if __name__ == "__main__":
    # Test the data loader
    loader = load_stock_data("AXISBANK")
    print(f"Loaded {loader.total_bars} bars")
    print(f"Date range: {loader.date_range[0]} to {loader.date_range[1]}")
    print("\nFirst 5 bars:")
    print(loader.get_bars(0, 5))

