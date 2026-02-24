"""
Multi-stock data loader for headless training.
Loads all stocks in parallel with format validation.
"""

import os
import pandas as pd
import numpy as np
from pathlib import Path
from typing import List, Tuple, Optional, Dict
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
import logging

logger = logging.getLogger(__name__)


@dataclass
class StockData:
    """Container for validated stock data."""
    symbol: str
    data: pd.DataFrame
    num_bars: int


class MultiStockLoader:
    """
    Multi-threaded loader for all stocks.
    Validates CSV format and filters invalid files.
    """
    
    REQUIRED_COLUMNS = ['date', 'open', 'high', 'low', 'close', 'volume']
    
    def __init__(
        self,
        stocks_dir: str,
        num_workers: int = 8,
        min_bars: int = 500  # Minimum bars required
    ):
        """
        Initialize multi-stock loader.
        
        Args:
            stocks_dir: Path to directory containing stock CSVs.
            num_workers: Number of threads for parallel loading.
            min_bars: Minimum number of bars required per stock.
        """
        self.stocks_dir = Path(stocks_dir)
        self.num_workers = num_workers
        self.min_bars = min_bars
        
        self.valid_stocks: List[StockData] = []
        self.invalid_stocks: List[str] = []
        self.total_bars = 0
    
    def load_all(self) -> List[StockData]:
        """
        Load all stocks in parallel.
        
        Returns:
            List of valid StockData objects.
        """
        csv_files = list(self.stocks_dir.glob("*.csv"))
        logger.info(f"Found {len(csv_files)} CSV files in {self.stocks_dir}")
        
        self.valid_stocks = []
        self.invalid_stocks = []
        self.total_bars = 0
        
        with ThreadPoolExecutor(max_workers=self.num_workers) as executor:
            futures = {
                executor.submit(self._load_single, f): f 
                for f in csv_files
            }
            
            for future in as_completed(futures):
                csv_file = futures[future]
                try:
                    result = future.result()
                    if result is not None:
                        self.valid_stocks.append(result)
                        self.total_bars += result.num_bars
                except Exception as e:
                    logger.warning(f"Error loading {csv_file.name}: {e}")
                    self.invalid_stocks.append(csv_file.name)
        
        logger.info(
            f"Loaded {len(self.valid_stocks)} valid stocks "
            f"({self.total_bars:,} total bars), "
            f"skipped {len(self.invalid_stocks)} invalid"
        )
        
        return self.valid_stocks
    
    def _load_single(self, csv_path: Path) -> Optional[StockData]:
        """
        Load and validate a single stock CSV.
        
        Args:
            csv_path: Path to CSV file.
            
        Returns:
            StockData if valid, None otherwise.
        """
        try:
            # Read CSV
            df = pd.read_csv(csv_path, low_memory=False)
            
            # Normalize column names
            df.columns = df.columns.str.lower().str.strip()
            
            # Check required columns
            missing = set(self.REQUIRED_COLUMNS) - set(df.columns)
            if missing:
                return None
            
            # Parse date
            df['date'] = pd.to_datetime(df['date'], errors='coerce')
            df = df.dropna(subset=['date'])
            
            # Convert numeric columns
            for col in ['open', 'high', 'low', 'close', 'volume']:
                df[col] = pd.to_numeric(df[col], errors='coerce')
            
            # Remove invalid rows
            df = df.dropna(subset=['open', 'high', 'low', 'close', 'volume'])
            
            # Check minimum bars
            if len(df) < self.min_bars:
                return None
            
            # Sort by date
            df = df.sort_values('date').reset_index(drop=True)
            
            # Get symbol from filename
            symbol = csv_path.stem.upper()
            
            return StockData(
                symbol=symbol,
                data=df[['date', 'open', 'high', 'low', 'close', 'volume']].copy(),
                num_bars=len(df)
            )
            
        except Exception:
            return None
    
    def get_summary(self) -> Dict:
        """Get loading summary statistics."""
        return {
            'valid_stocks': len(self.valid_stocks),
            'invalid_stocks': len(self.invalid_stocks),
            'total_bars': self.total_bars,
            'avg_bars_per_stock': self.total_bars // max(1, len(self.valid_stocks)),
            'stocks_dir': str(self.stocks_dir)
        }


if __name__ == "__main__":
    # Test the loader
    logging.basicConfig(level=logging.INFO)
    
    loader = MultiStockLoader("../Stocks", num_workers=8)
    stocks = loader.load_all()
    
    print(f"\n=== Loading Summary ===")
    for k, v in loader.get_summary().items():
        print(f"  {k}: {v}")
    
    if stocks:
        print(f"\n=== Sample Stock: {stocks[0].symbol} ===")
        print(stocks[0].data.head())
