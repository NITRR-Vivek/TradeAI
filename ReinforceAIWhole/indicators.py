"""
Technical indicators for trading signals.
All calculations are non-repainting (use only historical data).
"""

import pandas as pd
import numpy as np
from typing import Dict, Any
from config import config


class TechnicalIndicators:
    """Calculate technical indicators for trading decisions."""
    
    def __init__(self, cfg=None):
        """
        Initialize with indicator configuration.
        
        Args:
            cfg: IndicatorConfig instance. Uses global config if None.
        """
        self.cfg = cfg or config.indicators
    
    def calculate_all(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Calculate all technical indicators on the dataframe.
        
        Args:
            df: DataFrame with OHLCV columns.
            
        Returns:
            DataFrame with additional indicator columns.
        """
        result = df.copy()
        
        # Simple Moving Averages
        result['sma_short'] = self.sma(result['close'], self.cfg.sma_short)
        result['sma_long'] = self.sma(result['close'], self.cfg.sma_long)
        
        # RSI
        result['rsi'] = self.rsi(result['close'], self.cfg.rsi_period)
        
        # MACD
        macd_data = self.macd(
            result['close'],
            self.cfg.macd_fast,
            self.cfg.macd_slow,
            self.cfg.macd_signal
        )
        result['macd'] = macd_data['macd']
        result['macd_signal'] = macd_data['signal']
        result['macd_hist'] = macd_data['histogram']
        
        # ATR
        result['atr'] = self.atr(
            result['high'],
            result['low'],
            result['close'],
            self.cfg.atr_period
        )
        
        # Bollinger Bands
        bb_data = self.bollinger_bands(
            result['close'],
            self.cfg.bb_period,
            self.cfg.bb_std
        )
        result['bb_upper'] = bb_data['upper']
        result['bb_middle'] = bb_data['middle']
        result['bb_lower'] = bb_data['lower']
        
        # Volume SMA
        result['volume_sma'] = self.sma(result['volume'], self.cfg.volume_sma_period)
        
        # Trend detection
        result['trend'] = self.detect_trend(result)
        
        return result
    
    @staticmethod
    def sma(series: pd.Series, period: int) -> pd.Series:
        """Simple Moving Average."""
        return series.rolling(window=period, min_periods=1).mean()
    
    @staticmethod
    def ema(series: pd.Series, period: int) -> pd.Series:
        """Exponential Moving Average."""
        return series.ewm(span=period, adjust=False).mean()
    
    @staticmethod
    def rsi(close: pd.Series, period: int = 14) -> pd.Series:
        """
        Relative Strength Index.
        
        Args:
            close: Close prices.
            period: RSI period (default 14).
            
        Returns:
            RSI values (0-100).
        """
        delta = close.diff()
        gain = delta.where(delta > 0, 0.0)
        loss = (-delta).where(delta < 0, 0.0)
        
        avg_gain = gain.rolling(window=period, min_periods=1).mean()
        avg_loss = loss.rolling(window=period, min_periods=1).mean()
        
        rs = avg_gain / avg_loss.replace(0, np.inf)
        rsi = 100 - (100 / (1 + rs))
        
        return rsi.fillna(50)  # Neutral RSI for insufficient data
    
    @staticmethod
    def macd(close: pd.Series, fast: int = 12, slow: int = 26, signal: int = 9) -> Dict[str, pd.Series]:
        """
        Moving Average Convergence Divergence.
        
        Returns:
            Dictionary with 'macd', 'signal', and 'histogram' Series.
        """
        ema_fast = close.ewm(span=fast, adjust=False).mean()
        ema_slow = close.ewm(span=slow, adjust=False).mean()
        macd_line = ema_fast - ema_slow
        signal_line = macd_line.ewm(span=signal, adjust=False).mean()
        histogram = macd_line - signal_line
        
        return {
            'macd': macd_line,
            'signal': signal_line,
            'histogram': histogram
        }
    
    @staticmethod
    def atr(high: pd.Series, low: pd.Series, close: pd.Series, period: int = 14) -> pd.Series:
        """
        Average True Range - measures volatility.
        
        Returns:
            ATR values.
        """
        prev_close = close.shift(1)
        
        tr1 = high - low
        tr2 = (high - prev_close).abs()
        tr3 = (low - prev_close).abs()
        
        true_range = pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)
        atr = true_range.rolling(window=period, min_periods=1).mean()
        
        return atr
    
    @staticmethod
    def bollinger_bands(close: pd.Series, period: int = 20, std_dev: float = 2.0) -> Dict[str, pd.Series]:
        """
        Bollinger Bands.
        
        Returns:
            Dictionary with 'upper', 'middle', 'lower' bands.
        """
        middle = close.rolling(window=period, min_periods=1).mean()
        std = close.rolling(window=period, min_periods=1).std()
        
        return {
            'upper': middle + (std * std_dev),
            'middle': middle,
            'lower': middle - (std * std_dev)
        }
    
    def detect_trend(self, df: pd.DataFrame) -> pd.Series:
        """
        Detect market trend (uptrend, downtrend, sideways).
        
        Returns:
            Series with values: 1 (uptrend), -1 (downtrend), 0 (sideways).
        """
        trend = pd.Series(index=df.index, dtype=int)
        
        # Use SMA crossover and price position
        sma_short = df.get('sma_short', self.sma(df['close'], self.cfg.sma_short))
        sma_long = df.get('sma_long', self.sma(df['close'], self.cfg.sma_long))
        
        # Uptrend: short SMA > long SMA and price > short SMA
        uptrend = (sma_short > sma_long) & (df['close'] > sma_short)
        
        # Downtrend: short SMA < long SMA and price < short SMA
        downtrend = (sma_short < sma_long) & (df['close'] < sma_short)
        
        trend = np.where(uptrend, 1, np.where(downtrend, -1, 0))
        
        return pd.Series(trend, index=df.index)
    
    def get_current_indicators(self, df: pd.DataFrame) -> Dict[str, float]:
        """
        Get the most recent indicator values.
        
        Args:
            df: DataFrame with calculated indicators.
            
        Returns:
            Dictionary with current indicator values.
        """
        if len(df) == 0:
            return {}
        
        last = df.iloc[-1]
        
        return {
            'sma_short': last.get('sma_short', np.nan),
            'sma_long': last.get('sma_long', np.nan),
            'rsi': last.get('rsi', 50),
            'macd': last.get('macd', 0),
            'macd_signal': last.get('macd_signal', 0),
            'macd_hist': last.get('macd_hist', 0),
            'atr': last.get('atr', 0),
            'bb_upper': last.get('bb_upper', np.nan),
            'bb_middle': last.get('bb_middle', np.nan),
            'bb_lower': last.get('bb_lower', np.nan),
            'volume_sma': last.get('volume_sma', 0),
            'trend': last.get('trend', 0),
            'close': last['close'],
            'volume': last['volume']
        }


if __name__ == "__main__":
    # Test indicators
    from data_loader import load_adanitrans_data
    
    loader = load_adanitrans_data()
    df = loader.get_bars(0, 100)
    
    indicators = TechnicalIndicators()
    df_with_indicators = indicators.calculate_all(df)
    
    print("Indicators calculated:")
    print(df_with_indicators.columns.tolist())
    print("\nLast 5 rows:")
    print(df_with_indicators[['close', 'sma_short', 'rsi', 'atr', 'trend']].tail())
