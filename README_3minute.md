# 3-Minute OHLCV Trading Data

## Overview

This directory contains **3-minute interval OHLCV (Open, High, Low, Close, Volume)** trading data for **1,171 securities** listed on the National Stock Exchange (NSE) of India. The data spans from **February 2015** onwards and is stored in individual CSV files for each security.

---
https://www.kaggle.com/datasets/debashis74017/nifty-50-minute-data

---
 
## Data Format

Each CSV file follows a consistent structure with the following columns:

| Column | Description |
|--------|-------------|
| `date` | Timestamp in ISO format with IST timezone (e.g., `2015-02-02 09:15:00+05:30`) |
| `open` | Opening price for the 3-minute interval |
| `high` | Highest price during the interval |
| `low` | Lowest price during the interval |
| `close` | Closing price for the interval |
| `volume` | Number of shares traded during the interval |

### Sample Data Entry
```csv
date,open,high,low,close,volume
2015-02-02 09:15:00+05:30,454.15,455.6,453.1,453.7,205236
```

---

## Types of Securities (1,171 Total)

### 1. **Equities / Stocks** (~1,000+)
Common shares of companies listed on NSE across various sectors:

| Sector | Examples |
|--------|----------|
| **IT & Technology** | INFY, TCS, TECHM, WIPRO, MPHASIS, CYIENT |
| **Banking & Finance** | HDFCBANK, ICICIBANK, SBIN, AXISBANK, KOTAKBANK |
| **Pharma & Healthcare** | SUNPHARMA, DIVISLAB, CIPLA, DRREDDY, APOLLOHOSP |
| **Oil & Energy** | RELIANCE, ONGC, IOC, PETRONET, ADANIGREEN |
| **Metals & Mining** | TATASTEEL, HINDALCO, JSWSTEEL, NMDC, COALINDIA |
| **Automobiles** | MARUTI, TATAMOTORS, BAJAJ-AUTO, EICHERMOT, TVSMOTOR |
| **FMCG** | HINDUNILVR, ITC, NESTLEIND, BRITANNIA, DABUR |
| **Cement & Construction** | ULTRACEMCO, ACC, SHREECEM, AMBUJACEM, DLF |
| **Textiles** | RAYMOND, ARVIND, WELSPUNIND, TRIDENT |
| **Chemicals** | PIDILITIND, SRF, ATUL, DEEPAKFERT |

---

### 2. **Exchange Traded Funds (ETFs)** (~100+)

#### Gold ETFs
| Symbol | Description |
|--------|-------------|
| GOLDBEES | Nippon India Gold BeES |
| GOLDSHARE | SBI Gold ETF |
| KOTAKGOLD | Kotak Gold ETF |
| ICICIGOLD | ICICI Prudential Gold ETF |
| IDBIGOLD | IDBI Gold ETF |
| SETFGOLD | SBI Gold ETF |
| HDFCMFGETF | HDFC Gold ETF |

#### Silver ETFs
| Symbol | Description |
|--------|-------------|
| SILVERBEES | Nippon India Silver ETF BeES |
| ICICISILVE | ICICI Prudential Silver ETF |
| HDFCSILVER | HDFC Silver ETF |
| DSPSILVETF | DSP Silver ETF |

#### Index ETFs
| Symbol | Description |
|--------|-------------|
| NIFTYBEES | Nippon India Nifty 50 BeES |
| JUNIORBEES | Nippon India Nifty Next 50 BeES |
| KOTAKNIFTY | Kotak Nifty 50 ETF |
| ICICINIFTY | ICICI Prudential Nifty 50 ETF |
| UTINIFTETF | UTI Nifty 50 ETF |
| NV20BEES | Nippon India Nifty 50 Value 20 ETF |
| KOTAKMID50 | Kotak Nifty Midcap 50 ETF |
| MOM100 | Motilal Oswal M100 ETF |

#### Banking Sector ETFs
| Symbol | Description |
|--------|-------------|
| SETFNIFBK | SBI Nifty Bank ETF |
| KOTAKBKETF | Kotak Nifty Bank ETF |
| UTIBANKETF | UTI Nifty Bank ETF |
| HBANKETF | HDFC Nifty Bank ETF |

#### IT Sector ETFs
| Symbol | Description |
|--------|-------------|
| ITBEES | Nippon India IT BeES |
| SBIETFIT | SBI ETF IT |
| KOTATIT | Kotak Nifty IT ETF |
| ICICITECH | ICICI Prudential IT ETF |

#### Liquid/Debt ETFs
| Symbol | Description |
|--------|-------------|
| LIQUIDBEES | Nippon India Liquid BeES |
| LIQUIDETF | DSP Liquid ETF |
| GILT5YBEES | Nippon India Gilt 5-Year BeES |

#### Infrastructure & Consumption ETFs
| Symbol | Description |
|--------|-------------|
| INFRABEES | Nippon India Infra BeES |
| CONSUMBEES | Nippon India Consumption BeES |
| DIVOPPBEES | Nippon India Dividend Opportunities BeES |
| HNGSNGBEES | Nippon India Hang Seng BeES |

---

### 3. **Government Securities/Bond ETFs** (~20)
| Symbol | Description |
|--------|-------------|
| EBBETF0423 | Edelweiss Bharat Bond ETF April 2023 |
| EBBETF0425 | Edelweiss Bharat Bond ETF April 2025 |
| EBBETF0431 | Edelweiss Bharat Bond ETF April 2031 |
| SDL24BEES | State Development Loan 2024 ETF |
| SDL26BEES | State Development Loan 2026 ETF |
| SETF10GILT | SBI 10-Year Gilt ETF |

---

### 4. **Special Securities**

#### DVR Shares (Differential Voting Rights)
| Symbol | Description |
|--------|-------------|
| TATAMTRDVR | Tata Motors DVR |
| SCAPDVR | SKF India DVR |

#### Sugar/Agri Companies (Seasonal)
Examples: BALRAMCHIN, TRIVENI, DHAMPUR, RENUKA, SHREERENUKA

---

## File Statistics

| Metric | Value |
|--------|-------|
| Total Files | 1,171 |
| File Format | CSV |
| Data Interval | 3 minutes |
| Trading Hours | 9:15 AM - 3:30 PM IST |
| Timezone | IST (+05:30) |
| Start Date | February 2, 2015 |
| Approx. Records per File | 200,000 - 250,000 |
| Total Data Size | ~12-15 GB |

---

## Largest Files (Most Trading History)

| File | Size | Approx. Records |
|------|------|-----------------|
| PAGEIND.csv | ~15.1 MB | 237,000+ |
| SHREECEM.csv | ~15.1 MB | 237,000+ |
| BOSCHLTD.csv | ~15.1 MB | 237,000+ |
| NESTLEIND.csv | ~14.8 MB | 237,000+ |
| TCS.csv | ~14.8 MB | 237,000+ |
| HDFC.csv | ~14.8 MB | 237,000+ |

---

## Use Cases

1. **Algorithmic Trading Strategy Backtesting**
   - Test intraday trading strategies
   - Evaluate momentum and mean-reversion strategies
   
2. **Machine Learning Model Training**
   - Price prediction models
   - Volume forecasting
   - Pattern recognition

3. **Technical Analysis**
   - Support/Resistance identification
   - Moving average studies
   - Volatility analysis

4. **Market Microstructure Research**
   - Intraday price patterns
   - Volume clustering analysis
   - Market efficiency studies

---

## Data Quality Notes

- ⚠️ Some entries may have `volume = 0` indicating no trades during that interval
- ⚠️ Market holidays and trading halts will result in gaps in the data
- ⚠️ Pre-open session data (9:00-9:15 AM) is NOT included
- ✅ All prices are in Indian Rupees (INR)
- ✅ Data is unadjusted for corporate actions (splits, bonuses, dividends)

---

## Quick Start with Python

```python
import pandas as pd

# Load a single stock
df = pd.read_csv('RELIANCE.csv', parse_dates=['date'])

# Set the date as index
df.set_index('date', inplace=True)

# Resample to different timeframes
df_5min = df.resample('5T').agg({
    'open': 'first',
    'high': 'max',
    'low': 'min',
    'close': 'last',
    'volume': 'sum'
})

# Calculate basic indicators
df['SMA_20'] = df['close'].rolling(20).mean()
df['returns'] = df['close'].pct_change()
```

---

## Directory Structure

```
3minute/
├── README.md           # This file
├── 20MICRONS.csv
├── 21STCENMGM.csv
├── 3IINFOLTD.csv
├── 3MINDIA.csv
├── ...
├── RELIANCE.csv        # Major index constituent
├── TATASTEEL.csv
├── TCS.csv
├── WIPRO.csv
├── ...
├── ZOMATO.csv
├── ZUARI.csv
├── ZYDUSLIFE.csv
└── ZYDUSWELL.csv
```

---

## Security Classification Summary

| Category | Count (Approx.) | Examples |
|----------|-----------------|----------|
| **Large Cap Equities** | 100+ | RELIANCE, TCS, HDFCBANK |
| **Mid Cap Equities** | 250+ | VOLTAS, GODREJCP, MPHASIS |
| **Small Cap Equities** | 600+ | Various |
| **Gold/Silver ETFs** | 15+ | GOLDBEES, SILVERBEES |
| **Index ETFs** | 30+ | NIFTYBEES, JUNIORBEES |
| **Sector ETFs** | 25+ | ITBEES, BANKBEES |
| **Debt/Liquid ETFs** | 15+ | LIQUIDBEES, GILT5YBEES |
| **Bond ETFs** | 10+ | EBBETF series |
| **DVR Shares** | 2 | TATAMTRDVR, SCAPDVR |

---

*Last Updated: December 2024*
