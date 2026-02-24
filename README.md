<p align="center">
  <h1 align="center">🤖 TradeAI — Reinforcement Learning for Stock Trading</h1>
  <p align="center">
    <strong>A Deep Q-Network (DQN) based trading agent trained on 1,171 NSE (India) stocks using 3-minute OHLCV data</strong>
  </p>
  <p align="center">
    <img src="https://img.shields.io/badge/Python-3.10+-blue?logo=python&logoColor=white" alt="Python">
    <img src="https://img.shields.io/badge/PyTorch-2.0+-ee4c2c?logo=pytorch&logoColor=white" alt="PyTorch">
    <img src="https://img.shields.io/badge/Gymnasium-RL_Env-0081A5?logo=openaigym&logoColor=white" alt="Gymnasium">
    <img src="https://img.shields.io/badge/License-MIT-green" alt="License">
  </p>
</p>

---

## 🎬 Demo Video

<video src="https://github.com/user-attachments/assets/6573f724-d8d8-4861-9e4e-d445928670a9" 
       controls 
       width="800">
</video>

## 📋 Table of Contents

- [Overview](#-overview)
- [Architecture](#-architecture)
- [Features](#-features)
- [Project Structure](#-project-structure)
- [Installation](#-installation)
- [Usage](#-usage)
- [Training](#-training)
- [Notebooks](#-notebooks)
- [Configuration](#-configuration)
- [Dataset](#-dataset)
- [License](#-license)

---

## 🧠 Overview

**TradeAI** is an end-to-end reinforcement learning system designed to autonomously trade stocks on the Indian stock market (NSE). The agent uses a **Double DQN** architecture with experience replay to learn optimal trading strategies from historical 3-minute OHLCV candlestick data spanning **1,171 stocks** from **February 2015** onward.

The system includes:
- A **Gymnasium-compatible trading environment** with realistic market mechanics (commission, slippage, stop-loss/take-profit)
- A **Double DQN agent** with soft target network updates and epsilon-greedy exploration
- A **real-time Tkinter GUI** for visual monitoring of agent decisions, candlestick charts, and performance metrics
- **Headless training scripts** for large-scale batch training across all stocks

---

## 🏗 Architecture

```
┌─────────────────────────────────────────────────────────────────┐
│                        TradeAI System                           │
├─────────────────────────────────────────────────────────────────┤
│                                                                 │
│  ┌──────────────┐    ┌────────────────┐    ┌────────────────┐   │
│  │  Data Layer  │───▶ Trading Env    │───▶│   DQN Agent    │   │
│  │ (DataLoader) │    │ (Gymnasium)    │    │ (Double DQN)   │   │
│  └──────────────┘    └────────────────┘    └────────────────┘   │
│         │                     │                     │           │
│         ▼                     ▼                     ▼           │
│  ┌──────────────┐    ┌────────────────┐    ┌────────────────┐   │
│  │  Indicators  │    │ Replay Buffer  │    │  Q-Network     │   │
│  │ (Technical)  │    │ (Prioritized)  │    │ [256,128,64]   │   │
│  └──────────────┘    └────────────────┘    └────────────────┘   │
│                               │                                 │
│                               ▼                                 │
│                      ┌─────────────────┐                        │
│                      │   Tkinter GUI   │                        │
│                      │ (Charts+Metrics)│                        │
│                      └─────────────────┘                        │
└─────────────────────────────────────────────────────────────────┘
```

---

## ✨ Features

| Feature | Description |
|---------|-------------|
| **Double DQN** | Reduces Q-value overestimation for more stable training |
| **7-Action Space** | HOLD, BUY (Tight/Normal/Wide SL), SELL (Tight/Normal/Wide SL) |
| **Risk Management** | Configurable stop-loss & take-profit with 3 risk levels |
| **Multi-Stock Training** | Streaming trainer processes 1,171 stocks one-at-a-time for memory efficiency |
| **Technical Indicators** | RSI, MACD, Bollinger Bands, ATR, and more built-in |
| **Real-Time GUI** | Tkinter app with candlestick charts, trade signals, metrics panel, and AI decision bar |
| **Heuristic Baseline** | Rule-based agent for baseline comparison |
| **GPU Acceleration** | CUDA support with optional mixed-precision training |
| **Configurable** | YAML-based training config + Python settings module |

---

## 📁 Project Structure

```
TradeAI/
├── 📂 ReinforceAIWhole/          # Main RL trading system
│   ├── main_app.py               # Tkinter GUI entry point
│   ├── dqn_agent.py              # Double DQN + Heuristic agent
│   ├── trading_env.py            # Gymnasium trading environment
│   ├── train.py                  # Headless training script
│   ├── trading_controller.py     # Trading logic controller
│   ├── chart_widget.py           # Candlestick chart widget
│   ├── metrics_panel.py          # Performance metrics & AI decision bar
│   ├── control_panel.py          # Play/Pause/Speed controls
│   ├── stock_selector.py         # Multi-stock dropdown selector
│   ├── data_loader.py            # OHLCV data loading & preprocessing
│   ├── indicators.py             # Technical indicators (RSI, MACD, etc.)
│   ├── replay_buffer.py          # Experience replay buffer
│   ├── config.py                 # Runtime configuration
│   ├── training_config.yaml      # Training hyperparameters
│   ├── requirements.txt          # Python dependencies
│   └── 📂 models/                # Saved model weights (.pt files)
│
├── 📂 TestReinforceAI/           # Testing & experimentation module
│
├── 📂 notebooks/                 # Jupyter notebooks for analysis
│   ├── 01_data_exploration.ipynb
│   ├── 02_eda_individual.ipynb
│   └── 03_eda_combined.ipynb
│
├── 📂 config/                    # Global configuration
│   └── settings.py               # Stock classifications, paths, market settings
│
├── 📂 assets/                    # Media assets
│   └── TradeAI_video.mp4         # Demo video
│
├── .gitignore
├── README.md
├── README_3minute.md             # Dataset documentation
├── requirements_viz.txt          # Visualization dependencies
└── inspect_lib.py                # Library inspection utility
```

---

## 🚀 Installation

### Prerequisites
- **Python** 3.10+
- **CUDA** (optional, for GPU-accelerated training)

### Setup

```bash
# Clone the repository
git clone https://github.com/<your-username>/TradeAI.git
cd TradeAI

# Create a virtual environment
python -m venv venv
source venv/bin/activate        # Linux/Mac
venv\Scripts\activate           # Windows

# Install dependencies
pip install -r ReinforceAIWhole/requirements.txt
pip install -r requirements_viz.txt
```

---

## 🎮 Usage

### Launch the GUI Application

```bash
cd ReinforceAIWhole
python main_app.py
```

This opens the interactive trading dashboard where you can:
- Select from available stocks via the dropdown
- Switch between **DQN Agent** and **Heuristic Agent**
- Watch the agent trade in real-time on candlestick charts
- Monitor performance metrics (P&L, Win Rate, Sharpe Ratio)
- Control playback speed with Play/Pause/Reset

### Run System Tests

```bash
cd ReinforceAIWhole
python test_system.py
```

---

## 🏋️ Training

### Headless Training (All Stocks)

```bash
cd ReinforceAIWhole
python train.py --epochs 10
```

### Training Configuration

Edit `ReinforceAIWhole/training_config.yaml`:

```yaml
training:
  epochs: 10
  batch_size: 64
  learning_rate: 0.0001
  gamma: 0.99
  epsilon_start: 1.0
  epsilon_end: 0.01
  epsilon_decay: 0.9995

model:
  hidden_layers: [256, 128, 64]
  save_path: "models/"

trading:
  initial_capital: 100000
  max_risk_per_trade: 0.02
  commission_rate: 0.0003
  slippage_rate: 0.0001
```

### Training Features
- **Streaming architecture** — loads one stock at a time for memory efficiency
- **Auto-save** — saves `dqn_latest.pt` periodically and `dqn_best.pt` on improvement
- **Epsilon decay** — gradual shift from exploration to exploitation
- **CUDA acceleration** — automatically uses GPU when available

---

## 📓 Notebooks

| Notebook | Description |
|----------|-------------|
| `01_data_exploration.ipynb` | Initial data loading, schema validation, and summary statistics |
| `02_eda_individual.ipynb` | Deep dive EDA on individual stocks — price trends, volume analysis, distributions |
| `03_eda_combined.ipynb` | Cross-stock comparative analysis, correlation studies, sector patterns |

---

## ⚙️ Configuration

### Global Settings (`config/settings.py`)
- **Market hours**: 09:15 – 15:30 IST
- **Data interval**: 3 minutes
- **Stock classifications**: Large-cap, Mid-cap, Small-cap with full ticker lists
- **Sector mappings**: IT, Banking, Pharma, Energy, Metals, FMCG, and more

### Trading Environment Parameters
| Parameter | Default | Description |
|-----------|---------|-------------|
| `initial_capital` | ₹1,00,000 | Starting portfolio value |
| `max_risk_per_trade` | 2% | Maximum capital risked per trade |
| `commission_rate` | 0.03% | Trading commission |
| `slippage_rate` | 0.01% | Simulated slippage |
| `lookback_window` | 20 bars | Historical bars in observation |

---

## 📊 Dataset

The system is trained on **3-minute interval OHLCV data** for **1,171 NSE-listed securities** including equities, ETFs (Gold, Silver, Index, Sector), and government bond ETFs.

| Metric | Value |
|--------|-------|
| Securities | 1,171 |
| Time Interval | 3 minutes |
| Start Date | February 2, 2015 |
| Trading Hours | 09:15 – 15:30 IST |
| Records per Stock | ~200,000 – 250,000 |

> 📖 See [`README_3minute.md`](README_3minute.md) for comprehensive dataset documentation.

---

## 🛠 Tech Stack

- **Deep Learning**: PyTorch 2.0+
- **RL Environment**: Gymnasium
- **Data Processing**: Pandas, NumPy
- **Visualization**: Tkinter (GUI), Lightweight Charts (web)
- **Configuration**: PyYAML
- **Training**: TQDM progress bars, optional TensorBoard

---

## 📄 License

This project is licensed under the MIT License. See [LICENSE](LICENSE) for details.

---

<p align="center">
  <strong>Built with 🧠 Reinforcement Learning & ❤️ for Trading</strong>
</p>
