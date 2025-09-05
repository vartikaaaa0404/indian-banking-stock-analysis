"""
Utility functions for stock analysis
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from typing import List, Tuple


def calculate_rsi(prices: pd.Series, period: int = 14) -> pd.Series:
    """
    Calculate Relative Strength Index (RSI)
    
    Args:
        prices: Series of closing prices
        period: Period for RSI calculation (default: 14)
    
    Returns:
        Series containing RSI values
    """
    delta = prices.diff()
    gain = (delta.where(delta > 0, 0)).rolling(window=period).mean()
    loss = (-delta.where(delta < 0, 0)).rolling(window=period).mean()
    rs = gain / loss
    rsi = 100 - (100 / (1 + rs))
    return rsi


def calculate_sma(prices: pd.Series, period: int = 20) -> pd.Series:
    """
    Calculate Simple Moving Average (SMA)
    
    Args:
        prices: Series of closing prices
        period: Period for SMA calculation (default: 20)
    
    Returns:
        Series containing SMA values
    """
    return prices.rolling(window=period).mean()


def save_chart(fig: plt.Figure, filename: str, dpi: int = 300) -> None:
    """
    Save chart with proper formatting
    
    Args:
        fig: Matplotlib figure object
        filename: Output filename
        dpi: Resolution for saving (default: 300)
    """
    fig.tight_layout()
    fig.savefig(filename, dpi=dpi, bbox_inches='tight')
    plt.close(fig)


def print_summary_stats(data: pd.DataFrame, bank_name: str) -> None:
    """
    Print summary statistics for a bank
    
    Args:
        data: DataFrame containing bank data
        bank_name: Name of the bank
    """
    print(f"\n=== {bank_name} Summary Statistics ===")
    print(f"Total Records: {len(data)}")
    print(f"Date Range: {data['Date'].min()} to {data['Date'].max()}")
    print(f"Average Close Price: ₹{data['close'].mean():.2f}")
    print(f"Price Range: ₹{data['close'].min():.2f} - ₹{data['close'].max():.2f}")
    print(f"Average Volume: {data['volume'].mean():,.0f}")
    print(f"Total Return: {((data['close'].iloc[-1] / data['close'].iloc[0]) - 1) * 100:.2f}%")


def calculate_volatility(returns: pd.Series, window: int = 30) -> pd.Series:
    """
    Calculate rolling volatility
    
    Args:
        returns: Series of returns
        window: Rolling window period (default: 30)
    
    Returns:
        Series containing volatility values
    """
    return returns.rolling(window=window).std() * np.sqrt(252)  # Annualized
