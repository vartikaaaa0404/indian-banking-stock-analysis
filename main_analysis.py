"""
Indian Banking Stock Analysis - Main Script
Comprehensive analysis of 4 Indian bank stocks with technical indicators and visualizations
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import os
from datetime import datetime
from utils import calculate_rsi, calculate_sma, save_chart, print_summary_stats, calculate_volatility

# Set style for better visualizations
plt.style.use('seaborn-v0_8')
sns.set_palette("husl")

def main():
    """
    Main function to run complete stock analysis
    """
    print("🚀 Starting Indian Banking Stock Analysis...")
    print("=" * 60)
    
    # Create output directories if they don't exist
    os.makedirs('data/processed', exist_ok=True)
    os.makedirs('outputs/charts', exist_ok=True)
    os.makedirs('outputs/results', exist_ok=True)
    
    # SECTION 1: Data Loading & Cleaning
    print("\n📊 SECTION 1: Loading and Cleaning Data...")
    combined_data = load_and_clean_data()
    
    # SECTION 2: Exploratory Data Analysis
    print("\n📈 SECTION 2: Exploratory Data Analysis...")
    perform_exploratory_analysis(combined_data)
    
    # SECTION 3: Technical Indicators
    print("\n🔧 SECTION 3: Calculating Technical Indicators...")
    data_with_indicators = calculate_technical_indicators(combined_data)
    
    # SECTION 4: Technical Analysis Visualization
    print("\n📊 SECTION 4: Creating Technical Analysis Dashboard...")
    create_technical_dashboard(data_with_indicators)
    
    # SECTION 5: Analysis Summary
    print("\n📋 SECTION 5: Generating Analysis Summary...")
    generate_analysis_summary(data_with_indicators)
    
    print("\n✅ Analysis Complete! Check outputs/ folder for results.")


def load_and_clean_data():
    """
    Load Excel file and clean the data
    """
    print("Loading Excel file...")
    
    # Load all sheets from Excel file
    excel_file = 'data/raw/indian_banks_prices_full.xlsx'
    sheet_names = ['INDUSINDBK_Daily', 'KOTAKBANK_Daily', 'IDBI_Daily', 'IOB_Daily']
    
    all_data = []
    
    for sheet_name in sheet_names:
        print(f"Processing {sheet_name}...")
        
        # Read the sheet
        df = pd.read_excel(excel_file, sheet_name=sheet_name)
        
        # Clean the data - remove header rows and fix column names
        df = df.iloc[2:].reset_index(drop=True)  # Remove first 2 rows (header info)
        
        # Rename columns
        df.columns = ['Date', 'close', 'high', 'low', 'open', 'volume']
        
        # Convert datatypes
        df['Date'] = pd.to_datetime(df['Date'])
        df['close'] = pd.to_numeric(df['close'], errors='coerce')
        df['high'] = pd.to_numeric(df['high'], errors='coerce')
        df['low'] = pd.to_numeric(df['low'], errors='coerce')
        df['open'] = pd.to_numeric(df['open'], errors='coerce')
        df['volume'] = pd.to_numeric(df['volume'], errors='coerce')
        
        # Add bank name
        bank_name = sheet_name.replace('_Daily', '')
        df['Bank'] = bank_name
        
        # Remove rows with missing data
        df = df.dropna()
        
        all_data.append(df)
    
    # Combine all banks
    combined_data = pd.concat(all_data, ignore_index=True)
    
    # Sort by date and bank
    combined_data = combined_data.sort_values(['Bank', 'Date']).reset_index(drop=True)
    
    # Save cleaned data
    combined_data.to_csv('data/processed/cleaned_data.csv', index=False)
    
    print(f"✅ Data cleaning completed. {len(combined_data)} total records from {len(sheet_names)} banks")
    print(f"Date range: {combined_data['Date'].min()} to {combined_data['Date'].max()}")
    
    return combined_data


def perform_exploratory_analysis(data):
    """
    Perform exploratory data analysis and create visualizations
    """
    print("Calculating daily returns...")
    
    # Calculate daily returns for each bank
    banks = data['Bank'].unique()
    returns_data = []
    
    for bank in banks:
        bank_data = data[data['Bank'] == bank].copy()
        bank_data['daily_return'] = bank_data['close'].pct_change()
        returns_data.append(bank_data)
    
    returns_df = pd.concat(returns_data, ignore_index=True)
    
    # 1. All bank closing prices over time
    print("Creating price trends chart...")
    fig, ax = plt.subplots(figsize=(15, 8))
    
    for bank in banks:
        bank_data = data[data['Bank'] == bank]
        ax.plot(bank_data['Date'], bank_data['close'], label=bank, linewidth=2)
    
    ax.set_title('Indian Banking Stocks - Closing Prices Over Time', fontsize=16, fontweight='bold')
    ax.set_xlabel('Date', fontsize=12)
    ax.set_ylabel('Closing Price (₹)', fontsize=12)
    ax.legend(fontsize=12)
    ax.grid(True, alpha=0.3)
    
    save_chart(fig, 'outputs/charts/price_trends.png')
    
    # 2. Daily returns distribution
    print("Creating returns distribution chart...")
    fig, axes = plt.subplots(2, 2, figsize=(15, 12))
    axes = axes.ravel()
    
    for i, bank in enumerate(banks):
        bank_returns = returns_df[returns_df['Bank'] == bank]['daily_return'].dropna()
        axes[i].hist(bank_returns, bins=50, alpha=0.7, color=f'C{i}')
        axes[i].set_title(f'{bank} - Daily Returns Distribution', fontweight='bold')
        axes[i].set_xlabel('Daily Return')
        axes[i].set_ylabel('Frequency')
        axes[i].axvline(bank_returns.mean(), color='red', linestyle='--', label=f'Mean: {bank_returns.mean():.4f}')
        axes[i].legend()
    
    plt.suptitle('Daily Returns Distribution by Bank', fontsize=16, fontweight='bold')
    save_chart(fig, 'outputs/charts/returns_distribution.png')
    
    # 3. Correlation heatmap
    print("Creating correlation heatmap...")
    # Pivot data for correlation analysis
    pivot_data = data.pivot(index='Date', columns='Bank', values='close')
    correlation_matrix = pivot_data.corr()
    
    fig, ax = plt.subplots(figsize=(10, 8))
    sns.heatmap(correlation_matrix, annot=True, cmap='coolwarm', center=0, 
                square=True, fmt='.3f', cbar_kws={'label': 'Correlation Coefficient'})
    ax.set_title('Bank Stock Price Correlation Matrix', fontsize=16, fontweight='bold')
    
    save_chart(fig, 'outputs/charts/correlation_heatmap.png')
    
    # 4. Volume trends
    print("Creating volume analysis chart...")
    fig, ax = plt.subplots(figsize=(15, 8))
    
    for bank in banks:
        bank_data = data[data['Bank'] == bank]
        # Calculate 30-day moving average of volume
        bank_data['volume_ma'] = bank_data['volume'].rolling(window=30).mean()
        ax.plot(bank_data['Date'], bank_data['volume_ma'], label=f'{bank} (30-day MA)', linewidth=2)
    
    ax.set_title('Trading Volume Trends - 30-Day Moving Average', fontsize=16, fontweight='bold')
    ax.set_xlabel('Date', fontsize=12)
    ax.set_ylabel('Volume (30-day MA)', fontsize=12)
    ax.legend(fontsize=12)
    ax.grid(True, alpha=0.3)
    
    save_chart(fig, 'outputs/charts/volume_analysis.png')
    
    # Print key insights
    print("\n📊 KEY INSIGHTS FROM EXPLORATORY ANALYSIS:")
    print("-" * 50)
    
    # Most volatile bank
    volatilities = {}
    for bank in banks:
        bank_returns = returns_df[returns_df['Bank'] == bank]['daily_return'].dropna()
        volatilities[bank] = bank_returns.std() * np.sqrt(252)  # Annualized volatility
    
    most_volatile = max(volatilities, key=volatilities.get)
    print(f"Most Volatile Bank: {most_volatile} ({volatilities[most_volatile]:.1%} annual volatility)")
    
    # Highest correlation
    corr_pairs = []
    for i in range(len(correlation_matrix.columns)):
        for j in range(i+1, len(correlation_matrix.columns)):
            bank1 = correlation_matrix.columns[i]
            bank2 = correlation_matrix.columns[j]
            corr = correlation_matrix.iloc[i, j]
            corr_pairs.append((bank1, bank2, corr))
    
    highest_corr = max(corr_pairs, key=lambda x: x[2])
    print(f"Highest Correlation: {highest_corr[0]}-{highest_corr[1]} ({highest_corr[2]:.3f})")
    
    # Best performer
    total_returns = {}
    for bank in banks:
        bank_data = data[data['Bank'] == bank]
        total_return = (bank_data['close'].iloc[-1] / bank_data['close'].iloc[0]) - 1
        total_returns[bank] = total_return
    
    best_performer = max(total_returns, key=total_returns.get)
    print(f"Best Performer: {best_performer} ({total_returns[best_performer]:.1%} total return)")
    
    # Average volume leader
    avg_volumes = {}
    for bank in banks:
        bank_data = data[data['Bank'] == bank]
        avg_volumes[bank] = bank_data['volume'].mean()
    
    volume_leader = max(avg_volumes, key=avg_volumes.get)
    print(f"Volume Leader: {volume_leader} ({avg_volumes[volume_leader]:,.0f} avg daily volume)")


def calculate_technical_indicators(data):
    """
    Calculate technical indicators for all banks
    """
    print("Calculating technical indicators...")
    
    banks = data['Bank'].unique()
    enhanced_data = []
    
    for bank in banks:
        bank_data = data[data['Bank'] == bank].copy()
        
        # Calculate technical indicators
        bank_data['sma_20'] = calculate_sma(bank_data['close'], 20)
        bank_data['rsi_14'] = calculate_rsi(bank_data['close'], 14)
        bank_data['daily_return'] = bank_data['close'].pct_change()
        bank_data['volatility_30'] = calculate_volatility(bank_data['daily_return'], 30)
        
        # Price position relative to moving average
        bank_data['price_vs_sma'] = np.where(bank_data['close'] > bank_data['sma_20'], 'Above', 'Below')
        
        # Moving average crossover signals
        bank_data['sma_crossover'] = np.where(
            (bank_data['close'] > bank_data['sma_20']) & 
            (bank_data['close'].shift(1) <= bank_data['sma_20'].shift(1)), 
            'Buy', 
            np.where(
                (bank_data['close'] < bank_data['sma_20']) & 
                (bank_data['close'].shift(1) >= bank_data['sma_20'].shift(1)), 
                'Sell', 
                'Hold'
            )
        )
        
        enhanced_data.append(bank_data)
    
    enhanced_df = pd.concat(enhanced_data, ignore_index=True)
    
    # Save enhanced data
    enhanced_df.to_csv('data/processed/data_with_indicators.csv', index=False)
    
    print(f"✅ Technical indicators calculated and saved for {len(banks)} banks")
    
    return enhanced_df


def create_technical_dashboard(data):
    """
    Create comprehensive technical analysis dashboard
    """
    print("Creating technical analysis dashboard...")
    
    banks = data['Bank'].unique()
    
    # Create a comprehensive dashboard with 6 charts
    fig = plt.figure(figsize=(20, 24))
    
    # 1. Price + Moving Average overlay
    ax1 = plt.subplot(3, 2, 1)
    for bank in banks:
        bank_data = data[data['Bank'] == bank]
        ax1.plot(bank_data['Date'], bank_data['close'], label=f'{bank} Price', linewidth=1.5)
        ax1.plot(bank_data['Date'], bank_data['sma_20'], label=f'{bank} SMA20', linestyle='--', alpha=0.7)
    
    ax1.set_title('Price vs 20-Day Moving Average', fontweight='bold')
    ax1.set_xlabel('Date')
    ax1.set_ylabel('Price (₹)')
    ax1.legend(bbox_to_anchor=(1.05, 1), loc='upper left')
    ax1.grid(True, alpha=0.3)
    
    # 2. RSI charts
    ax2 = plt.subplot(3, 2, 2)
    for bank in banks:
        bank_data = data[data['Bank'] == bank]
        ax2.plot(bank_data['Date'], bank_data['rsi_14'], label=bank, linewidth=1.5)
    
    ax2.axhline(y=70, color='r', linestyle='--', alpha=0.7, label='Overbought (70)')
    ax2.axhline(y=30, color='g', linestyle='--', alpha=0.7, label='Oversold (30)')
    ax2.set_title('RSI (14-day) - All Banks', fontweight='bold')
    ax2.set_xlabel('Date')
    ax2.set_ylabel('RSI')
    ax2.legend(bbox_to_anchor=(1.05, 1), loc='upper left')
    ax2.grid(True, alpha=0.3)
    
    # 3. Volatility comparison
    ax3 = plt.subplot(3, 2, 3)
    for bank in banks:
        bank_data = data[data['Bank'] == bank]
        ax3.plot(bank_data['Date'], bank_data['volatility_30'], label=bank, linewidth=1.5)
    
    ax3.set_title('30-Day Rolling Volatility', fontweight='bold')
    ax3.set_xlabel('Date')
    ax3.set_ylabel('Annualized Volatility')
    ax3.legend(bbox_to_anchor=(1.05, 1), loc='upper left')
    ax3.grid(True, alpha=0.3)
    
    # 4. Price vs Volume relationship
    ax4 = plt.subplot(3, 2, 4)
    for bank in banks:
        bank_data = data[data['Bank'] == bank]
        scatter = ax4.scatter(bank_data['close'], bank_data['volume'], 
                            alpha=0.6, label=bank, s=20)
    
    ax4.set_title('Price vs Volume Relationship', fontweight='bold')
    ax4.set_xlabel('Closing Price (₹)')
    ax4.set_ylabel('Volume')
    ax4.legend(bbox_to_anchor=(1.05, 1), loc='upper left')
    ax4.grid(True, alpha=0.3)
    
    # 5. Moving average crossover signals
    ax5 = plt.subplot(3, 2, 5)
    for bank in banks:
        bank_data = data[data['Bank'] == bank]
        buy_signals = bank_data[bank_data['sma_crossover'] == 'Buy']
        sell_signals = bank_data[bank_data['sma_crossover'] == 'Sell']
        
        ax5.scatter(buy_signals['Date'], buy_signals['close'], 
                   color='green', marker='^', s=100, label=f'{bank} Buy' if bank == banks[0] else "")
        ax5.scatter(sell_signals['Date'], sell_signals['close'], 
                   color='red', marker='v', s=100, label=f'{bank} Sell' if bank == banks[0] else "")
    
    ax5.set_title('SMA Crossover Trading Signals', fontweight='bold')
    ax5.set_xlabel('Date')
    ax5.set_ylabel('Price (₹)')
    ax5.legend(bbox_to_anchor=(1.05, 1), loc='upper left')
    ax5.grid(True, alpha=0.3)
    
    # 6. Summary statistics table
    ax6 = plt.subplot(3, 2, 6)
    ax6.axis('tight')
    ax6.axis('off')
    
    # Calculate summary statistics
    summary_stats = []
    for bank in banks:
        bank_data = data[data['Bank'] == bank]
        total_return = (bank_data['close'].iloc[-1] / bank_data['close'].iloc[0]) - 1
        volatility = bank_data['daily_return'].std() * np.sqrt(252)
        sharpe_ratio = (total_return / volatility) if volatility > 0 else 0
        avg_volume = bank_data['volume'].mean()
        
        summary_stats.append([
            bank,
            f"{total_return:.2%}",
            f"{volatility:.2%}",
            f"{sharpe_ratio:.2f}",
            f"{avg_volume:,.0f}"
        ])
    
    table = ax6.table(cellText=summary_stats,
                     colLabels=['Bank', 'Total Return', 'Volatility', 'Sharpe Ratio', 'Avg Volume'],
                     cellLoc='center',
                     loc='center',
                     colWidths=[0.2, 0.2, 0.2, 0.2, 0.2])
    
    table.auto_set_font_size(False)
    table.set_fontsize(10)
    table.scale(1.2, 1.5)
    
    ax6.set_title('Summary Statistics Comparison', fontweight='bold', pad=20)
    
    plt.suptitle('Indian Banking Stocks - Technical Analysis Dashboard', 
                fontsize=20, fontweight='bold', y=0.98)
    
    save_chart(fig, 'outputs/charts/technical_dashboard.png')


def generate_analysis_summary(data):
    """
    Generate final analysis summary and insights
    """
    print("Generating analysis summary...")
    
    banks = data['Bank'].unique()
    
    # Calculate comprehensive statistics
    summary_data = []
    
    for bank in banks:
        bank_data = data[data['Bank'] == bank]
        
        # Basic statistics
        total_return = (bank_data['close'].iloc[-1] / bank_data['close'].iloc[0]) - 1
        volatility = bank_data['daily_return'].std() * np.sqrt(252)
        sharpe_ratio = (total_return / volatility) if volatility > 0 else 0
        max_drawdown = calculate_max_drawdown(bank_data['close'])
        
        # Technical indicators summary
        current_rsi = bank_data['rsi_14'].iloc[-1]
        price_vs_sma = bank_data['price_vs_sma'].iloc[-1]
        
        # Volume analysis
        avg_volume = bank_data['volume'].mean()
        volume_trend = bank_data['volume'].iloc[-30:].mean() / bank_data['volume'].iloc[-60:-30].mean() - 1
        
        summary_data.append({
            'Bank': bank,
            'Total_Return': total_return,
            'Volatility': volatility,
            'Sharpe_Ratio': sharpe_ratio,
            'Max_Drawdown': max_drawdown,
            'Current_RSI': current_rsi,
            'Price_vs_SMA': price_vs_sma,
            'Avg_Volume': avg_volume,
            'Volume_Trend': volume_trend
        })
    
    summary_df = pd.DataFrame(summary_data)
    
    # Save summary to CSV
    summary_df.to_csv('outputs/results/analysis_summary.csv', index=False)
    
    # Print comprehensive analysis
    print("\n" + "="*60)
    print("📊 COMPREHENSIVE ANALYSIS SUMMARY")
    print("="*60)
    
    # Performance ranking
    print("\n🏆 PERFORMANCE RANKING:")
    performance_ranked = summary_df.sort_values('Total_Return', ascending=False)
    for i, (_, row) in enumerate(performance_ranked.iterrows(), 1):
        print(f"{i}. {row['Bank']}: {row['Total_Return']:.2%} return")
    
    # Risk analysis
    print("\n⚠️ RISK ANALYSIS:")
    risk_ranked = summary_df.sort_values('Volatility', ascending=False)
    for i, (_, row) in enumerate(risk_ranked.iterrows(), 1):
        print(f"{i}. {row['Bank']}: {row['Volatility']:.2%} volatility")
    
    # Sharpe ratio ranking
    print("\n📈 RISK-ADJUSTED RETURNS (Sharpe Ratio):")
    sharpe_ranked = summary_df.sort_values('Sharpe_Ratio', ascending=False)
    for i, (_, row) in enumerate(sharpe_ranked.iterrows(), 1):
        print(f"{i}. {row['Bank']}: {row['Sharpe_Ratio']:.2f}")
    
    # Technical analysis insights
    print("\n🔧 TECHNICAL ANALYSIS INSIGHTS:")
    for _, row in summary_df.iterrows():
        rsi_status = "Overbought" if row['Current_RSI'] > 70 else "Oversold" if row['Current_RSI'] < 30 else "Neutral"
        print(f"{row['Bank']}: RSI = {row['Current_RSI']:.1f} ({rsi_status}), Price {row['Price_vs_SMA']} SMA20")
    
    # Volume analysis
    print("\n📊 VOLUME ANALYSIS:")
    volume_ranked = summary_df.sort_values('Avg_Volume', ascending=False)
    for i, (_, row) in enumerate(volume_ranked.iterrows(), 1):
        trend = "↗️" if row['Volume_Trend'] > 0.1 else "↘️" if row['Volume_Trend'] < -0.1 else "→"
        print(f"{i}. {row['Bank']}: {row['Avg_Volume']:,.0f} avg volume {trend}")
    
    # Investment recommendations
    print("\n💡 INVESTMENT INSIGHTS:")
    best_sharpe = summary_df.loc[summary_df['Sharpe_Ratio'].idxmax()]
    lowest_vol = summary_df.loc[summary_df['Volatility'].idxmin()]
    highest_volume = summary_df.loc[summary_df['Avg_Volume'].idxmax()]
    
    print(f"• Best Risk-Adjusted Returns: {best_sharpe['Bank']} (Sharpe: {best_sharpe['Sharpe_Ratio']:.2f})")
    print(f"• Most Stable: {lowest_vol['Bank']} (Volatility: {lowest_vol['Volatility']:.2%})")
    print(f"• Most Liquid: {highest_volume['Bank']} (Avg Volume: {highest_volume['Avg_Volume']:,.0f})")
    
    # Market timing insights
    print("\n⏰ MARKET TIMING INSIGHTS:")
    oversold_banks = summary_df[summary_df['Current_RSI'] < 30]
    overbought_banks = summary_df[summary_df['Current_RSI'] > 70]
    
    if not oversold_banks.empty:
        print(f"• Potential Buy Opportunities: {', '.join(oversold_banks['Bank'].tolist())} (RSI < 30)")
    if not overbought_banks.empty:
        print(f"• Potential Sell Signals: {', '.join(overbought_banks['Bank'].tolist())} (RSI > 70)")
    
    print("\n✅ Analysis complete! Check outputs/ folder for detailed results and charts.")


def calculate_max_drawdown(prices):
    """
    Calculate maximum drawdown from peak
    """
    peak = prices.expanding().max()
    drawdown = (prices - peak) / peak
    return drawdown.min()


if __name__ == "__main__":
    main()
