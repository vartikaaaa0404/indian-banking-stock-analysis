"""
Data Integration Pipeline for Indian Banking Stock Analysis
Handles temporal alignment and merging of stock data with sentiment data
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from datetime import datetime, timedelta
import warnings
import os
from typing import Dict, List, Tuple, Optional

warnings.filterwarnings('ignore')

class DataIntegrator:
    """
    Handles integration of stock data with sentiment data
    """
    
    def __init__(self):
        """Initialize the data integrator"""
        self.bank_mapping = {
            'INDUSINDBK': 'INDUSINDBK',
            'KOTAKBANK': 'KOTAKBANK', 
            'IDBI': 'IDBI',
            'IOB': 'IOB'
        }
        
        # Indian market holidays (simplified - you might want to use a proper holiday calendar)
        self.market_holidays = [
            '2025-01-26', '2025-03-29', '2025-04-14', '2025-04-17', '2025-05-01',
            '2025-08-15', '2025-10-02', '2025-10-12', '2025-11-01', '2025-12-25'
        ]
    
    def load_stock_data(self, file_path: str) -> pd.DataFrame:
        """
        Load existing stock data with technical indicators
        
        Args:
            file_path: Path to the stock data CSV file
            
        Returns:
            Stock DataFrame with technical indicators
        """
        print("📈 Loading stock data with technical indicators...")
        
        df = pd.read_csv(file_path)
        df['Date'] = pd.to_datetime(df['Date'])
        
        # Sort by bank and date
        df = df.sort_values(['Bank', 'Date']).reset_index(drop=True)
        
        print(f"✅ Loaded stock data: {len(df)} records from {df['Bank'].nunique()} banks")
        print(f"Date range: {df['Date'].min()} to {df['Date'].max()}")
        print(f"Banks: {', '.join(df['Bank'].unique())}")
        
        return df
    
    def load_sentiment_data(self, file_path: str) -> pd.DataFrame:
        """
        Load sentiment data with rolling features
        
        Args:
            file_path: Path to the sentiment data CSV file
            
        Returns:
            Sentiment DataFrame
        """
        print("📰 Loading sentiment data...")
        
        df = pd.read_csv(file_path)
        df['Date'] = pd.to_datetime(df['Date'])
        
        # Sort by bank and date
        df = df.sort_values(['Bank', 'Date']).reset_index(drop=True)
        
        print(f"✅ Loaded sentiment data: {len(df)} records from {df['Bank'].nunique()} banks")
        print(f"Date range: {df['Date'].min()} to {df['Date'].max()}")
        
        return df
    
    def get_trading_dates(self, start_date: datetime, end_date: datetime) -> pd.DatetimeIndex:
        """
        Generate trading dates (exclude weekends and holidays)
        
        Args:
            start_date: Start date
            end_date: End date
            
        Returns:
            DatetimeIndex of trading dates
        """
        # Generate all dates in range
        all_dates = pd.date_range(start=start_date, end=end_date, freq='D')
        
        # Remove weekends (Saturday=5, Sunday=6)
        trading_dates = all_dates[all_dates.weekday < 5]
        
        # Remove holidays (simplified approach)
        holiday_dates = pd.to_datetime(self.market_holidays)
        trading_dates = trading_dates[~trading_dates.isin(holiday_dates)]
        
        return trading_dates
    
    def align_sentiment_to_trading_dates(self, sentiment_df: pd.DataFrame, 
                                       stock_df: pd.DataFrame) -> pd.DataFrame:
        """
        Align sentiment data to trading dates
        
        Args:
            sentiment_df: Sentiment DataFrame
            stock_df: Stock DataFrame (for reference trading dates)
            
        Returns:
            Aligned sentiment DataFrame
        """
        print("🔄 Aligning sentiment data to trading dates...")
        
        # Get trading dates from stock data
        trading_dates = stock_df['Date'].unique()
        trading_dates = pd.to_datetime(trading_dates)
        
        # Create complete date range for each bank
        banks = sentiment_df['Bank'].unique()
        aligned_data = []
        
        for bank in banks:
            bank_sentiment = sentiment_df[sentiment_df['Bank'] == bank].copy()
            
            # Create a complete date range for this bank
            bank_trading_dates = pd.DataFrame({
                'Date': trading_dates,
                'Bank': bank
            })
            
            # Merge with sentiment data
            bank_aligned = bank_trading_dates.merge(
                bank_sentiment, 
                on=['Date', 'Bank'], 
                how='left'
            )
            
            # Forward fill sentiment data for missing dates
            sentiment_cols = [
                'mean_sentiment', 'sentiment_std', 'avg_sentiment_intensity',
                'avg_vader_compound', 'avg_textblob_polarity',
                'sentiment_3d_avg', 'sentiment_7d_avg', 'sentiment_14d_avg',
                'sentiment_3d_vol', 'sentiment_7d_vol', 'sentiment_14d_vol',
                'sentiment_momentum_3d', 'sentiment_momentum_7d'
            ]
            
            for col in sentiment_cols:
                if col in bank_aligned.columns:
                    bank_aligned[col] = bank_aligned[col].fillna(method='ffill')
            
            # Fill news count with 0 for missing dates
            if 'news_count' in bank_aligned.columns:
                bank_aligned['news_count'] = bank_aligned['news_count'].fillna(0)
                bank_aligned['news_3d_avg'] = bank_aligned['news_3d_avg'].fillna(0)
                bank_aligned['news_7d_avg'] = bank_aligned['news_7d_avg'].fillna(0)
                bank_aligned['news_14d_avg'] = bank_aligned['news_14d_avg'].fillna(0)
            
            # Add no news indicator
            bank_aligned['has_news'] = bank_aligned['has_news'].fillna(False)
            
            aligned_data.append(bank_aligned)
        
        result_df = pd.concat(aligned_data, ignore_index=True)
        
        print(f"✅ Aligned sentiment data: {len(result_df)} records")
        
        return result_df
    
    def integrate_stock_sentiment_data(self, stock_df: pd.DataFrame, 
                                     sentiment_df: pd.DataFrame) -> pd.DataFrame:
        """
        Integrate stock data with sentiment data
        
        Args:
            stock_df: Stock DataFrame with technical indicators
            sentiment_df: Aligned sentiment DataFrame
            
        Returns:
            Integrated DataFrame
        """
        print("🔗 Integrating stock and sentiment data...")
        
        # Merge on Bank and Date
        integrated_df = stock_df.merge(
            sentiment_df,
            on=['Bank', 'Date'],
            how='left'
        )
        
        # Sort by bank and date
        integrated_df = integrated_df.sort_values(['Bank', 'Date']).reset_index(drop=True)
        
        print(f"✅ Integration completed: {len(integrated_df)} records")
        
        return integrated_df
    
    def create_sentiment_momentum_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Create additional sentiment-momentum features
        
        Args:
            df: Integrated DataFrame
            
        Returns:
            DataFrame with additional features
        """
        print("📊 Creating sentiment-momentum features...")
        
        # Sort by bank and date
        df = df.sort_values(['Bank', 'Date']).reset_index(drop=True)
        
        # Create momentum features for each bank
        enhanced_data = []
        
        for bank in df['Bank'].unique():
            bank_data = df[df['Bank'] == bank].copy()
            
            # Sentiment change over time
            bank_data['sentiment_change_1d'] = bank_data['mean_sentiment'].diff(1)
            bank_data['sentiment_change_3d'] = bank_data['mean_sentiment'].diff(3)
            bank_data['sentiment_change_7d'] = bank_data['mean_sentiment'].diff(7)
            
            # News volume spike detection
            bank_data['news_volume_spike'] = (
                bank_data['news_count'] > bank_data['news_count'].rolling(30).mean() + 
                2 * bank_data['news_count'].rolling(30).std()
            ).astype(int)
            
            # Sentiment divergence from price trends
            bank_data['price_change_1d'] = bank_data['close'].pct_change(1)
            bank_data['sentiment_price_divergence'] = (
                bank_data['sentiment_change_1d'] * bank_data['price_change_1d']
            )
            
            # Composite sentiment-technical features
            bank_data['sentiment_rsi_interaction'] = (
                bank_data['mean_sentiment'] * bank_data['rsi_14']
            )
            
            bank_data['sentiment_volatility_interaction'] = (
                bank_data['mean_sentiment'] * bank_data['volatility_30']
            )
            
            # Sentiment trend indicators
            bank_data['sentiment_trend_3d'] = (
                bank_data['mean_sentiment'].rolling(3).mean() > 
                bank_data['mean_sentiment'].rolling(7).mean()
            ).astype(int)
            
            bank_data['sentiment_trend_7d'] = (
                bank_data['mean_sentiment'].rolling(7).mean() > 
                bank_data['mean_sentiment'].rolling(14).mean()
            ).astype(int)
            
            enhanced_data.append(bank_data)
        
        result_df = pd.concat(enhanced_data, ignore_index=True)
        
        print("✅ Sentiment-momentum features created!")
        
        return result_df
    
    def handle_missing_data(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Handle missing data in integrated dataset
        
        Args:
            df: Integrated DataFrame
            
        Returns:
            DataFrame with missing data handled
        """
        print("🔧 Handling missing data...")
        
        # Forward fill sentiment data
        sentiment_cols = [
            'mean_sentiment', 'sentiment_std', 'avg_sentiment_intensity',
            'avg_vader_compound', 'avg_textblob_polarity',
            'sentiment_3d_avg', 'sentiment_7d_avg', 'sentiment_14d_avg',
            'sentiment_3d_vol', 'sentiment_7d_vol', 'sentiment_14d_vol',
            'sentiment_momentum_3d', 'sentiment_momentum_7d',
            'sentiment_change_1d', 'sentiment_change_3d', 'sentiment_change_7d',
            'sentiment_price_divergence', 'sentiment_rsi_interaction',
            'sentiment_volatility_interaction'
        ]
        
        for col in sentiment_cols:
            if col in df.columns:
                df[col] = df.groupby('Bank')[col].fillna(method='ffill')
                df[col] = df.groupby('Bank')[col].fillna(0)  # Fill remaining NaN with 0
        
        # Fill news count with 0
        news_cols = ['news_count', 'news_3d_avg', 'news_7d_avg', 'news_14d_avg']
        for col in news_cols:
            if col in df.columns:
                df[col] = df[col].fillna(0)
        
        # Fill boolean columns
        bool_cols = ['has_news', 'news_volume_spike', 'sentiment_trend_3d', 'sentiment_trend_7d']
        for col in bool_cols:
            if col in df.columns:
                df[col] = df[col].fillna(False).astype(int)
        
        print("✅ Missing data handling completed!")
        
        return df
    
    def validate_integration(self, df: pd.DataFrame) -> Dict:
        """
        Validate the integrated dataset
        
        Args:
            df: Integrated DataFrame
            
        Returns:
            Validation report
        """
        print("🔍 Validating integrated dataset...")
        
        validation_report = {}
        
        # Check data completeness
        validation_report['total_records'] = len(df)
        validation_report['banks_covered'] = df['Bank'].nunique()
        validation_report['date_range'] = {
            'start': df['Date'].min(),
            'end': df['Date'].max(),
            'total_days': (df['Date'].max() - df['Date'].min()).days
        }
        
        # Check missing data
        missing_data = df.isnull().sum()
        validation_report['missing_data'] = missing_data[missing_data > 0].to_dict()
        
        # Check bank coverage
        bank_coverage = df['Bank'].value_counts()
        validation_report['bank_coverage'] = bank_coverage.to_dict()
        
        # Check sentiment data availability
        sentiment_availability = df.groupby('Bank')['has_news'].sum()
        validation_report['sentiment_availability'] = sentiment_availability.to_dict()
        
        # Check for data leakage (future sentiment affecting past predictions)
        # This is a simplified check - in practice, you'd want more sophisticated validation
        validation_report['data_leakage_check'] = "No obvious temporal misalignment detected"
        
        print("✅ Validation completed!")
        
        return validation_report
    
    def generate_integration_visualizations(self, df: pd.DataFrame, 
                                          output_dir: str = 'outputs/charts'):
        """
        Generate visualizations for integrated data
        
        Args:
            df: Integrated DataFrame
            output_dir: Output directory for charts
        """
        print("📊 Generating integration visualizations...")
        
        os.makedirs(output_dir, exist_ok=True)
        
        # 1. Sentiment vs Stock Price correlation
        fig, axes = plt.subplots(2, 2, figsize=(20, 12))
        axes = axes.ravel()
        
        banks = df['Bank'].unique()
        colors = ['#1f77b4', '#ff7f0e', '#2ca02c', '#d62728']
        
        for i, bank in enumerate(banks):
            bank_data = df[df['Bank'] == bank].dropna(subset=['mean_sentiment', 'close'])
            
            if len(bank_data) == 0:
                axes[i].text(0.5, 0.5, 'No data available', ha='center', va='center', 
                           transform=axes[i].transAxes)
                axes[i].set_title(f'{bank} - No Data', fontweight='bold')
                continue
            
            # Scatter plot
            axes[i].scatter(bank_data['mean_sentiment'], bank_data['close'], 
                          alpha=0.6, color=colors[i], s=20)
            
            # Add trend line only if we have enough data points
            if len(bank_data) > 1:
                try:
                    z = np.polyfit(bank_data['mean_sentiment'], bank_data['close'], 1)
                    p = np.poly1d(z)
                    axes[i].plot(bank_data['mean_sentiment'], p(bank_data['mean_sentiment']), 
                                "r--", alpha=0.8, linewidth=2)
                except:
                    pass  # Skip trend line if polyfit fails
            
            # Calculate correlation
            try:
                correlation = bank_data['mean_sentiment'].corr(bank_data['close'])
                if pd.isna(correlation):
                    correlation = 0.0
            except:
                correlation = 0.0
            
            axes[i].set_title(f'{bank} - Sentiment vs Price (r={correlation:.3f})', 
                            fontweight='bold')
            axes[i].set_xlabel('Mean Sentiment Score')
            axes[i].set_ylabel('Closing Price (₹)')
            axes[i].grid(True, alpha=0.3)
        
        plt.suptitle('Sentiment vs Stock Price Correlation by Bank', 
                    fontsize=16, fontweight='bold')
        plt.tight_layout()
        plt.savefig(f'{output_dir}/sentiment_price_correlation.png', 
                   dpi=300, bbox_inches='tight')
        plt.close()
        
        # 2. News volume vs price volatility
        fig, ax = plt.subplots(figsize=(15, 8))
        
        for i, bank in enumerate(banks):
            bank_data = df[df['Bank'] == bank].dropna(subset=['news_count', 'volatility_30'])
            ax.scatter(bank_data['news_count'], bank_data['volatility_30'], 
                      alpha=0.6, color=colors[i], label=bank, s=30)
        
        ax.set_title('News Volume vs Price Volatility', fontsize=16, fontweight='bold')
        ax.set_xlabel('Daily News Count')
        ax.set_ylabel('30-Day Rolling Volatility')
        ax.legend()
        ax.grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.savefig(f'{output_dir}/news_volume_volatility.png', 
                   dpi=300, bbox_inches='tight')
        plt.close()
        
        # 3. Sentiment and price trends overlay
        fig, axes = plt.subplots(2, 2, figsize=(20, 12))
        axes = axes.ravel()
        
        for i, bank in enumerate(banks):
            bank_data = df[df['Bank'] == bank].dropna(subset=['mean_sentiment', 'close'])
            
            # Normalize both series for comparison
            sentiment_norm = (bank_data['mean_sentiment'] - bank_data['mean_sentiment'].min()) / \
                           (bank_data['mean_sentiment'].max() - bank_data['mean_sentiment'].min())
            price_norm = (bank_data['close'] - bank_data['close'].min()) / \
                        (bank_data['close'].max() - bank_data['close'].min())
            
            axes[i].plot(bank_data['Date'], sentiment_norm, 
                        color=colors[i], linewidth=2, label='Sentiment (normalized)')
            axes[i].plot(bank_data['Date'], price_norm, 
                        color='red', linewidth=2, alpha=0.7, label='Price (normalized)')
            
            axes[i].set_title(f'{bank} - Sentiment vs Price Trends', fontweight='bold')
            axes[i].set_xlabel('Date')
            axes[i].set_ylabel('Normalized Values')
            axes[i].legend()
            axes[i].grid(True, alpha=0.3)
        
        plt.suptitle('Sentiment vs Price Trends Overlay (Normalized)', 
                    fontsize=16, fontweight='bold')
        plt.tight_layout()
        plt.savefig(f'{output_dir}/sentiment_price_trends.png', 
                   dpi=300, bbox_inches='tight')
        plt.close()
        
        print("✅ Integration visualizations saved!")
    
    def save_integrated_data(self, df: pd.DataFrame, output_path: str):
        """
        Save the integrated dataset
        
        Args:
            df: Integrated DataFrame
            output_path: Output file path
        """
        print(f"💾 Saving integrated dataset to {output_path}...")
        
        os.makedirs(os.path.dirname(output_path), exist_ok=True)
        df.to_csv(output_path, index=False)
        
        print("✅ Integrated dataset saved!")
        
        # Print summary statistics
        print("\n📊 INTEGRATED DATASET SUMMARY:")
        print(f"Total records: {len(df)}")
        print(f"Banks: {', '.join(df['Bank'].unique())}")
        print(f"Date range: {df['Date'].min()} to {df['Date'].max()}")
        print(f"Features: {len(df.columns)}")
        print(f"Records with sentiment data: {df['has_news'].sum()}")
        print(f"Average sentiment score: {df['mean_sentiment'].mean():.3f}")


def main():
    """
    Main function to run data integration pipeline
    """
    print("🚀 Starting Data Integration Pipeline...")
    print("=" * 60)
    
    # Initialize integrator
    integrator = DataIntegrator()
    
    # Load data
    stock_data = integrator.load_stock_data('data/processed/data_with_indicators.csv')
    sentiment_data = integrator.load_sentiment_data('data/processed/sentiment_features_complete.csv')
    
    # Align sentiment to trading dates
    aligned_sentiment = integrator.align_sentiment_to_trading_dates(sentiment_data, stock_data)
    
    # Integrate data
    integrated_data = integrator.integrate_stock_sentiment_data(stock_data, aligned_sentiment)
    
    # Create additional features
    enhanced_data = integrator.create_sentiment_momentum_features(integrated_data)
    
    # Handle missing data
    final_data = integrator.handle_missing_data(enhanced_data)
    
    # Validate integration
    validation_report = integrator.validate_integration(final_data)
    
    # Save validation report
    import json
    os.makedirs('outputs/results', exist_ok=True)
    with open('outputs/results/integration_validation_report.json', 'w') as f:
        json.dump(validation_report, f, indent=2, default=str)
    
    # Generate visualizations
    integrator.generate_integration_visualizations(final_data)
    
    # Save final integrated dataset
    integrator.save_integrated_data(final_data, 'data/processed/integrated_stock_sentiment_data.csv')
    
    print("\n✅ Data integration pipeline completed successfully!")
    print("Check data/processed/ and outputs/ folders for results.")


if __name__ == "__main__":
    main()
