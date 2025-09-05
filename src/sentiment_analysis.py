"""
Sentiment Analysis Pipeline for Indian Banking Stock Analysis
Implements hybrid sentiment analysis using VADER, TextBlob, and banking-specific keywords
"""

import pandas as pd
import numpy as np
from textblob import TextBlob
from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer
import matplotlib.pyplot as plt
import seaborn as sns
from datetime import datetime, timedelta
import warnings
import os
import re
from typing import Dict, List, Tuple, Optional

warnings.filterwarnings('ignore')

class BankingSentimentAnalyzer:
    """
    Hybrid sentiment analyzer specifically designed for banking news
    """
    
    def __init__(self):
        """Initialize the sentiment analyzer with banking-specific keywords"""
        self.vader_analyzer = SentimentIntensityAnalyzer()
        
        # Banking-specific positive keywords
        self.positive_keywords = [
            'profit', 'growth', 'surge', 'gain', 'boost', 'strong', 'robust', 
            'upgrade', 'bullish', 'rally', 'recovery', 'expansion', 'acquisition', 
            'merger', 'dividend', 'buyback', 'beat', 'exceed', 'outperform',
            'increase', 'rise', 'climb', 'soar', 'jump', 'leap', 'advance',
            'success', 'achievement', 'milestone', 'record', 'breakthrough',
            'positive', 'optimistic', 'confident', 'stable', 'secure', 'solid'
        ]
        
        # Banking-specific negative keywords
        self.negative_keywords = [
            'loss', 'decline', 'fall', 'drop', 'crash', 'weak', 'downgrade', 
            'bearish', 'crisis', 'concern', 'warning', 'risk', 'fraud', 'scandal', 
            'penalty', 'fine', 'lawsuit', 'investigation', 'default', 'npa',
            'decrease', 'plunge', 'tumble', 'slump', 'collapse', 'deteriorate',
            'failure', 'problem', 'issue', 'trouble', 'difficulty', 'challenge',
            'negative', 'pessimistic', 'uncertain', 'volatile', 'unstable', 'risky'
        ]
        
        # Bank name mapping for consistency
        self.bank_mapping = {
            'IndusInd Bank': 'INDUSINDBK',
            'Kotak Mahindra Bank': 'KOTAKBANK', 
            'Kotak Bank': 'KOTAKBANK',
            'IDBI Bank': 'IDBI',
            'Indian Overseas Bank': 'IOB',
            'IOB': 'IOB'
        }
    
    def load_news_data(self, file_path: str) -> pd.DataFrame:
        """
        Load and clean news data
        
        Args:
            file_path: Path to the news CSV file
            
        Returns:
            Cleaned news DataFrame
        """
        print("📰 Loading news data...")
        
        # Load the data
        df = pd.read_csv(file_path)
        
        # Clean and standardize data
        df['Date'] = pd.to_datetime(df['Date'], errors='coerce')
        df['Headline'] = df['Headline'].astype(str).str.strip()
        df['Bank'] = df['Bank'].str.strip()
        
        # Map bank names to standard format
        df['Bank'] = df['Bank'].map(self.bank_mapping).fillna(df['Bank'])
        
        # Remove rows with missing critical data
        df = df.dropna(subset=['Date', 'Headline', 'Bank'])
        
        # Filter for valid banks
        valid_banks = ['INDUSINDBK', 'KOTAKBANK', 'IDBI', 'IOB']
        df = df[df['Bank'].isin(valid_banks)]
        
        print(f"✅ Loaded {len(df)} news articles from {df['Bank'].nunique()} banks")
        print(f"Date range: {df['Date'].min()} to {df['Date'].max()}")
        print(f"Banks covered: {', '.join(df['Bank'].unique())}")
        
        return df
    
    def calculate_sentiment_scores(self, text: str) -> Dict[str, float]:
        """
        Calculate sentiment scores using hybrid approach
        
        Args:
            text: News headline text
            
        Returns:
            Dictionary with sentiment scores
        """
        # Clean text
        text = str(text).lower().strip()
        
        # VADER sentiment
        vader_scores = self.vader_analyzer.polarity_scores(text)
        vader_compound = vader_scores['compound']
        
        # TextBlob sentiment
        blob = TextBlob(text)
        textblob_polarity = blob.sentiment.polarity
        
        # Keyword-based sentiment
        positive_count = sum(1 for word in self.positive_keywords if word in text)
        negative_count = sum(1 for word in self.negative_keywords if word in text)
        
        # Normalize keyword scores
        total_keywords = positive_count + negative_count
        if total_keywords > 0:
            keyword_score = (positive_count - negative_count) / total_keywords
        else:
            keyword_score = 0.0
        
        # Composite sentiment score (weighted combination)
        # Weights: VADER (40%), TextBlob (30%), Keywords (30%)
        composite_score = (0.4 * vader_compound + 
                          0.3 * textblob_polarity + 
                          0.3 * keyword_score)
        
        # Clamp to [-1, 1] range
        composite_score = np.clip(composite_score, -1, 1)
        
        return {
            'vader_compound': vader_compound,
            'textblob_polarity': textblob_polarity,
            'keyword_score': keyword_score,
            'composite_sentiment': composite_score,
            'positive_keywords': positive_count,
            'negative_keywords': negative_count
        }
    
    def apply_sentiment_analysis(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Apply sentiment analysis to all news headlines
        
        Args:
            df: News DataFrame
            
        Returns:
            DataFrame with sentiment scores
        """
        print("🔍 Applying sentiment analysis...")
        
        # Initialize sentiment columns
        sentiment_columns = [
            'vader_compound', 'textblob_polarity', 'keyword_score', 
            'composite_sentiment', 'positive_keywords', 'negative_keywords'
        ]
        
        for col in sentiment_columns:
            df[col] = 0.0
        
        # Apply sentiment analysis to each headline
        for idx, row in df.iterrows():
            if idx % 50 == 0:
                print(f"Processing article {idx + 1}/{len(df)}...")
            
            scores = self.calculate_sentiment_scores(row['Headline'])
            for col in sentiment_columns:
                df.at[idx, col] = scores[col]
        
        # Add sentiment categories
        df['sentiment_category'] = pd.cut(
            df['composite_sentiment'], 
            bins=[-np.inf, -0.1, 0.1, np.inf], 
            labels=['Negative', 'Neutral', 'Positive']
        )
        
        # Add sentiment intensity (absolute value)
        df['sentiment_intensity'] = np.abs(df['composite_sentiment'])
        
        print("✅ Sentiment analysis completed!")
        
        return df
    
    def aggregate_daily_sentiment(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Aggregate sentiment scores by bank and date
        
        Args:
            df: DataFrame with sentiment scores
            
        Returns:
            Daily aggregated sentiment DataFrame
        """
        print("📊 Aggregating daily sentiment by bank...")
        
        # Group by bank and date
        daily_agg = df.groupby(['Bank', 'Date']).agg({
            'composite_sentiment': ['mean', 'std', 'count'],
            'sentiment_intensity': 'mean',
            'positive_keywords': 'sum',
            'negative_keywords': 'sum',
            'vader_compound': 'mean',
            'textblob_polarity': 'mean'
        }).reset_index()
        
        # Flatten column names
        daily_agg.columns = [
            'Bank', 'Date', 'mean_sentiment', 'sentiment_std', 'news_count',
            'avg_sentiment_intensity', 'total_positive_keywords', 'total_negative_keywords',
            'avg_vader_compound', 'avg_textblob_polarity'
        ]
        
        # Fill NaN values for days with single news article
        daily_agg['sentiment_std'] = daily_agg['sentiment_std'].fillna(0)
        
        # Add no news indicator
        daily_agg['has_news'] = True
        
        print(f"✅ Daily aggregation completed for {len(daily_agg)} bank-days")
        
        return daily_agg
    
    def create_rolling_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Create rolling sentiment features
        
        Args:
            df: Daily aggregated sentiment DataFrame
            
        Returns:
            DataFrame with rolling features
        """
        print("📈 Creating rolling sentiment features...")
        
        # Sort by bank and date
        df = df.sort_values(['Bank', 'Date']).reset_index(drop=True)
        
        # Create rolling features for each bank
        rolling_features = []
        
        for bank in df['Bank'].unique():
            bank_data = df[df['Bank'] == bank].copy()
            
            # Rolling averages
            bank_data['sentiment_3d_avg'] = bank_data['mean_sentiment'].rolling(3, min_periods=1).mean()
            bank_data['sentiment_7d_avg'] = bank_data['mean_sentiment'].rolling(7, min_periods=1).mean()
            bank_data['sentiment_14d_avg'] = bank_data['mean_sentiment'].rolling(14, min_periods=1).mean()
            
            # Rolling volatility
            bank_data['sentiment_3d_vol'] = bank_data['mean_sentiment'].rolling(3, min_periods=1).std()
            bank_data['sentiment_7d_vol'] = bank_data['mean_sentiment'].rolling(7, min_periods=1).std()
            bank_data['sentiment_14d_vol'] = bank_data['mean_sentiment'].rolling(14, min_periods=1).std()
            
            # Rolling news volume
            bank_data['news_3d_avg'] = bank_data['news_count'].rolling(3, min_periods=1).mean()
            bank_data['news_7d_avg'] = bank_data['news_count'].rolling(7, min_periods=1).mean()
            bank_data['news_14d_avg'] = bank_data['news_count'].rolling(14, min_periods=1).mean()
            
            # Sentiment momentum (change over time)
            bank_data['sentiment_momentum_3d'] = bank_data['mean_sentiment'].diff(3)
            bank_data['sentiment_momentum_7d'] = bank_data['mean_sentiment'].diff(7)
            
            rolling_features.append(bank_data)
        
        result_df = pd.concat(rolling_features, ignore_index=True)
        
        print("✅ Rolling features created!")
        
        return result_df
    
    def generate_sentiment_visualizations(self, df: pd.DataFrame, output_dir: str = 'outputs/charts'):
        """
        Generate sentiment analysis visualizations
        
        Args:
            df: DataFrame with sentiment data
            output_dir: Output directory for charts
        """
        print("📊 Generating sentiment visualizations...")
        
        os.makedirs(output_dir, exist_ok=True)
        
        # 1. Sentiment time series by bank
        fig, axes = plt.subplots(2, 2, figsize=(20, 12))
        axes = axes.ravel()
        
        banks = df['Bank'].unique()
        colors = ['#1f77b4', '#ff7f0e', '#2ca02c', '#d62728']
        
        for i, bank in enumerate(banks):
            bank_data = df[df['Bank'] == bank]
            
            axes[i].plot(bank_data['Date'], bank_data['mean_sentiment'], 
                        color=colors[i], linewidth=2, label='Mean Sentiment')
            axes[i].fill_between(bank_data['Date'], 
                                bank_data['mean_sentiment'] - bank_data['sentiment_std'],
                                bank_data['mean_sentiment'] + bank_data['sentiment_std'],
                                alpha=0.3, color=colors[i])
            
            axes[i].axhline(y=0, color='black', linestyle='--', alpha=0.5)
            axes[i].set_title(f'{bank} - Daily Sentiment Scores', fontweight='bold')
            axes[i].set_xlabel('Date')
            axes[i].set_ylabel('Sentiment Score')
            axes[i].grid(True, alpha=0.3)
            axes[i].legend()
        
        plt.suptitle('Sentiment Analysis by Bank - Time Series', fontsize=16, fontweight='bold')
        plt.tight_layout()
        plt.savefig(f'{output_dir}/sentiment_timeseries.png', dpi=300, bbox_inches='tight')
        plt.close()
        
        # 2. Sentiment distribution histograms
        fig, axes = plt.subplots(2, 2, figsize=(15, 10))
        axes = axes.ravel()
        
        for i, bank in enumerate(banks):
            bank_data = df[df['Bank'] == bank]
            axes[i].hist(bank_data['mean_sentiment'], bins=30, alpha=0.7, 
                        color=colors[i], edgecolor='black')
            axes[i].axvline(bank_data['mean_sentiment'].mean(), color='red', 
                           linestyle='--', linewidth=2, label=f'Mean: {bank_data["mean_sentiment"].mean():.3f}')
            axes[i].set_title(f'{bank} - Sentiment Distribution', fontweight='bold')
            axes[i].set_xlabel('Sentiment Score')
            axes[i].set_ylabel('Frequency')
            axes[i].legend()
            axes[i].grid(True, alpha=0.3)
        
        plt.suptitle('Sentiment Score Distributions by Bank', fontsize=16, fontweight='bold')
        plt.tight_layout()
        plt.savefig(f'{output_dir}/sentiment_distributions.png', dpi=300, bbox_inches='tight')
        plt.close()
        
        # 3. News volume over time
        fig, ax = plt.subplots(figsize=(15, 8))
        
        for i, bank in enumerate(banks):
            bank_data = df[df['Bank'] == bank]
            ax.plot(bank_data['Date'], bank_data['news_count'], 
                   color=colors[i], linewidth=2, label=bank, marker='o', markersize=3)
        
        ax.set_title('News Volume Over Time by Bank', fontsize=16, fontweight='bold')
        ax.set_xlabel('Date')
        ax.set_ylabel('Number of News Articles')
        ax.legend()
        ax.grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.savefig(f'{output_dir}/news_volume_timeseries.png', dpi=300, bbox_inches='tight')
        plt.close()
        
        # 4. Sentiment correlation heatmap
        pivot_sentiment = df.pivot(index='Date', columns='Bank', values='mean_sentiment')
        correlation_matrix = pivot_sentiment.corr()
        
        fig, ax = plt.subplots(figsize=(10, 8))
        sns.heatmap(correlation_matrix, annot=True, cmap='coolwarm', center=0,
                   square=True, fmt='.3f', cbar_kws={'label': 'Correlation Coefficient'})
        ax.set_title('Sentiment Correlation Matrix Between Banks', fontsize=16, fontweight='bold')
        
        plt.tight_layout()
        plt.savefig(f'{output_dir}/sentiment_correlation_heatmap.png', dpi=300, bbox_inches='tight')
        plt.close()
        
        print("✅ Sentiment visualizations saved!")
    
    def validate_sentiment_data(self, df: pd.DataFrame) -> Dict:
        """
        Validate sentiment analysis results
        
        Args:
            df: DataFrame with sentiment scores
            
        Returns:
            Validation report dictionary
        """
        print("🔍 Validating sentiment analysis results...")
        
        validation_report = {}
        
        # Check sentiment score ranges
        sentiment_cols = ['avg_vader_compound', 'avg_textblob_polarity', 'mean_sentiment']
        for col in sentiment_cols:
            if col in df.columns:
                min_val = df[col].min()
                max_val = df[col].max()
                validation_report[f'{col}_range'] = {'min': min_val, 'max': max_val}
                
                if min_val < -1.1 or max_val > 1.1:
                    print(f"⚠️ Warning: {col} values outside expected range [-1, 1]")
        
        # Check for missing data
        missing_data = df.isnull().sum()
        validation_report['missing_data'] = missing_data.to_dict()
        
        # Check bank coverage
        bank_coverage = df['Bank'].value_counts()
        validation_report['bank_coverage'] = bank_coverage.to_dict()
        
        # Check date range
        date_range = {
            'start': df['Date'].min(),
            'end': df['Date'].max(),
            'total_days': (df['Date'].max() - df['Date'].min()).days
        }
        validation_report['date_range'] = date_range
        
        # Check sentiment distribution
        if 'mean_sentiment' in df.columns:
            sentiment_dist = df['mean_sentiment'].describe()
            validation_report['sentiment_distribution'] = sentiment_dist.to_dict()
        
        print("✅ Validation completed!")
        
        return validation_report


def main():
    """
    Main function to run sentiment analysis pipeline
    """
    print("🚀 Starting Banking Sentiment Analysis Pipeline...")
    print("=" * 60)
    
    # Initialize analyzer
    analyzer = BankingSentimentAnalyzer()
    
    # Load news data
    news_file = 'data/raw/banking_news_2015_2025.csv'
    news_df = analyzer.load_news_data(news_file)
    
    # Apply sentiment analysis
    news_with_sentiment = analyzer.apply_sentiment_analysis(news_df)
    
    # Save news with sentiment
    os.makedirs('data/processed', exist_ok=True)
    news_with_sentiment.to_csv('data/processed/news_with_sentiment.csv', index=False)
    print("💾 Saved news with sentiment scores")
    
    # Aggregate daily sentiment
    daily_sentiment = analyzer.aggregate_daily_sentiment(news_with_sentiment)
    
    # Save daily aggregated sentiment
    daily_sentiment.to_csv('data/processed/daily_sentiment_aggregated.csv', index=False)
    print("💾 Saved daily aggregated sentiment")
    
    # Create rolling features
    sentiment_with_rolling = analyzer.create_rolling_features(daily_sentiment)
    
    # Save sentiment with rolling features
    sentiment_with_rolling.to_csv('data/processed/sentiment_features_complete.csv', index=False)
    print("💾 Saved sentiment with rolling features")
    
    # Generate visualizations
    analyzer.generate_sentiment_visualizations(sentiment_with_rolling)
    
    # Validate results
    validation_report = analyzer.validate_sentiment_data(sentiment_with_rolling)
    
    # Save validation report
    import json
    with open('outputs/results/sentiment_validation_report.json', 'w') as f:
        json.dump(validation_report, f, indent=2, default=str)
    print("💾 Saved validation report")
    
    # Print summary
    print("\n" + "="*60)
    print("📊 SENTIMENT ANALYSIS SUMMARY")
    print("="*60)
    print(f"Total news articles processed: {len(news_with_sentiment)}")
    print(f"Banks covered: {', '.join(news_with_sentiment['Bank'].unique())}")
    print(f"Date range: {news_with_sentiment['Date'].min()} to {news_with_sentiment['Date'].max()}")
    print(f"Average sentiment score: {news_with_sentiment['composite_sentiment'].mean():.3f}")
    print(f"Sentiment distribution:")
    print(news_with_sentiment['sentiment_category'].value_counts())
    
    print("\n✅ Sentiment analysis pipeline completed successfully!")
    print("Check data/processed/ and outputs/ folders for results.")


if __name__ == "__main__":
    main()
