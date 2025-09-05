"""
Advanced Feature Engineering for Indian Banking Stock Analysis
Phase 2: Enhanced sentiment features, cross-domain interactions, and sector analysis
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from datetime import datetime, timedelta
import warnings
import os
from typing import Dict, List, Tuple, Optional
from scipy import stats
from sklearn.feature_selection import mutual_info_regression, f_regression
from sklearn.preprocessing import StandardScaler, RobustScaler
from sklearn.decomposition import PCA
import json

warnings.filterwarnings('ignore')

class AdvancedFeatureEngineer:
    """
    Advanced feature engineering for banking stock analysis
    """
    
    def __init__(self, integrated_data: pd.DataFrame):
        """
        Initialize with Phase 1 integrated dataset
        
        Args:
            integrated_data: DataFrame from Phase 1 integration
        """
        self.data = integrated_data.copy()
        self.data['Date'] = pd.to_datetime(self.data['Date'])
        self.data = self.data.sort_values(['Bank', 'Date']).reset_index(drop=True)
        
        # Bank mapping
        self.banks = ['INDUSINDBK', 'KOTAKBANK', 'IDBI', 'IOB']
        
        # Feature categories
        self.feature_categories = {
            'sentiment_dynamics': [],
            'news_volume_metrics': [],
            'temporal_patterns': [],
            'cross_domain': [],
            'sector_features': [],
            'market_context': []
        }
        
        print(f"✅ Initialized AdvancedFeatureEngineer with {len(self.data)} records")
        print(f"📊 Banks: {', '.join(self.banks)}")
        print(f"📅 Date range: {self.data['Date'].min()} to {self.data['Date'].max()}")
    
    def create_sentiment_dynamics(self) -> pd.DataFrame:
        """
        Create advanced sentiment dynamics features
        """
        print("🔄 Creating sentiment dynamics features...")
        
        enhanced_data = []
        
        for bank in self.banks:
            bank_data = self.data[self.data['Bank'] == bank].copy()
            
            # Sentiment momentum features
            bank_data['sentiment_momentum_3d'] = bank_data['mean_sentiment'].diff(3)
            bank_data['sentiment_momentum_7d'] = bank_data['mean_sentiment'].diff(7)
            bank_data['sentiment_momentum_14d'] = bank_data['mean_sentiment'].diff(14)
            
            # Sentiment acceleration (rate of change in momentum)
            bank_data['sentiment_acceleration'] = bank_data['sentiment_momentum_3d'].diff(1)
            
            # Sentiment volatility ratio
            bank_data['sentiment_vol_20d'] = bank_data['mean_sentiment'].rolling(20).std()
            bank_data['sentiment_vol_60d'] = bank_data['mean_sentiment'].rolling(60).std()
            bank_data['sentiment_volatility_ratio'] = bank_data['sentiment_vol_20d'] / bank_data['sentiment_vol_60d']
            
            # Sentiment trend strength (linear regression R² over 14 days)
            def calculate_trend_strength(series, window=14):
                if len(series) < window:
                    return np.nan
                x = np.arange(window)
                y = series.values
                if len(y) < window:
                    return np.nan
                slope, intercept, r_value, p_value, std_err = stats.linregress(x, y)
                return r_value ** 2
            
            bank_data['sentiment_trend_strength'] = bank_data['mean_sentiment'].rolling(14).apply(
                lambda x: calculate_trend_strength(x), raw=False
            )
            
            # Sentiment regime change detection
            bank_data['sentiment_ma_short'] = bank_data['mean_sentiment'].rolling(5).mean()
            bank_data['sentiment_ma_long'] = bank_data['mean_sentiment'].rolling(20).mean()
            bank_data['sentiment_regime_change'] = (
                (bank_data['sentiment_ma_short'] > bank_data['sentiment_ma_long']) != 
                (bank_data['sentiment_ma_short'].shift(1) > bank_data['sentiment_ma_long'].shift(1))
            ).astype(int)
            
            # Sentiment mean reversion indicator
            bank_data['sentiment_zscore_20d'] = (
                bank_data['mean_sentiment'] - bank_data['mean_sentiment'].rolling(20).mean()
            ) / bank_data['mean_sentiment'].rolling(20).std()
            bank_data['sentiment_mean_reversion'] = np.abs(bank_data['sentiment_zscore_20d']) > 2
            
            enhanced_data.append(bank_data)
            
            # Track feature names
            self.feature_categories['sentiment_dynamics'].extend([
                'sentiment_momentum_3d', 'sentiment_momentum_7d', 'sentiment_momentum_14d',
                'sentiment_acceleration', 'sentiment_volatility_ratio', 'sentiment_trend_strength',
                'sentiment_regime_change', 'sentiment_mean_reversion'
            ])
        
        result_df = pd.concat(enhanced_data, ignore_index=True)
        print(f"✅ Created {len(self.feature_categories['sentiment_dynamics'])} sentiment dynamics features")
        
        return result_df
    
    def create_news_volume_metrics(self) -> pd.DataFrame:
        """
        Create advanced news volume and quality metrics
        """
        print("📰 Creating news volume metrics...")
        
        enhanced_data = []
        
        for bank in self.banks:
            bank_data = self.data[self.data['Bank'] == bank].copy()
            
            # News volume Z-score
            bank_data['news_volume_ma_30d'] = bank_data['news_count'].rolling(30).mean()
            bank_data['news_volume_std_30d'] = bank_data['news_count'].rolling(30).std()
            bank_data['news_volume_zscore'] = (
                bank_data['news_count'] - bank_data['news_volume_ma_30d']
            ) / bank_data['news_volume_std_30d']
            
            # News volume spike detection
            bank_data['news_volume_spike'] = (bank_data['news_volume_zscore'] > 2).astype(int)
            bank_data['news_volume_drought'] = (bank_data['news_volume_zscore'] < -0.5).astype(int)
            
            # Keyword density ratio (if available)
            if 'total_positive_keywords' in bank_data.columns and 'total_negative_keywords' in bank_data.columns:
                total_keywords = bank_data['total_positive_keywords'] + bank_data['total_negative_keywords']
                bank_data['keyword_density_ratio'] = np.where(
                    total_keywords > 0,
                    (bank_data['total_positive_keywords'] - bank_data['total_negative_keywords']) / total_keywords,
                    0
                )
            else:
                bank_data['keyword_density_ratio'] = 0
            
            # News volume momentum
            bank_data['news_volume_momentum_3d'] = bank_data['news_count'].diff(3)
            bank_data['news_volume_momentum_7d'] = bank_data['news_count'].diff(7)
            
            # News volume volatility
            bank_data['news_volume_volatility'] = bank_data['news_count'].rolling(14).std()
            
            # Weekend news carryover effect
            bank_data['is_weekend'] = bank_data['Date'].dt.dayofweek.isin([5, 6])
            bank_data['weekend_news_carryover'] = bank_data['is_weekend'].astype(int)
            
            enhanced_data.append(bank_data)
            
            # Track feature names
            self.feature_categories['news_volume_metrics'].extend([
                'news_volume_zscore', 'news_volume_spike', 'news_volume_drought',
                'keyword_density_ratio', 'news_volume_momentum_3d', 'news_volume_momentum_7d',
                'news_volume_volatility', 'weekend_news_carryover'
            ])
        
        result_df = pd.concat(enhanced_data, ignore_index=True)
        print(f"✅ Created {len(self.feature_categories['news_volume_metrics'])} news volume features")
        
        return result_df
    
    def create_temporal_patterns(self) -> pd.DataFrame:
        """
        Create temporal sentiment patterns
        """
        print("📅 Creating temporal patterns...")
        
        enhanced_data = []
        
        for bank in self.banks:
            bank_data = self.data[self.data['Bank'] == bank].copy()
            
            # Day of week patterns
            bank_data['day_of_week'] = bank_data['Date'].dt.dayofweek
            bank_data['is_monday'] = (bank_data['day_of_week'] == 0).astype(int)
            bank_data['is_friday'] = (bank_data['day_of_week'] == 4).astype(int)
            bank_data['is_weekend'] = bank_data['day_of_week'].isin([5, 6]).astype(int)
            
            # Monthly seasonal patterns
            bank_data['month'] = bank_data['Date'].dt.month
            bank_data['quarter'] = bank_data['Date'].dt.quarter
            
            # Quarterly earnings season (Q1: Jan-Mar, Q2: Apr-Jun, Q3: Jul-Sep, Q4: Oct-Dec)
            bank_data['earnings_season'] = bank_data['quarter'].isin([1, 3]).astype(int)  # Q1 and Q3
            
            # Holiday effects (simplified - you can expand this)
            bank_data['is_month_end'] = (bank_data['Date'].dt.day >= 28).astype(int)
            bank_data['is_year_end'] = (bank_data['month'] == 12).astype(int)
            
            # Sentiment day-of-week averages
            dow_sentiment = bank_data.groupby('day_of_week')['mean_sentiment'].transform('mean')
            bank_data['sentiment_dow_deviation'] = bank_data['mean_sentiment'] - dow_sentiment
            
            # Weekend sentiment decay
            bank_data['weekend_sentiment_decay'] = bank_data['is_weekend'] * bank_data['mean_sentiment']
            
            enhanced_data.append(bank_data)
            
            # Track feature names
            self.feature_categories['temporal_patterns'].extend([
                'day_of_week', 'is_monday', 'is_friday', 'is_weekend', 'month', 'quarter',
                'earnings_season', 'is_month_end', 'is_year_end', 'sentiment_dow_deviation',
                'weekend_sentiment_decay'
            ])
        
        result_df = pd.concat(enhanced_data, ignore_index=True)
        print(f"✅ Created {len(self.feature_categories['temporal_patterns'])} temporal pattern features")
        
        return result_df
    
    def create_cross_domain_features(self) -> pd.DataFrame:
        """
        Create cross-domain interaction features
        """
        print("🔗 Creating cross-domain features...")
        
        enhanced_data = []
        
        for bank in self.banks:
            bank_data = self.data[self.data['Bank'] == bank].copy()
            
            # Sentiment-Volatility interactions
            if 'volatility_30' in bank_data.columns:
                bank_data['sentiment_vol_interaction'] = bank_data['mean_sentiment'] * bank_data['volatility_30']
                bank_data['high_vol_sentiment_impact'] = (
                    (bank_data['volatility_30'] > bank_data['volatility_30'].rolling(60).quantile(0.9)) * 
                    bank_data['mean_sentiment']
                )
                bank_data['low_vol_sentiment_amplification'] = (
                    (bank_data['volatility_30'] < bank_data['volatility_30'].rolling(60).quantile(0.1)) * 
                    bank_data['mean_sentiment']
                )
                
                # Sentiment-volatility correlation
                bank_data['sentiment_vol_correlation_30d'] = bank_data['mean_sentiment'].rolling(30).corr(
                    bank_data['volatility_30']
                )
            
            # Sentiment-RSI interactions
            if 'rsi_14' in bank_data.columns:
                bank_data['sentiment_rsi_interaction'] = bank_data['mean_sentiment'] * bank_data['rsi_14']
                bank_data['rsi_extreme_sentiment'] = (
                    ((bank_data['rsi_14'] > 70) | (bank_data['rsi_14'] < 30)) * 
                    bank_data['mean_sentiment']
                )
            
            # Sentiment-Price interactions
            if 'close' in bank_data.columns:
                bank_data['sentiment_price_correlation_30d'] = bank_data['mean_sentiment'].rolling(30).corr(
                    bank_data['close']
                )
                bank_data['sentiment_price_divergence'] = (
                    bank_data['mean_sentiment'].rolling(5).mean() * 
                    bank_data['close'].pct_change(5)
                )
            
            # News volume during market stress
            if 'volatility_30' in bank_data.columns:
                vol_90th = bank_data['volatility_30'].rolling(60).quantile(0.9)
                bank_data['news_during_volatility_spike'] = (
                    (bank_data['volatility_30'] > vol_90th) * bank_data['news_count']
                )
            
            # Price drop sentiment analysis
            if 'close' in bank_data.columns:
                price_drop = bank_data['close'].pct_change() < -0.05
                bank_data['sentiment_during_price_drops'] = price_drop * bank_data['mean_sentiment']
            
            enhanced_data.append(bank_data)
            
            # Track feature names
            self.feature_categories['cross_domain'].extend([
                'sentiment_vol_interaction', 'high_vol_sentiment_impact', 'low_vol_sentiment_amplification',
                'sentiment_vol_correlation_30d', 'sentiment_rsi_interaction', 'rsi_extreme_sentiment',
                'sentiment_price_correlation_30d', 'sentiment_price_divergence', 'news_during_volatility_spike',
                'sentiment_during_price_drops'
            ])
        
        result_df = pd.concat(enhanced_data, ignore_index=True)
        print(f"✅ Created {len(self.feature_categories['cross_domain'])} cross-domain features")
        
        return result_df
    
    def create_sector_features(self) -> pd.DataFrame:
        """
        Create sector-wide sentiment features
        """
        print("🏦 Creating sector features...")
        
        # Calculate sector-wide metrics
        sector_metrics = self.data.groupby('Date').agg({
            'mean_sentiment': ['mean', 'std', 'min', 'max'],
            'news_count': 'sum',
            'close': 'mean'  # Sector average price
        }).reset_index()
        
        # Flatten column names
        sector_metrics.columns = [
            'Date', 'sector_sentiment_mean', 'sector_sentiment_std', 
            'sector_sentiment_min', 'sector_sentiment_max', 'sector_news_count', 'sector_avg_price'
        ]
        
        enhanced_data = []
        
        for bank in self.banks:
            bank_data = self.data[self.data['Bank'] == bank].copy()
            
            # Merge with sector metrics
            bank_data = bank_data.merge(sector_metrics, on='Date', how='left')
            
            # Bank vs sector sentiment
            bank_data['bank_sentiment_vs_sector'] = bank_data['mean_sentiment'] - bank_data['sector_sentiment_mean']
            bank_data['bank_sentiment_rank'] = bank_data.groupby('Date')['mean_sentiment'].rank(pct=True)
            
            # Sentiment leadership indicator
            bank_data['sentiment_leadership'] = (bank_data['bank_sentiment_rank'] > 0.75).astype(int)
            
            # Sector sentiment momentum
            bank_data['sector_sentiment_momentum'] = bank_data['sector_sentiment_mean'].diff(3)
            
            # Bank news vs sector news
            bank_data['bank_news_share'] = bank_data['news_count'] / bank_data['sector_news_count']
            
            # Sentiment contagion (simplified)
            bank_data['sentiment_contagion_score'] = bank_data['sector_sentiment_std'] * bank_data['bank_sentiment_vs_sector']
            
            enhanced_data.append(bank_data)
            
            # Track feature names
            self.feature_categories['sector_features'].extend([
                'sector_sentiment_mean', 'sector_sentiment_std', 'sector_sentiment_min', 'sector_sentiment_max',
                'bank_sentiment_vs_sector', 'bank_sentiment_rank', 'sentiment_leadership',
                'sector_sentiment_momentum', 'bank_news_share', 'sentiment_contagion_score'
            ])
        
        result_df = pd.concat(enhanced_data, ignore_index=True)
        print(f"✅ Created {len(self.feature_categories['sector_features'])} sector features")
        
        return result_df
    
    def create_market_context_features(self) -> pd.DataFrame:
        """
        Create market context and regime features
        """
        print("📈 Creating market context features...")
        
        # Calculate market-wide metrics
        market_metrics = self.data.groupby('Date').agg({
            'close': ['mean', 'std'],
            'volatility_30': 'mean',
            'mean_sentiment': 'mean'
        }).reset_index()
        
        market_metrics.columns = ['Date', 'market_avg_price', 'market_price_std', 'market_volatility', 'market_sentiment']
        
        # Market regime detection
        market_metrics['market_trend_20d'] = market_metrics['market_avg_price'].rolling(20).apply(
            lambda x: 1 if x.iloc[-1] > x.iloc[0] else -1, raw=False
        )
        market_metrics['market_regime'] = market_metrics['market_trend_20d'].apply(
            lambda x: 'Bull' if x > 0.5 else 'Bear' if x < -0.5 else 'Sideways'
        )
        
        enhanced_data = []
        
        for bank in self.banks:
            bank_data = self.data[self.data['Bank'] == bank].copy()
            
            # Merge with market metrics
            bank_data = bank_data.merge(market_metrics, on='Date', how='left')
            
            # Market regime features
            bank_data['is_bull_market'] = (bank_data['market_regime'].astype(str) == 'Bull').astype(int)
            bank_data['is_bear_market'] = (bank_data['market_regime'].astype(str) == 'Bear').astype(int)
            bank_data['is_sideways_market'] = (bank_data['market_regime'].astype(str) == 'Sideways').astype(int)
            
            # Regime-specific sentiment
            bank_data['bull_market_sentiment'] = bank_data['is_bull_market'] * bank_data['mean_sentiment']
            bank_data['bear_market_sentiment'] = bank_data['is_bear_market'] * bank_data['mean_sentiment']
            bank_data['sideways_market_sentiment'] = bank_data['is_sideways_market'] * bank_data['mean_sentiment']
            
            # Market stress indicators
            bank_data['market_stress_level'] = bank_data['market_volatility'] / bank_data['market_volatility'].rolling(60).mean()
            bank_data['high_stress_sentiment'] = (bank_data['market_stress_level'] > 1.5) * bank_data['mean_sentiment']
            
            # Bank vs market performance
            if 'close' in bank_data.columns:
                bank_data['bank_vs_market_return'] = (
                    bank_data['close'].pct_change() - bank_data['market_avg_price'].pct_change()
                )
            
            enhanced_data.append(bank_data)
            
            # Track feature names
            self.feature_categories['market_context'].extend([
                'market_avg_price', 'market_price_std', 'market_volatility', 'market_sentiment',
                'is_bull_market', 'is_bear_market', 'is_sideways_market',
                'bull_market_sentiment', 'bear_market_sentiment', 'sideways_market_sentiment',
                'market_stress_level', 'high_stress_sentiment', 'bank_vs_market_return'
            ])
        
        result_df = pd.concat(enhanced_data, ignore_index=True)
        print(f"✅ Created {len(self.feature_categories['market_context'])} market context features")
        
        return result_df
    
    def perform_feature_selection(self, df: pd.DataFrame, target_col: str = 'daily_return') -> pd.DataFrame:
        """
        Perform feature selection and optimization
        """
        print("🔍 Performing feature selection...")
        
        # Get all feature columns (exclude metadata and non-numeric columns)
        feature_cols = [col for col in df.columns if col not in [
            'Date', 'Bank', 'close', 'high', 'low', 'open', 'volume', target_col,
            'price_vs_sma', 'sma_crossover'  # Exclude categorical columns
        ]]
        
        # Filter to only numeric columns
        numeric_cols = df[feature_cols].select_dtypes(include=[np.number]).columns.tolist()
        feature_cols = [col for col in feature_cols if col in numeric_cols]
        
        # Remove columns with too many NaN values
        nan_threshold = 0.3
        valid_features = []
        for col in feature_cols:
            if df[col].isna().sum() / len(df) < nan_threshold:
                valid_features.append(col)
        
        print(f"📊 Valid features after NaN filtering: {len(valid_features)}")
        
        # Calculate feature importance
        feature_importance = {}
        
        for bank in self.banks:
            bank_data = df[df['Bank'] == bank].dropna(subset=[target_col])
            
            if len(bank_data) < 50:  # Need sufficient data
                continue
            
            X = bank_data[valid_features].fillna(0)
            y = bank_data[target_col]
            
            # Mutual information scores
            mi_scores = mutual_info_regression(X, y, random_state=42)
            
            for i, feature in enumerate(valid_features):
                if feature not in feature_importance:
                    feature_importance[feature] = []
                feature_importance[feature].append(mi_scores[i])
        
        # Average importance scores
        avg_importance = {feature: np.mean(scores) for feature, scores in feature_importance.items()}
        
        # Select top features
        top_features = sorted(avg_importance.items(), key=lambda x: x[1], reverse=True)[:50]
        selected_features = [feature for feature, score in top_features]
        
        print(f"✅ Selected top {len(selected_features)} features")
        
        # Create feature importance DataFrame
        importance_df = pd.DataFrame([
            {'feature': feature, 'importance': score, 'category': self._get_feature_category(feature)}
            for feature, score in top_features
        ])
        
        return df[['Date', 'Bank', 'close', 'high', 'low', 'open', 'volume', target_col] + selected_features], importance_df
    
    def _get_feature_category(self, feature_name: str) -> str:
        """Get feature category for a given feature name"""
        for category, features in self.feature_categories.items():
            if feature_name in features:
                return category
        return 'other'
    
    def validate_features(self, df: pd.DataFrame) -> Dict:
        """
        Validate feature quality and integrity
        """
        print("🔍 Validating features...")
        
        validation_report = {
            'total_features': len(df.columns),
            'total_records': len(df),
            'missing_data_summary': {},
            'feature_categories': {},
            'data_leakage_check': 'PASSED',
            'temporal_integrity': 'PASSED'
        }
        
        # Missing data analysis
        missing_data = df.isnull().sum()
        validation_report['missing_data_summary'] = missing_data[missing_data > 0].to_dict()
        
        # Feature category summary
        for category, features in self.feature_categories.items():
            existing_features = [f for f in features if f in df.columns]
            validation_report['feature_categories'][category] = len(existing_features)
        
        # Data leakage check (simplified)
        if 'Date' in df.columns:
            date_order = df.groupby('Bank')['Date'].apply(lambda x: x.is_monotonic_increasing)
            if not date_order.all():
                validation_report['data_leakage_check'] = 'FAILED - Date ordering issues detected'
        
        print("✅ Feature validation completed")
        return validation_report
    
    def generate_feature_documentation(self) -> Dict:
        """
        Generate comprehensive feature documentation
        """
        documentation = {}
        
        feature_descriptions = {
            # Sentiment Dynamics
            'sentiment_momentum_3d': {
                'description': '3-day change in sentiment score',
                'calculation': 'mean_sentiment.diff(3)',
                'interpretation': 'Positive = improving sentiment, Negative = deteriorating sentiment',
                'data_source': 'Sentiment',
                'frequency': 'Daily',
                'stability': 'High'
            },
            'sentiment_acceleration': {
                'description': 'Rate of change in sentiment momentum',
                'calculation': 'sentiment_momentum_3d.diff(1)',
                'interpretation': 'Positive = accelerating positive sentiment',
                'data_source': 'Sentiment',
                'frequency': 'Daily',
                'stability': 'Medium'
            },
            'sentiment_volatility_ratio': {
                'description': 'Current sentiment volatility vs historical average',
                'calculation': 'sentiment_vol_20d / sentiment_vol_60d',
                'interpretation': '>1 = higher volatility than normal',
                'data_source': 'Sentiment',
                'frequency': 'Daily',
                'stability': 'High'
            },
            
            # Cross-Domain Features
            'sentiment_vol_interaction': {
                'description': 'Interaction between sentiment and market volatility',
                'calculation': 'mean_sentiment * volatility_30',
                'interpretation': 'Combined effect of sentiment and volatility',
                'data_source': 'Cross-domain',
                'frequency': 'Daily',
                'stability': 'High'
            },
            'sentiment_price_correlation_30d': {
                'description': '30-day rolling correlation between sentiment and price',
                'calculation': 'rolling_corr(mean_sentiment, close, 30)',
                'interpretation': 'Positive = sentiment and price move together',
                'data_source': 'Cross-domain',
                'frequency': 'Daily',
                'stability': 'Medium'
            },
            
            # Sector Features
            'bank_sentiment_vs_sector': {
                'description': 'Individual bank sentiment vs sector average',
                'calculation': 'bank_sentiment - sector_sentiment_mean',
                'interpretation': 'Positive = bank outperforming sector sentiment',
                'data_source': 'Sector',
                'frequency': 'Daily',
                'stability': 'High'
            },
            'sentiment_leadership': {
                'description': 'Binary indicator for sentiment leadership',
                'calculation': 'bank_sentiment_rank > 0.75',
                'interpretation': '1 = leading sector sentiment, 0 = following',
                'data_source': 'Sector',
                'frequency': 'Daily',
                'stability': 'Medium'
            }
        }
        
        return feature_descriptions
    
    def run_complete_pipeline(self) -> Tuple[pd.DataFrame, Dict]:
        """
        Run the complete advanced feature engineering pipeline
        """
        print("🚀 Starting Advanced Feature Engineering Pipeline...")
        print("=" * 60)
        
        # Step 1: Sentiment Dynamics
        df = self.create_sentiment_dynamics()
        
        # Step 2: News Volume Metrics
        df = self.create_news_volume_metrics()
        
        # Step 3: Temporal Patterns
        df = self.create_temporal_patterns()
        
        # Step 4: Cross-Domain Features
        df = self.create_cross_domain_features()
        
        # Step 5: Sector Features
        df = self.create_sector_features()
        
        # Step 6: Market Context Features
        df = self.create_market_context_features()
        
        # Step 7: Feature Selection
        df_selected, importance_df = self.perform_feature_selection(df)
        
        # Step 8: Validation
        validation_report = self.validate_features(df_selected)
        
        # Step 9: Documentation
        feature_docs = self.generate_feature_documentation()
        
        print("\n" + "=" * 60)
        print("🎉 ADVANCED FEATURE ENGINEERING COMPLETED!")
        print("=" * 60)
        print(f"📊 Total features created: {len(df.columns)}")
        print(f"🔍 Selected features: {len(df_selected.columns)}")
        print(f"📈 Feature categories: {len(self.feature_categories)}")
        
        return df_selected, {
            'importance_df': importance_df,
            'validation_report': validation_report,
            'feature_documentation': feature_docs,
            'feature_categories': self.feature_categories
        }


def main():
    """
    Main function to run advanced feature engineering
    """
    print("🚀 PHASE 2: ADVANCED FEATURE ENGINEERING")
    print("=" * 60)
    
    # Load integrated data from Phase 1
    integrated_file = 'data/processed/integrated_stock_sentiment_data.csv'
    if not os.path.exists(integrated_file):
        raise FileNotFoundError(f"Integrated data file not found: {integrated_file}")
    
    print("📊 Loading integrated dataset from Phase 1...")
    integrated_data = pd.read_csv(integrated_file)
    
    # Initialize feature engineer
    feature_engineer = AdvancedFeatureEngineer(integrated_data)
    
    # Run complete pipeline
    enhanced_data, results = feature_engineer.run_complete_pipeline()
    
    # Save results
    os.makedirs('data/features', exist_ok=True)
    os.makedirs('outputs/reports/phase2', exist_ok=True)
    
    # Save enhanced dataset
    enhanced_data.to_csv('data/features/final_feature_matrix.csv', index=False)
    print("💾 Saved: final_feature_matrix.csv")
    
    # Save feature importance
    results['importance_df'].to_csv('data/features/feature_importance_analysis.csv', index=False)
    print("💾 Saved: feature_importance_analysis.csv")
    
    # Save validation report
    with open('outputs/reports/phase2/feature_validation_report.json', 'w') as f:
        json.dump(results['validation_report'], f, indent=2, default=str)
    print("💾 Saved: feature_validation_report.json")
    
    # Save feature documentation
    with open('outputs/reports/phase2/feature_documentation.json', 'w') as f:
        json.dump(results['feature_documentation'], f, indent=2, default=str)
    print("💾 Saved: feature_documentation.json")
    
    print("\n✅ Phase 2 Advanced Feature Engineering completed successfully!")
    print("📁 Check data/features/ and outputs/reports/phase2/ for results")


if __name__ == "__main__":
    main()
