"""
LSTM Data Preparation for Indian Banking Stock Analysis
Phase 3: Sequential Integration with LSTM Model Training
"""

import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler, RobustScaler, MinMaxScaler
from sklearn.model_selection import train_test_split
import warnings
from typing import Dict, List, Tuple, Optional
import os
import pickle

warnings.filterwarnings('ignore')

class LSTMDataPreparator:
    """
    Prepare data for LSTM model training with sequence creation and feature categorization
    """
    
    def __init__(self, sequence_length=30, prediction_horizon=1, classification_type='ternary', 
                 buy_threshold=0.01, sell_threshold=-0.01):
        """
        Initialize LSTM data preparator
        
        Args:
            sequence_length: Number of time steps to look back (default: 30 days)
            prediction_horizon: Number of days ahead to predict (default: 1)
            classification_type: Type of classification ('ternary', 'binary', 'regression')
            buy_threshold: Threshold for BUY classification (default: 1%)
            sell_threshold: Threshold for SELL classification (default: -1%)
        """
        self.sequence_length = sequence_length
        self.prediction_horizon = prediction_horizon
        self.classification_type = classification_type
        self.buy_threshold = buy_threshold
        self.sell_threshold = sell_threshold
        
        # Feature categories
        self.technical_features = []
        self.sentiment_features = []
        self.cross_domain_features = []
        
        # Scalers for different feature types
        self.technical_scaler = StandardScaler()
        self.sentiment_scaler = RobustScaler()
        self.interaction_scaler = MinMaxScaler()
        
        # Bank mapping
        self.banks = ['INDUSINDBK', 'KOTAKBANK', 'IDBI', 'IOB']
        
        print(f"✅ Initialized LSTMDataPreparator")
        print(f"📊 Sequence length: {sequence_length} days")
        print(f"🎯 Prediction horizon: {prediction_horizon} days")
        print(f"📈 Classification type: {classification_type}")
    
    def load_feature_data(self, data_path: str) -> pd.DataFrame:
        """
        Load the final feature matrix from Phase 2
        
        Args:
            data_path: Path to the final feature matrix CSV
            
        Returns:
            Loaded DataFrame
        """
        print("📊 Loading feature data from Phase 2...")
        
        if not os.path.exists(data_path):
            raise FileNotFoundError(f"Feature data not found: {data_path}")
        
        df = pd.read_csv(data_path)
        df['Date'] = pd.to_datetime(df['Date'])
        df = df.sort_values(['Bank', 'Date']).reset_index(drop=True)
        
        print(f"✅ Loaded {len(df)} records with {len(df.columns)} features")
        print(f"📅 Date range: {df['Date'].min()} to {df['Date'].max()}")
        print(f"🏦 Banks: {', '.join(df['Bank'].unique())}")
        
        return df
    
    def categorize_features(self, df: pd.DataFrame) -> Dict[str, List[str]]:
        """
        Categorize features into technical, sentiment, and cross-domain
        
        Args:
            df: DataFrame with features
            
        Returns:
            Dictionary with categorized feature lists
        """
        print("🔍 Categorizing features...")
        
        # Technical features (price, volume, technical indicators)
        technical_patterns = [
            'close', 'high', 'low', 'open', 'volume', 'daily_return', 'volatility',
            'sma_', 'rsi_', 'price_change', 'market_avg_price', 'market_price_std',
            'market_volatility', 'bank_vs_market_return'
        ]
        
        # Sentiment features
        sentiment_patterns = [
            'sentiment', 'news_count', 'vader', 'textblob', 'composite',
            'sector_sentiment', 'bank_sentiment', 'sentiment_momentum',
            'sentiment_volatility', 'sentiment_trend', 'sentiment_regime'
        ]
        
        # Cross-domain features (interactions)
        cross_domain_patterns = [
            'interaction', 'correlation', 'divergence', 'spike', 'drought',
            'leadership', 'contagion', 'regime', 'stress', 'bull_market',
            'bear_market', 'sideways_market'
        ]
        
        # Categorize features
        technical_features = []
        sentiment_features = []
        cross_domain_features = []
        
        for col in df.columns:
            if col in ['Date', 'Bank', 'close', 'high', 'low', 'open', 'volume']:
                continue
                
            col_lower = col.lower()
            
            # Check for technical patterns
            if any(pattern in col_lower for pattern in technical_patterns):
                technical_features.append(col)
            # Check for sentiment patterns
            elif any(pattern in col_lower for pattern in sentiment_patterns):
                sentiment_features.append(col)
            # Check for cross-domain patterns
            elif any(pattern in col_lower for pattern in cross_domain_patterns):
                cross_domain_features.append(col)
            else:
                # Default to technical if unclear
                technical_features.append(col)
        
        self.technical_features = technical_features
        self.sentiment_features = sentiment_features
        self.cross_domain_features = cross_domain_features
        
        print(f"✅ Feature categorization completed:")
        print(f"  - Technical features: {len(technical_features)}")
        print(f"  - Sentiment features: {len(sentiment_features)}")
        print(f"  - Cross-domain features: {len(cross_domain_features)}")
        
        return {
            'technical': technical_features,
            'sentiment': sentiment_features,
            'cross_domain': cross_domain_features
        }
    
    def create_target_variable(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Create target variable based on next-day price movement
        
        Args:
            df: DataFrame with price data
            
        Returns:
            DataFrame with target variable added
        """
        print("🎯 Creating target variable...")
        
        df = df.copy()
        
        # Calculate next-day return
        df['next_day_return'] = df.groupby('Bank')['close'].pct_change().shift(-1)
        
        # Remove rows with NaN next_day_return (last day of each bank's data)
        initial_rows = len(df)
        df = df.dropna(subset=['next_day_return'])
        removed_rows = initial_rows - len(df)
        
        if removed_rows > 0:
            print(f"⚠️ Removed {removed_rows} rows with NaN next_day_return (last day of each bank)")
        
        if self.classification_type == 'ternary':
            # Ternary classification: Buy(2), Hold(1), Sell(0)
            # Use configurable thresholds for more balanced classes
            df['target'] = pd.cut(
                df['next_day_return'],
                bins=[-np.inf, self.sell_threshold, self.buy_threshold, np.inf],
                labels=[0, 1, 2]  # Sell, Hold, Buy
            )
            
            # Convert to int, handling any remaining NaN values
            df['target'] = df['target'].astype('Int64')  # Use nullable integer type
            
            print("✅ Created ternary target variable:")
            print(f"  - Sell (0): {len(df[df['target'] == 0])} samples (threshold: {self.sell_threshold:.1%})")
            print(f"  - Hold (1): {len(df[df['target'] == 1])} samples (between {self.sell_threshold:.1%} and {self.buy_threshold:.1%})")
            print(f"  - Buy (2): {len(df[df['target'] == 2])} samples (threshold: {self.buy_threshold:.1%})")
            
        elif self.classification_type == 'binary':
            # Binary classification: Buy(1), Sell(0)
            df['target'] = (df['next_day_return'] > 0).astype(int)
            
            print("✅ Created binary target variable:")
            print(f"  - Sell (0): {len(df[df['target'] == 0])} samples")
            print(f"  - Buy (1): {len(df[df['target'] == 1])} samples")
            
        elif self.classification_type == 'regression':
            # Regression: Direct return prediction
            df['target'] = df['next_day_return']
            
            print("✅ Created regression target variable")
            print(f"  - Mean return: {df['target'].mean():.4f}")
            print(f"  - Std return: {df['target'].std():.4f}")
        
        # Remove any remaining rows with NaN targets
        df = df.dropna(subset=['target'])
        
        print(f"✅ Final dataset: {len(df)} records with valid targets")
        
        return df
    
    def scale_features(self, df: pd.DataFrame) -> Tuple[pd.DataFrame, Dict]:
        """
        Scale features using different scalers for different feature types
        
        Args:
            df: DataFrame with features
            
        Returns:
            Scaled DataFrame and scaler information
        """
        print("📏 Scaling features...")
        
        df_scaled = df.copy()
        scaler_info = {}
        
        # Scale technical features
        if self.technical_features:
            technical_data = df[self.technical_features].fillna(0)
            df_scaled[self.technical_features] = self.technical_scaler.fit_transform(technical_data)
            scaler_info['technical'] = self.technical_scaler
        
        # Scale sentiment features
        if self.sentiment_features:
            sentiment_data = df[self.sentiment_features].fillna(0)
            df_scaled[self.sentiment_features] = self.sentiment_scaler.fit_transform(sentiment_data)
            scaler_info['sentiment'] = self.sentiment_scaler
        
        # Scale cross-domain features
        if self.cross_domain_features:
            cross_domain_data = df[self.cross_domain_features].fillna(0)
            df_scaled[self.cross_domain_features] = self.interaction_scaler.fit_transform(cross_domain_data)
            scaler_info['cross_domain'] = self.interaction_scaler
        
        print("✅ Feature scaling completed")
        
        return df_scaled, scaler_info
    
    def create_sequences(self, df: pd.DataFrame, target_col: str = 'target') -> Tuple[np.ndarray, np.ndarray, List[str]]:
        """
        Create sequences for LSTM training
        
        Args:
            df: Scaled DataFrame
            target_col: Name of target column
            
        Returns:
            X (sequences), y (targets), bank_names
        """
        print("🔄 Creating sequences for LSTM...")
        
        sequences = []
        targets = []
        bank_names = []
        
        for bank in self.banks:
            bank_data = df[df['Bank'] == bank].copy()
            
            if len(bank_data) < self.sequence_length + 1:
                print(f"⚠️ Insufficient data for {bank}: {len(bank_data)} records")
                continue
            
            # Check for valid targets
            valid_targets = bank_data[target_col].notna().sum()
            if valid_targets < self.sequence_length:
                print(f"⚠️ Insufficient valid targets for {bank}: {valid_targets} valid targets")
                continue
            
            # Get feature columns (exclude metadata and target)
            feature_cols = [col for col in df.columns if col not in 
                           ['Date', 'Bank', 'close', 'high', 'low', 'open', 'volume', target_col]]
            
            # Create sequences
            for i in range(len(bank_data) - self.sequence_length):
                # Input sequence
                sequence = bank_data[feature_cols].iloc[i:i+self.sequence_length].values
                sequences.append(sequence)
                
                # Target (next value after sequence)
                target = bank_data[target_col].iloc[i + self.sequence_length]
                # Convert to regular int if it's nullable integer
                if pd.isna(target):
                    continue  # Skip if target is NaN
                targets.append(int(target))
                
                bank_names.append(bank)
        
        X = np.array(sequences)
        y = np.array(targets)
        
        print(f"✅ Sequence creation completed:")
        print(f"  - Total sequences: {len(sequences)}")
        print(f"  - Sequence shape: {X.shape}")
        print(f"  - Target shape: {y.shape}")
        
        return X, y, bank_names
    
    def split_data(self, X: np.ndarray, y: np.ndarray, bank_names: List[str], 
                   test_size: float = 0.2, val_size: float = 0.1) -> Dict:
        """
        Split data into train, validation, and test sets
        
        Args:
            X: Input sequences
            y: Target values
            bank_names: Bank names for each sequence
            test_size: Test set proportion
            val_size: Validation set proportion
            
        Returns:
            Dictionary with split data
        """
        print("✂️ Splitting data into train/validation/test sets...")
        
        # First split: train+val vs test
        X_temp, X_test, y_temp, y_test, bank_temp, bank_test = train_test_split(
            X, y, bank_names, test_size=test_size, random_state=42, stratify=y
        )
        
        # Second split: train vs val
        val_size_adjusted = val_size / (1 - test_size)
        X_train, X_val, y_train, y_val, bank_train, bank_val = train_test_split(
            X_temp, y_temp, bank_temp, test_size=val_size_adjusted, random_state=42, stratify=y_temp
        )
        
        print(f"✅ Data splitting completed:")
        print(f"  - Train: {len(X_train)} sequences")
        print(f"  - Validation: {len(X_val)} sequences")
        print(f"  - Test: {len(X_test)} sequences")
        
        return {
            'X_train': X_train, 'X_val': X_val, 'X_test': X_test,
            'y_train': y_train, 'y_val': y_val, 'y_test': y_test,
            'bank_train': bank_train, 'bank_val': bank_val, 'bank_test': bank_test
        }
    
    def prepare_bank_specific_data(self, df: pd.DataFrame) -> Dict[str, Dict]:
        """
        Prepare data for individual bank training
        
        Args:
            df: Scaled DataFrame
            
        Returns:
            Dictionary with bank-specific data splits
        """
        print("🏦 Preparing bank-specific data...")
        
        bank_data = {}
        
        for bank in self.banks:
            bank_df = df[df['Bank'] == bank].copy()
            
            if len(bank_df) < self.sequence_length + 10:  # Minimum data requirement
                print(f"⚠️ Insufficient data for {bank}: {len(bank_df)} records")
                continue
            
            # Create sequences for this bank
            X, y, _ = self.create_sequences(bank_df)
            
            if len(X) == 0:
                continue
            
            # Split data
            data_split = self.split_data(X, y, [bank] * len(X))
            
            bank_data[bank] = data_split
            
            print(f"✅ {bank}: {len(X)} sequences prepared")
        
        return bank_data
    
    def save_prepared_data(self, data_splits: Dict, scaler_info: Dict, 
                          output_dir: str = 'data/processed/lstm_data'):
        """
        Save prepared data and scalers
        
        Args:
            data_splits: Dictionary with data splits
            scaler_info: Dictionary with scaler information
            output_dir: Output directory
        """
        print("💾 Saving prepared data...")
        
        os.makedirs(output_dir, exist_ok=True)
        
        # Save data splits
        for split_name, split_data in data_splits.items():
            if isinstance(split_data, np.ndarray):
                np.save(f"{output_dir}/{split_name}.npy", split_data)
            else:
                # Save as pickle for lists
                with open(f"{output_dir}/{split_name}.pkl", 'wb') as f:
                    pickle.dump(split_data, f)
        
        # Save scalers
        with open(f"{output_dir}/scalers.pkl", 'wb') as f:
            pickle.dump(scaler_info, f)
        
        # Save feature information
        feature_info = {
            'technical_features': self.technical_features,
            'sentiment_features': self.sentiment_features,
            'cross_domain_features': self.cross_domain_features,
            'sequence_length': self.sequence_length,
            'prediction_horizon': self.prediction_horizon,
            'classification_type': self.classification_type
        }
        
        with open(f"{output_dir}/feature_info.pkl", 'wb') as f:
            pickle.dump(feature_info, f)
        
        print(f"✅ Data saved to {output_dir}")
    
    def run_complete_preparation(self, data_path: str, output_dir: str = 'data/processed/lstm_data') -> Dict:
        """
        Run complete data preparation pipeline
        
        Args:
            data_path: Path to feature data
            output_dir: Output directory
            
        Returns:
            Dictionary with prepared data
        """
        print("🚀 Starting LSTM Data Preparation Pipeline...")
        print("=" * 60)
        
        # Step 1: Load data
        df = self.load_feature_data(data_path)
        
        # Step 2: Categorize features
        self.categorize_features(df)
        
        # Step 3: Create target variable
        df = self.create_target_variable(df)
        
        # Step 4: Scale features
        df_scaled, scaler_info = self.scale_features(df)
        
        # Step 5: Create sequences
        X, y, bank_names = self.create_sequences(df_scaled)
        
        # Step 6: Split data
        data_splits = self.split_data(X, y, bank_names)
        
        # Step 7: Prepare bank-specific data
        bank_data = self.prepare_bank_specific_data(df_scaled)
        
        # Step 8: Save data
        self.save_prepared_data(data_splits, scaler_info, output_dir)
        
        print("\n" + "=" * 60)
        print("🎉 LSTM Data Preparation Completed!")
        print("=" * 60)
        
        return {
            'combined_data': data_splits,
            'bank_data': bank_data,
            'scaler_info': scaler_info,
            'feature_categories': {
                'technical': self.technical_features,
                'sentiment': self.sentiment_features,
                'cross_domain': self.cross_domain_features
            }
        }


def main():
    """
    Main function to run LSTM data preparation
    """
    print("🚀 PHASE 3: LSTM DATA PREPARATION")
    print("=" * 50)
    
    # Initialize data preparator
    preparator = LSTMDataPreparator(
        sequence_length=30,
        prediction_horizon=1,
        classification_type='ternary'
    )
    
    # Run complete preparation
    data_path = 'data/features/final_feature_matrix.csv'
    results = preparator.run_complete_preparation(data_path)
    
    print("\n✅ LSTM data preparation completed successfully!")
    print("📁 Check data/processed/lstm_data/ for prepared data")


if __name__ == "__main__":
    main()
