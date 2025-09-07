"""
Enhanced Phase 3: LSTM Model Training with Better Class Balancing
Uses reduced thresholds and class weighting for more balanced predictions
"""

import os
import sys
import warnings
from datetime import datetime
import pandas as pd
import numpy as np
import pickle

# Add src to path
sys.path.append('src')

from lstm_data_preparation import LSTMDataPreparator
from lstm_simple_model import SimpleLSTMModel, train_bank_specific_models

warnings.filterwarnings('ignore')

def main():
    """
    Main function to run Enhanced Phase 3: LSTM Model Training
    """
    print("🚀 ENHANCED PHASE 3: LSTM MODEL TRAINING WITH BALANCED CLASSES")
    print("=" * 70)
    print(f"⏰ Started at: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print("=" * 70)
    
    # Create necessary directories
    os.makedirs('data/processed/lstm_data', exist_ok=True)
    os.makedirs('models/phase3', exist_ok=True)
    os.makedirs('outputs/charts/phase3', exist_ok=True)
    os.makedirs('outputs/reports/phase3', exist_ok=True)
    
    try:
        # STEP 1: Data Preparation with Sensitive Thresholds
        print("\n📊 STEP 1: Enhanced LSTM Data Preparation")
        print("-" * 50)
        
        # Check if feature data exists
        feature_data_path = 'data/features/final_feature_matrix.csv'
        if not os.path.exists(feature_data_path):
            print(f"❌ ERROR: Feature data not found at {feature_data_path}")
            print("Please run Phase 2 first to generate the feature matrix.")
            return
        
        # Initialize data preparator with more sensitive thresholds
        preparator = LSTMDataPreparator(
            sequence_length=60,
            prediction_horizon=1,
            classification_type='ternary',
            buy_threshold=0.005,   # 0.5% for BUY (very sensitive)
            sell_threshold=-0.005  # -0.5% for SELL (very sensitive)
        )
        
        print("🎯 Using sensitive thresholds for more balanced classes:")
        print(f"  - BUY threshold: {preparator.buy_threshold:.1%}")
        print(f"  - SELL threshold: {preparator.sell_threshold:.1%}")
        print(f"  - HOLD range: {preparator.sell_threshold:.1%} to {preparator.buy_threshold:.1%}")
        
        # Run data preparation
        preparation_results = preparator.run_complete_preparation(
            data_path=feature_data_path,
            output_dir='data/processed/lstm_data'
        )
        
        print("✅ Enhanced data preparation completed!")
        
        # STEP 2: Load Prepared Data
        print("\n🔄 STEP 2: Loading Prepared Data")
        print("-" * 50)
        
        # Load combined data splits
        X_train = np.load('data/processed/lstm_data/X_train.npy')
        X_val = np.load('data/processed/lstm_data/X_val.npy')
        X_test = np.load('data/processed/lstm_data/X_test.npy')
        y_train = np.load('data/processed/lstm_data/y_train.npy')
        y_val = np.load('data/processed/lstm_data/y_val.npy')
        y_test = np.load('data/processed/lstm_data/y_test.npy')
        
        # Load bank names
        with open('data/processed/lstm_data/bank_train.pkl', 'rb') as f:
            bank_train = pickle.load(f)
        with open('data/processed/lstm_data/bank_val.pkl', 'rb') as f:
            bank_val = pickle.load(f)
        with open('data/processed/lstm_data/bank_test.pkl', 'rb') as f:
            bank_test = pickle.load(f)
        
        print(f"✅ Data loaded successfully:")
        print(f"  - Training: {X_train.shape[0]} sequences")
        print(f"  - Validation: {X_val.shape[0]} sequences")
        print(f"  - Test: {X_test.shape[0]} sequences")
        print(f"  - Features: {X_train.shape[2]}")
        
        # Analyze class distribution
        print(f"\n📊 Class Distribution Analysis:")
        unique_train, counts_train = np.unique(y_train, return_counts=True)
        unique_val, counts_val = np.unique(y_val, return_counts=True)
        unique_test, counts_test = np.unique(y_test, return_counts=True)
        
        class_names = ['SELL', 'HOLD', 'BUY']
        total_samples = len(y_train) + len(y_val) + len(y_test)
        
        for i, (train_count, val_count, test_count) in enumerate(zip(counts_train, counts_val, counts_test)):
            total_count = train_count + val_count + test_count
            print(f"  {class_names[i]}: {total_count} samples ({total_count/total_samples*100:.1f}%)")
        
        # STEP 3: Train Enhanced Combined Model
        print("\n🤖 STEP 3: Training Enhanced LSTM Model")
        print("-" * 50)
        
        # Initialize combined model
        input_shape = (X_train.shape[1], X_train.shape[2])
        num_classes = len(np.unique(y_train))
        
        combined_model = SimpleLSTMModel(
            input_shape=input_shape,
            num_classes=num_classes,
            model_name="enhanced_lstm_combined"
        )
        
        # Build and train model with class weighting
        combined_model.build_model()
        
        # Train model with class weighting
        model_path = 'models/phase3/enhanced_lstm_combined.h5'
        combined_model.train(
            X_train, y_train, X_val, y_val,
            epochs=100,  # Increased epochs for better training
            batch_size=32,
            model_save_path=model_path,
            use_class_weighting=True  # Enable class weighting
        )
        
        # Evaluate combined model
        print("\n📊 Evaluating Enhanced Model...")
        combined_evaluation = combined_model.evaluate(X_test, y_test, bank_test)
        
        # Save combined model results
        with open('outputs/reports/phase3/enhanced_model_evaluation.json', 'w') as f:
            import json
            # Convert numpy types to Python types for JSON serialization
            def convert_numpy_types(obj):
                if isinstance(obj, np.integer):
                    return int(obj)
                elif isinstance(obj, np.floating):
                    return float(obj)
                elif isinstance(obj, np.ndarray):
                    return obj.tolist()
                return obj
            
            # Convert all numpy types in the evaluation results
            def recursive_convert(obj):
                if isinstance(obj, dict):
                    return {key: recursive_convert(value) for key, value in obj.items()}
                elif isinstance(obj, list):
                    return [recursive_convert(item) for item in obj]
                else:
                    return convert_numpy_types(obj)
            
            combined_evaluation_converted = recursive_convert(combined_evaluation)
            json.dump(combined_evaluation_converted, f, indent=2)
        
        print("✅ Enhanced model training completed!")
        
        # STEP 4: Generate Enhanced Summary Report
        print("\n📋 STEP 4: Generating Enhanced Summary Report")
        print("-" * 50)
        
        # Create summary report
        summary_report = {
            'phase': 'Enhanced Phase 3: LSTM Model Training with Balanced Classes',
            'timestamp': datetime.now().isoformat(),
            'thresholds': {
                'buy_threshold': preparator.buy_threshold,
                'sell_threshold': preparator.sell_threshold,
                'hold_range': f"{preparator.sell_threshold:.1%} to {preparator.buy_threshold:.1%}"
            },
            'data_info': {
                'total_sequences': len(X_train) + len(X_val) + len(X_test),
                'sequence_length': X_train.shape[1],
                'num_features': X_train.shape[2],
                'num_classes': num_classes,
                'banks_processed': list(set(bank_train + bank_val + bank_test))
            },
            'class_distribution': {
                'sell': int(counts_test[0]) if len(counts_test) > 0 else 0,
                'hold': int(counts_test[1]) if len(counts_test) > 1 else 0,
                'buy': int(counts_test[2]) if len(counts_test) > 2 else 0
            },
            'enhanced_model': {
                'accuracy': combined_evaluation['accuracy'],
                'avg_confidence': combined_evaluation['avg_prediction_confidence'],
                'class_weights_used': True
            }
        }
        
        # Save summary report
        with open('outputs/reports/phase3/enhanced_phase3_summary.json', 'w') as f:
            import json
            # Convert numpy types to Python types for JSON serialization
            def convert_numpy_types(obj):
                if isinstance(obj, np.integer):
                    return int(obj)
                elif isinstance(obj, np.floating):
                    return float(obj)
                elif isinstance(obj, np.ndarray):
                    return obj.tolist()
                return obj
            
            # Convert all numpy types in the summary report
            def recursive_convert(obj):
                if isinstance(obj, dict):
                    return {key: recursive_convert(value) for key, value in obj.items()}
                elif isinstance(obj, list):
                    return [recursive_convert(item) for item in obj]
                else:
                    return convert_numpy_types(obj)
            
            summary_report_converted = recursive_convert(summary_report)
            json.dump(summary_report_converted, f, indent=2)
        
        # Print summary
        print("\n" + "=" * 70)
        print("🎉 ENHANCED PHASE 3 COMPLETED SUCCESSFULLY!")
        print("=" * 70)
        print(f"📊 Enhanced Model Accuracy: {combined_evaluation['accuracy']:.4f}")
        print(f"🎯 Average Prediction Confidence: {combined_evaluation['avg_prediction_confidence']:.4f}")
        print(f"⚖️ Class Weighting: Enabled for balanced training")
        print(f"🎯 Sensitive Thresholds: ±0.5% for BUY/SELL signals")
        print(f"📁 Models saved in: models/phase3/")
        print(f"📊 Reports saved in: outputs/reports/phase3/")
        print("=" * 70)
        
        # Show class distribution improvement
        print(f"\n📊 CLASS DISTRIBUTION IMPROVEMENT:")
        print(f"  🔴 SELL: {counts_test[0] if len(counts_test) > 0 else 0} samples")
        print(f"  🟡 HOLD: {counts_test[1] if len(counts_test) > 1 else 0} samples")
        print(f"  🟢 BUY:  {counts_test[2] if len(counts_test) > 2 else 0} samples")
        print(f"\n💡 The model should now generate more BUY/SELL signals!")
        
    except Exception as e:
        print(f"\n❌ ERROR: {e}")
        print("Please check the error and try again.")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    main()
