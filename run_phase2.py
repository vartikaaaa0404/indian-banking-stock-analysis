"""
Phase 2: Advanced Feature Engineering Enhancement
Main script to run Phase 2 of the Indian Banking Stock Analysis Project
"""

import os
import sys
import warnings
from datetime import datetime
import pandas as pd
import numpy as np

# Add src directory to path
sys.path.append('src')

# Import our custom modules
from advanced_feature_engineering import AdvancedFeatureEngineer

warnings.filterwarnings('ignore')

def main():
    """
    Main function to run Phase 2 pipeline
    """
    print("🚀 PHASE 2: ADVANCED FEATURE ENGINEERING ENHANCEMENT")
    print("=" * 70)
    print(f"Started at: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print("=" * 70)
    
    # Create necessary directories
    os.makedirs('data/features', exist_ok=True)
    os.makedirs('outputs/reports/phase2', exist_ok=True)
    os.makedirs('outputs/visualizations/phase2', exist_ok=True)
    
    try:
        # Load integrated data from Phase 1
        integrated_file = 'data/processed/integrated_stock_sentiment_data.csv'
        if not os.path.exists(integrated_file):
            raise FileNotFoundError(f"Phase 1 integrated data not found: {integrated_file}")
        
        print("📊 Loading integrated dataset from Phase 1...")
        integrated_data = pd.read_csv(integrated_file)
        print(f"✅ Loaded {len(integrated_data)} records with {len(integrated_data.columns)} features")
        
        # Initialize advanced feature engineer
        print("\n🔧 Initializing Advanced Feature Engineer...")
        feature_engineer = AdvancedFeatureEngineer(integrated_data)
        
        # Run complete advanced feature engineering pipeline
        print("\n🚀 Running Advanced Feature Engineering Pipeline...")
        enhanced_data, results = feature_engineer.run_complete_pipeline()
        
        # Save enhanced dataset
        print("\n💾 Saving enhanced dataset...")
        enhanced_data.to_csv('data/features/final_feature_matrix.csv', index=False)
        print("✅ Saved: final_feature_matrix.csv")
        
        # Save feature importance analysis
        results['importance_df'].to_csv('data/features/feature_importance_analysis.csv', index=False)
        print("✅ Saved: feature_importance_analysis.csv")
        
        # Save validation report
        import json
        with open('outputs/reports/phase2/feature_validation_report.json', 'w') as f:
            json.dump(results['validation_report'], f, indent=2, default=str)
        print("✅ Saved: feature_validation_report.json")
        
        # Save feature documentation
        with open('outputs/reports/phase2/feature_documentation.json', 'w') as f:
            json.dump(results['feature_documentation'], f, indent=2, default=str)
        print("✅ Saved: feature_documentation.json")
        
        # Save feature categories summary
        with open('outputs/reports/phase2/feature_categories_summary.json', 'w') as f:
            json.dump(results['feature_categories'], f, indent=2, default=str)
        print("✅ Saved: feature_categories_summary.json")
        
        # Generate summary report
        print("\n📊 Generating Phase 2 Summary Report...")
        generate_phase2_summary(enhanced_data, results)
        
        print("\n" + "=" * 70)
        print("🎉 PHASE 2 COMPLETED SUCCESSFULLY!")
        print("=" * 70)
        print(f"Completed at: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
        print("\n📁 OUTPUT FILES GENERATED:")
        print("Data Files:")
        print("  - data/features/final_feature_matrix.csv")
        print("  - data/features/feature_importance_analysis.csv")
        print("\nReports:")
        print("  - outputs/reports/phase2/feature_validation_report.json")
        print("  - outputs/reports/phase2/feature_documentation.json")
        print("  - outputs/reports/phase2/feature_categories_summary.json")
        print("  - outputs/reports/phase2/phase2_summary_report.txt")
        
        # Print feature summary
        print("\n📈 FEATURE ENGINEERING SUMMARY:")
        print(f"Total features created: {len(enhanced_data.columns)}")
        print(f"Selected features: {len(enhanced_data.columns) - 8}")  # Exclude metadata columns
        print(f"Feature categories: {len(results['feature_categories'])}")
        
        for category, count in results['feature_categories'].items():
            print(f"  - {category}: {count} features")
        
    except Exception as e:
        print(f"\n❌ ERROR: {str(e)}")
        print("Please check the error and try again.")
        return 1
    
    return 0


def generate_phase2_summary(enhanced_data, results):
    """
    Generate comprehensive Phase 2 summary report
    """
    report_lines = []
    report_lines.append("PHASE 2: ADVANCED FEATURE ENGINEERING - SUMMARY REPORT")
    report_lines.append("=" * 70)
    report_lines.append(f"Generated on: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    report_lines.append("")
    
    # Dataset Summary
    report_lines.append("📊 ENHANCED DATASET SUMMARY")
    report_lines.append("-" * 30)
    report_lines.append(f"Total records: {len(enhanced_data)}")
    report_lines.append(f"Total features: {len(enhanced_data.columns)}")
    report_lines.append(f"Banks covered: {', '.join(enhanced_data['Bank'].unique())}")
    report_lines.append(f"Date range: {enhanced_data['Date'].min()} to {enhanced_data['Date'].max()}")
    report_lines.append("")
    
    # Feature Categories Summary
    report_lines.append("🔧 FEATURE CATEGORIES SUMMARY")
    report_lines.append("-" * 30)
    for category, count in results['feature_categories'].items():
        report_lines.append(f"{category.replace('_', ' ').title()}: {count} features")
    report_lines.append("")
    
    # Top Features
    report_lines.append("🏆 TOP 10 MOST IMPORTANT FEATURES")
    report_lines.append("-" * 30)
    top_features = results['importance_df'].head(10)
    for _, row in top_features.iterrows():
        report_lines.append(f"{row['feature']}: {row['importance']:.4f} ({row['category']})")
    report_lines.append("")
    
    # Data Quality Summary
    report_lines.append("🔍 DATA QUALITY SUMMARY")
    report_lines.append("-" * 30)
    missing_data = enhanced_data.isnull().sum()
    missing_cols = missing_data[missing_data > 0]
    if len(missing_cols) == 0:
        report_lines.append("✅ No missing data detected")
    else:
        report_lines.append("⚠️ Missing data detected:")
        for col, count in missing_cols.head(10).items():
            report_lines.append(f"  - {col}: {count} missing values")
    report_lines.append("")
    
    # Feature Engineering Achievements
    report_lines.append("🎯 FEATURE ENGINEERING ACHIEVEMENTS")
    report_lines.append("-" * 30)
    report_lines.append("✅ Sentiment Dynamics: Advanced momentum and acceleration features")
    report_lines.append("✅ News Volume Metrics: Z-scores, spikes, and quality indicators")
    report_lines.append("✅ Temporal Patterns: Day-of-week, seasonal, and calendar effects")
    report_lines.append("✅ Cross-Domain Features: Sentiment × Technical interactions")
    report_lines.append("✅ Sector Features: Bank vs sector sentiment analysis")
    report_lines.append("✅ Market Context: Regime detection and stress indicators")
    report_lines.append("✅ Feature Selection: Top 50 features selected based on importance")
    report_lines.append("")
    
    # Next Steps
    report_lines.append("🚀 NEXT STEPS")
    report_lines.append("-" * 30)
    report_lines.append("Phase 2 completed successfully! Ready for:")
    report_lines.append("  - Phase 3: Machine Learning Model Development")
    report_lines.append("  - Model Training with enhanced feature set")
    report_lines.append("  - Feature importance analysis and model interpretation")
    report_lines.append("")
    report_lines.append("The enhanced feature matrix is ready for:")
    report_lines.append("  - Traditional ML models (Random Forest, XGBoost)")
    report_lines.append("  - Deep learning models (LSTM, Transformer)")
    report_lines.append("  - Ensemble methods combining multiple approaches")
    report_lines.append("")
    report_lines.append("Key advantages of the enhanced feature set:")
    report_lines.append("  - Rich sentiment dynamics capturing market psychology")
    report_lines.append("  - Cross-domain interactions revealing complex relationships")
    report_lines.append("  - Sector-wide features for relative performance analysis")
    report_lines.append("  - Market regime awareness for adaptive modeling")
    
    # Save report
    with open('outputs/reports/phase2/phase2_summary_report.txt', 'w') as f:
        f.write('\n'.join(report_lines))
    
    print("✅ Generated: phase2_summary_report.txt")


if __name__ == "__main__":
    exit_code = main()
    sys.exit(exit_code)
