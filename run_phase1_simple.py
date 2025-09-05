"""
Phase 1: Sentiment Analysis Pipeline & Data Integration (Simplified Version)
Main script to run the complete Phase 1 pipeline for Indian Banking Stock Analysis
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
from sentiment_analysis import BankingSentimentAnalyzer
from data_integration import DataIntegrator

warnings.filterwarnings('ignore')

def main():
    """
    Main function to run Phase 1 pipeline (simplified version)
    """
    print("🚀 PHASE 1: SENTIMENT ANALYSIS PIPELINE & DATA INTEGRATION")
    print("=" * 70)
    print(f"Started at: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print("=" * 70)
    
    # Create necessary directories
    os.makedirs('data/processed', exist_ok=True)
    os.makedirs('outputs/charts', exist_ok=True)
    os.makedirs('outputs/results', exist_ok=True)
    
    try:
        # STEP 1: Sentiment Analysis Pipeline
        print("\n📰 STEP 1: SENTIMENT ANALYSIS PIPELINE")
        print("-" * 50)
        
        sentiment_analyzer = BankingSentimentAnalyzer()
        
        # Load and analyze news data
        news_file = 'data/raw/banking_news_2015_2025.csv'
        if not os.path.exists(news_file):
            raise FileNotFoundError(f"News file not found: {news_file}")
        
        news_df = sentiment_analyzer.load_news_data(news_file)
        news_with_sentiment = sentiment_analyzer.apply_sentiment_analysis(news_df)
        
        # Save intermediate results
        news_with_sentiment.to_csv('data/processed/news_with_sentiment.csv', index=False)
        print("✅ Saved: news_with_sentiment.csv")
        
        # Aggregate daily sentiment
        daily_sentiment = sentiment_analyzer.aggregate_daily_sentiment(news_with_sentiment)
        daily_sentiment.to_csv('data/processed/daily_sentiment_aggregated.csv', index=False)
        print("✅ Saved: daily_sentiment_aggregated.csv")
        
        # Create rolling features
        sentiment_with_rolling = sentiment_analyzer.create_rolling_features(daily_sentiment)
        sentiment_with_rolling.to_csv('data/processed/sentiment_features_complete.csv', index=False)
        print("✅ Saved: sentiment_features_complete.csv")
        
        # Generate sentiment visualizations
        sentiment_analyzer.generate_sentiment_visualizations(sentiment_with_rolling)
        print("✅ Generated sentiment visualizations")
        
        # Validate sentiment analysis
        sentiment_validation = sentiment_analyzer.validate_sentiment_data(sentiment_with_rolling)
        
        # STEP 2: Data Integration Pipeline
        print("\n🔗 STEP 2: DATA INTEGRATION PIPELINE")
        print("-" * 50)
        
        data_integrator = DataIntegrator()
        
        # Load stock data
        stock_file = 'data/processed/data_with_indicators.csv'
        if not os.path.exists(stock_file):
            raise FileNotFoundError(f"Stock data file not found: {stock_file}")
        
        stock_data = data_integrator.load_stock_data(stock_file)
        
        # Align sentiment to trading dates
        aligned_sentiment = data_integrator.align_sentiment_to_trading_dates(
            sentiment_with_rolling, stock_data
        )
        
        # Integrate data
        integrated_data = data_integrator.integrate_stock_sentiment_data(
            stock_data, aligned_sentiment
        )
        
        # Create additional features
        enhanced_data = data_integrator.create_sentiment_momentum_features(integrated_data)
        
        # Handle missing data
        final_data = data_integrator.handle_missing_data(enhanced_data)
        
        # Validate integration
        integration_validation = data_integrator.validate_integration(final_data)
        
        # Skip problematic visualizations for now
        print("⚠️ Skipping integration visualizations due to data issues")
        
        # Save final integrated dataset
        data_integrator.save_integrated_data(
            final_data, 'data/processed/integrated_stock_sentiment_data.csv'
        )
        print("✅ Saved: integrated_stock_sentiment_data.csv")
        
        # STEP 3: Save Validation Reports
        print("\n📋 STEP 3: SAVING VALIDATION REPORTS")
        print("-" * 50)
        
        import json
        
        # Save sentiment validation report
        with open('outputs/results/sentiment_validation_report.json', 'w') as f:
            json.dump(sentiment_validation, f, indent=2, default=str)
        print("✅ Saved: sentiment_validation_report.json")
        
        # Save integration validation report
        with open('outputs/results/integration_validation_report.json', 'w') as f:
            json.dump(integration_validation, f, indent=2, default=str)
        print("✅ Saved: integration_validation_report.json")
        
        # STEP 4: Generate Summary Report
        print("\n📊 STEP 4: GENERATING SUMMARY REPORT")
        print("-" * 50)
        
        generate_summary_report(news_with_sentiment, final_data, 
                              sentiment_validation, integration_validation)
        
        print("\n" + "=" * 70)
        print("🎉 PHASE 1 COMPLETED SUCCESSFULLY!")
        print("=" * 70)
        print(f"Completed at: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
        print("\n📁 OUTPUT FILES GENERATED:")
        print("Data Files:")
        print("  - data/processed/news_with_sentiment.csv")
        print("  - data/processed/daily_sentiment_aggregated.csv")
        print("  - data/processed/sentiment_features_complete.csv")
        print("  - data/processed/integrated_stock_sentiment_data.csv")
        print("\nVisualizations:")
        print("  - outputs/charts/sentiment_timeseries.png")
        print("  - outputs/charts/sentiment_distributions.png")
        print("  - outputs/charts/news_volume_timeseries.png")
        print("  - outputs/charts/sentiment_correlation_heatmap.png")
        print("\nReports:")
        print("  - outputs/results/sentiment_validation_report.json")
        print("  - outputs/results/integration_validation_report.json")
        print("  - outputs/results/phase1_summary_report.txt")
        
    except Exception as e:
        print(f"\n❌ ERROR: {str(e)}")
        print("Please check the error and try again.")
        return 1
    
    return 0


def generate_summary_report(news_df, integrated_df, sentiment_validation, integration_validation):
    """
    Generate a comprehensive summary report
    """
    report_lines = []
    report_lines.append("PHASE 1: SENTIMENT ANALYSIS & DATA INTEGRATION - SUMMARY REPORT")
    report_lines.append("=" * 70)
    report_lines.append(f"Generated on: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    report_lines.append("")
    
    # News Analysis Summary
    report_lines.append("📰 NEWS ANALYSIS SUMMARY")
    report_lines.append("-" * 30)
    report_lines.append(f"Total news articles processed: {len(news_df)}")
    report_lines.append(f"Banks covered: {', '.join(news_df['Bank'].unique())}")
    report_lines.append(f"Date range: {news_df['Date'].min()} to {news_df['Date'].max()}")
    report_lines.append(f"Average sentiment score: {news_df['composite_sentiment'].mean():.3f}")
    report_lines.append(f"Sentiment distribution:")
    sentiment_dist = news_df['sentiment_category'].value_counts()
    for category, count in sentiment_dist.items():
        report_lines.append(f"  - {category}: {count} articles ({count/len(news_df)*100:.1f}%)")
    report_lines.append("")
    
    # Integration Summary
    report_lines.append("🔗 DATA INTEGRATION SUMMARY")
    report_lines.append("-" * 30)
    report_lines.append(f"Total integrated records: {len(integrated_df)}")
    report_lines.append(f"Banks: {', '.join(integrated_df['Bank'].unique())}")
    report_lines.append(f"Date range: {integrated_df['Date'].min()} to {integrated_df['Date'].max()}")
    report_lines.append(f"Total features: {len(integrated_df.columns)}")
    report_lines.append(f"Records with sentiment data: {integrated_df['has_news'].sum()}")
    report_lines.append(f"Sentiment coverage: {integrated_df['has_news'].sum()/len(integrated_df)*100:.1f}%")
    report_lines.append("")
    
    # Feature Summary
    report_lines.append("📊 FEATURE SUMMARY")
    report_lines.append("-" * 30)
    stock_features = [col for col in integrated_df.columns if col in 
                     ['Date', 'Bank', 'close', 'high', 'low', 'open', 'volume', 
                      'sma_20', 'rsi_14', 'volatility_30', 'daily_return']]
    sentiment_features = [col for col in integrated_df.columns if 'sentiment' in col.lower()]
    news_features = [col for col in integrated_df.columns if 'news' in col.lower()]
    
    report_lines.append(f"Stock/Technical features: {len(stock_features)}")
    report_lines.append(f"Sentiment features: {len(sentiment_features)}")
    report_lines.append(f"News volume features: {len(news_features)}")
    report_lines.append("")
    
    # Data Quality Summary
    report_lines.append("🔍 DATA QUALITY SUMMARY")
    report_lines.append("-" * 30)
    missing_data = integrated_df.isnull().sum()
    missing_cols = missing_data[missing_data > 0]
    if len(missing_cols) == 0:
        report_lines.append("✅ No missing data detected")
    else:
        report_lines.append("⚠️ Missing data detected:")
        for col, count in missing_cols.items():
            report_lines.append(f"  - {col}: {count} missing values")
    report_lines.append("")
    
    # Bank Coverage Summary
    report_lines.append("🏦 BANK COVERAGE SUMMARY")
    report_lines.append("-" * 30)
    bank_coverage = integrated_df['Bank'].value_counts()
    for bank, count in bank_coverage.items():
        sentiment_count = integrated_df[integrated_df['Bank'] == bank]['has_news'].sum()
        report_lines.append(f"{bank}: {count} records, {sentiment_count} with sentiment data")
    report_lines.append("")
    
    # Next Steps
    report_lines.append("🚀 NEXT STEPS")
    report_lines.append("-" * 30)
    report_lines.append("Phase 1 completed successfully! Ready for:")
    report_lines.append("  - Phase 2: Machine Learning Model Development")
    report_lines.append("  - Phase 3: Model Training and Validation")
    report_lines.append("  - Phase 4: Prediction and Trading Strategy")
    report_lines.append("")
    report_lines.append("The integrated dataset is ready for machine learning with:")
    report_lines.append("  - Technical indicators (SMA, RSI, volatility)")
    report_lines.append("  - Sentiment scores (VADER, TextBlob, composite)")
    report_lines.append("  - Rolling sentiment features (3d, 7d, 14d)")
    report_lines.append("  - News volume indicators")
    report_lines.append("  - Sentiment-momentum features")
    
    # Save report
    with open('outputs/results/phase1_summary_report.txt', 'w') as f:
        f.write('\n'.join(report_lines))
    
    print("✅ Generated: phase1_summary_report.txt")


if __name__ == "__main__":
    exit_code = main()
    sys.exit(exit_code)
