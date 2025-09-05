# Indian Banking Stock Analysis Project

## 📊 Project Overview

A comprehensive stock analysis system for 4 major Indian banking stocks (IndusInd, Kotak, IDBI, IOB) with technical indicators, visualizations, and investment insights.

## 🏗️ Project Structure

```
stock_project/
├── main_analysis.py           # Complete technical analysis script
├── run_phase1_simple.py      # Phase 1: Sentiment analysis pipeline
├── run_phase2.py             # Phase 2: Advanced feature engineering
├── utils.py                  # Helper functions
├── requirements.txt          # Package dependencies
├── README.md                # Project documentation
├── PHASE1_README.md         # Phase 1 implementation details
├── PHASE2_README.md         # Phase 2 implementation details
├── src/                     # Source code modules
│   ├── sentiment_analysis.py    # Phase 1: Sentiment analysis pipeline
│   ├── data_integration.py      # Phase 1: Data integration pipeline
│   └── advanced_feature_engineering.py  # Phase 2: Feature engineering
├── data/
│   ├── raw/                 # Original data files
│   │   ├── indian_banks_prices_full.xlsx
│   │   └── banking_news_2015_2025.csv
│   ├── processed/           # Phase 1: Processed and integrated data
│   │   ├── data_with_indicators.csv
│   │   ├── news_with_sentiment.csv
│   │   └── integrated_stock_sentiment_data.csv
│   └── features/            # Phase 2: Enhanced features
│       ├── final_feature_matrix.csv
│       └── feature_importance_analysis.csv
├── models/                  # Ready for Phase 3: ML models
├── notebooks/               # Ready for Phase 3: Jupyter notebooks
└── outputs/
    ├── charts/              # Phase 1: Visualization outputs
    ├── results/             # Phase 1: Analysis results
    ├── reports/             # Phase 1 & 2: Detailed reports
    ├── performance_reports/ # Ready for Phase 3
    ├── predictions/         # Ready for Phase 3
    └── visualizations/      # Ready for Phase 3
```

## 🚀 Quick Start

1. **Install Dependencies:**
   ```bash
   pip install -r requirements.txt
   ```

2. **Run Technical Analysis:**
   ```bash
   python main_analysis.py
   ```

3. **Run Sentiment Analysis (Phase 1):**
   ```bash
   python run_phase1_simple.py
   ```

4. **Run Advanced Feature Engineering (Phase 2):**
   ```bash
   python run_phase2.py
   ```

5. **View Results:**
   - Check `outputs/charts/` for visualizations
   - Check `outputs/results/` for analysis summaries
   - Check `data/processed/` for processed data
   - Check `data/features/` for enhanced features
   - Check `PHASE1_README.md` for Phase 1 details
   - Check `PHASE2_README.md` for Phase 2 details

## 📈 Analysis Features

### **Section 1: Data Loading & Cleaning**
- Loads Excel file with 4 bank sheets
- Cleans and standardizes data format
- Handles missing values and data types
- Saves cleaned data to CSV

### **Section 2: Exploratory Data Analysis**
- **Price Trends Chart**: All bank closing prices over time
- **Returns Distribution**: Daily returns histograms for each bank
- **Correlation Heatmap**: Inter-bank price correlations
- **Volume Analysis**: Trading volume trends with moving averages

### **Section 3: Technical Indicators**
- **20-day Simple Moving Average (SMA)**
- **14-day Relative Strength Index (RSI)**
- **30-day Rolling Volatility**
- **Moving Average Crossover Signals**
- **Price Position vs SMA**

### **Section 4: Technical Dashboard**
- **6 Comprehensive Charts:**
  1. Price vs Moving Average overlay
  2. RSI charts with overbought/oversold levels
  3. Volatility comparison over time
  4. Price vs Volume relationship
  5. Trading signals from SMA crossovers
  6. Summary statistics comparison table

### **Section 5: Analysis Summary**
- Performance rankings and risk analysis
- Sharpe ratio calculations
- Technical indicator insights
- Volume analysis and trends
- Investment recommendations
- Market timing insights

## 📊 Key Insights from Analysis

### **Performance Rankings:**
1. **KOTAKBANK**: 215.91% total return (Best performer)
2. **IDBI**: 74.59% total return
3. **IOB**: 7.93% total return
4. **INDUSINDBK**: -5.63% total return

### **Risk Analysis:**
1. **IDBI**: 47.83% volatility (Most volatile)
2. **IOB**: 44.95% volatility
3. **INDUSINDBK**: 41.44% volatility
4. **KOTAKBANK**: 26.22% volatility (Most stable)

### **Risk-Adjusted Returns (Sharpe Ratio):**
1. **KOTAKBANK**: 8.23 (Best risk-adjusted returns)
2. **IDBI**: 1.56
3. **IOB**: 0.18
4. **INDUSINDBK**: -0.14

### **Liquidity Analysis:**
1. **IDBI**: 10.3M avg daily volume (Most liquid)
2. **IOB**: 10.0M avg daily volume
3. **INDUSINDBK**: 5.3M avg daily volume
4. **KOTAKBANK**: 3.4M avg daily volume

## 🔧 Technical Indicators Used

### **Moving Averages**
- **20-day SMA**: Trend identification and support/resistance levels
- **Crossover Signals**: Buy/sell signals when price crosses SMA

### **RSI (Relative Strength Index)**
- **14-day RSI**: Momentum oscillator (0-100 scale)
- **Overbought Level**: 70+ (potential sell signal)
- **Oversold Level**: 30- (potential buy signal)

### **Volatility Analysis**
- **30-day Rolling Volatility**: Annualized volatility measure
- **Risk Assessment**: Helps identify periods of high/low market stress

## 📈 Generated Outputs

### **Charts (PNG format):**
- `price_trends.png`: All bank price movements over time
- `returns_distribution.png`: Daily returns distribution for each bank
- `correlation_heatmap.png`: Inter-bank correlation matrix
- `volume_analysis.png`: Trading volume trends
- `technical_dashboard.png`: Comprehensive 6-panel technical analysis

### **Data Files (CSV format):**
- `cleaned_data.csv`: Original data after cleaning
- `data_with_indicators.csv`: Data with all technical indicators
- `analysis_summary.csv`: Summary statistics for all banks

## 💡 Investment Insights

### **Best Investment Options:**
- **KOTAKBANK**: Best risk-adjusted returns with lowest volatility
- **IDBI**: High returns but higher risk (suitable for aggressive investors)

### **Market Timing:**
- **INDUSINDBK**: Currently oversold (RSI < 30) - potential buy opportunity
- **Volume Trends**: All banks showing declining volume trends

### **Diversification Benefits:**
- **IDBI-IOB**: Highest correlation (0.810) - limited diversification
- **KOTAKBANK**: Lower correlation with others - better for portfolio diversification

## 🛠️ Technical Requirements

- **Python 3.7+**
- **Pandas**: Data manipulation and analysis
- **NumPy**: Numerical computations
- **Matplotlib**: Basic plotting
- **Seaborn**: Enhanced visualizations
- **OpenPyXL**: Excel file reading

## 📝 Usage Notes

- The script automatically creates all necessary directories
- All outputs are saved with high resolution (300 DPI)
- Progress is displayed in real-time during execution
- Error handling is included for file operations
- The analysis covers data from 2015 to 2025

## 🔍 Customization

You can easily modify the analysis by:
- Changing technical indicator parameters in `utils.py`
- Adding new visualizations in `main_analysis.py`
- Adjusting chart styles and colors
- Adding new banks by updating the sheet names list

## 📞 Support

For questions or issues:
1. Check the console output for any error messages
2. Verify that all required packages are installed
3. Ensure the Excel file is in the correct location (`data/raw/`)

---

**Note**: This analysis is for educational purposes. Always consult with financial advisors before making investment decisions.
