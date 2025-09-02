import os
from flask import Flask, render_template, request, jsonify
import numpy as np

# Import our custom modules
from data_handler import fetch_stock_data, preprocess_data, create_dataset, fetch_nifty_price, fetch_sensex_price, fetch_company_info
from model_trainer import build_lstm_model, train_model, make_predictions, predict_next_day
from visualizer import generate_prediction_plot

# Suppress TensorFlow warnings
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'

# Initialize Flask App
app = Flask(__name__)

# Define the number of past time steps to consider for prediction
TIME_STEPS = 30

# Hardcoded list of top 20 companies and their symbols
# In a real-world scenario, this would be fetched from a reliable data source.
TOP_20_COMPANIES = [
    {'name': 'Tata Consultancy Services', 'ticker': 'TCS.NS'},
    {'name': 'Reliance Industries', 'ticker': 'RELIANCE.NS'},
    {'name': 'HDFC Bank', 'ticker': 'HDFCBANK.NS'},
    {'name': 'Infosys', 'ticker': 'INFY.NS'},
    {'name': 'ICICI Bank', 'ticker': 'ICICIBANK.NS'},
    {'name': 'Hindustan Unilever', 'ticker': 'HINDUNILVR.NS'},
    {'name': 'Larsen & Toubro', 'ticker': 'LT.NS'},
    {'name': 'State Bank of India', 'ticker': 'SBIN.NS'},
    {'name': 'Bajaj Finance', 'ticker': 'BAJFINANCE.NS'},
    {'name': 'Kotak Mahindra Bank', 'ticker': 'KOTAKBANK.NS'},
    {'name': 'Bharti Airtel', 'ticker': 'BHARTIARTL.NS'},
    {'name': 'Asian Paints', 'ticker': 'ASIANPAINT.NS'},
    {'name': 'Axis Bank', 'ticker': 'AXISBANK.NS'},
    {'name': 'Maruti Suzuki', 'ticker': 'MARUTI.NS'},
    {'name': 'Titan Company', 'ticker': 'TITAN.NS'},
    {'name': 'Wipro', 'ticker': 'WIPRO.NS'},
    {'name': 'Nestle India', 'ticker': 'NESTLEIND.NS'},
    {'name': 'Tech Mahindra', 'ticker': 'TECHM.NS'},
    {'name': 'UltraTech Cement', 'ticker': 'ULTRACEMCO.NS'},
    {'name': 'Power Grid Corporation', 'ticker': 'POWERGRID.NS'}
]

@app.route('/')
def home():
    """
    Renders the single HTML page that contains both the home and prediction views.
    """
    return render_template('stock_predictor.html')

@app.route('/predict_api', methods=['POST'])
def predict_api():
    """
    Handles the stock price prediction request and returns data for Chart.js.
    """
    stock_ticker = request.form.get('stock_ticker')
    if not stock_ticker:
        return jsonify({'success': False, 'error': 'No stock ticker provided.'}), 400

    # Ensure the stock ticker for Indian exchanges has the .NS suffix for yfinance
    indian_stock_ticker = stock_ticker.upper()
    if not indian_stock_ticker.endswith('.NS'):
        indian_stock_ticker += '.NS'

    try:
        df = fetch_stock_data(indian_stock_ticker)
        if df.empty:
            return jsonify({'success': False, 'error': f"Could not fetch data for ticker: {stock_ticker}. Please check the ticker symbol."}), 400

        if 'Close' not in df.columns:
            return jsonify({'success': False, 'error': "Fetched data does not contain a 'Close' column."}), 400

        data = df['Close'].values.reshape(-1, 1)
        last_close_price = float(df['Close'].iloc[-1])

        if len(data) < TIME_STEPS + 2:
            return jsonify({'success': False, 'error': f"Not enough historical data for {stock_ticker}. Need at least {TIME_STEPS + 2} data points."}), 400

        scaler, scaled_data, training_data_len = preprocess_data(data, TIME_STEPS)

        train_data = scaled_data[0:training_data_len, :]
        test_data = scaled_data[training_data_len - TIME_STEPS:, :]

        # Create training and testing datasets
        X_train, y_train = create_dataset(train_data, TIME_STEPS)
        X_test, y_test = create_dataset(test_data, TIME_STEPS)

        model = build_lstm_model()
        train_model(model, X_train, y_train)

        predictions = make_predictions(model, X_test, scaler)

        # Prepare data for Chart.js
        historical_df = df.iloc[len(df) - len(predictions):].copy()
        
        # Generate and save the plot using the new visualizer file
        plot_url = generate_prediction_plot(historical_df, predictions, stock_ticker)
        
        next_day_prediction = predict_next_day(model, scaled_data, scaler, TIME_STEPS)
        next_day_prediction = float(next_day_prediction)

        if next_day_prediction > last_close_price:
            tomorrow_chance = "High Chance (Price Expected to Rise)"
        elif next_day_prediction < last_close_price:
            tomorrow_chance = "Low Chance (Price Expected to Fall)"
        else:
            tomorrow_chance = "Neutral (Price Expected to Remain Stable)"

        return jsonify({
            'success': True,
            'plot_url': plot_url,
            'predicted_price': next_day_prediction,
            'last_close_price': last_close_price,
            'tomorrow_chance': tomorrow_chance
        })

    except Exception as e:
        import traceback
        traceback.print_exc()
        return jsonify({'success': False, 'error': str(e)}), 500

@app.route('/nifty_price', methods=['GET'])
def get_nifty_price():
    """
    Fetches and returns the current Nifty price.
    """
    try:
        nifty_price = fetch_nifty_price()
        if nifty_price:
            return jsonify({'success': True, 'nifty_price': nifty_price})
        else:
            return jsonify({'success': False, 'error': 'Could not fetch Nifty price.'}), 500
    except Exception as e:
        return jsonify({'success': False, 'error': str(e)}), 500
    
@app.route('/sensex_price', methods=['GET'])
def get_sensex_price():
    """
    Fetches and returns the current SENSEX price.
    """
    try:
        sensex_price = fetch_sensex_price()
        if sensex_price:
            return jsonify({'success': True, 'sensex_price': sensex_price})
        else:
            return jsonify({'success': False, 'error': 'Could not fetch SENSEX price.'}), 500
    except Exception as e:
        return jsonify({'success': False, 'error': str(e)}), 500

@app.route('/top_companies', methods=['GET'])
def get_top_companies():
    """
    Fetches and returns the current prices and names of the top 20 companies.
    """
    companies_data = []
    # Use the hardcoded list of tickers, but fetch dynamic name and price
    for company in TOP_20_COMPANIES:
        try:
            name, price = fetch_company_info(company['ticker'])
            if name and price:
                companies_data.append({
                    'name': name,
                    'ticker': company['ticker'],
                    'price': price
                })
            else:
                print(f"Failed to fetch data for {company['ticker']}: Name or price not available.")
        except Exception as e:
            print(f"An unexpected error occurred while fetching data for {company['ticker']}: {e}")

    if companies_data:
        return jsonify({'success': True, 'companies': companies_data})
    else:
        return jsonify({'success': False, 'error': 'Could not fetch data for top companies.'}), 500

if __name__ == '__main__':
    app.run(debug=True)
