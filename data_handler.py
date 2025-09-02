import numpy as np
import pandas as pd
import yfinance as yf
from sklearn.preprocessing import MinMaxScaler
import time

def fetch_stock_data(ticker, period='5y', interval='1d'):
    """
    Fetches historical stock data for a given ticker using yfinance with retries.
    Args:
        ticker (str): The stock ticker symbol (e.g., 'TSLA', 'TATASTEEL.NS').
        period (str): Data period (e.g., '1y', '5y', 'max').
        interval (str): Data interval (e.g., '1d', '1wk', '1mo').
    Returns:
        pandas.DataFrame: Historical stock data.
    """
    print(f"Fetching data for {ticker}...")
    
    # Try fetching data up to 3 times with a delay
    for i in range(3):
        try:
            df = yf.download(ticker, period=period, interval=interval)
            if not df.empty:
                print(f"Data fetched. Shape: {df.shape}")
                return df
            else:
                print(f"Attempt {i+1}: Data fetched but DataFrame is empty. Retrying...")
                time.sleep(2 ** i) # Exponential backoff
        except Exception as e:
            print(f"Attempt {i+1}: Failed to download data. Error: {e}. Retrying...")
            time.sleep(2 ** i) # Exponential backoff

    print("Failed to fetch data after multiple attempts.")
    return pd.DataFrame() # Return an empty DataFrame after all retries fail

def fetch_company_info(ticker):
    """
    Fetches the company name and latest price for a given ticker.
    Args:
        ticker (str): The stock ticker symbol.
    Returns:
        tuple: (company_name, latest_price) or (None, None) if an error occurs.
    """
    try:
        stock = yf.Ticker(ticker)
        # Fetch info and latest data
        info = stock.info
        hist = stock.history(period="1d", interval="1m")
        if not hist.empty and 'Close' in hist.columns and 'longName' in info:
            long_name = info['longName']
            latest_price = float(hist['Close'].iloc[-1])
            return long_name, latest_price
    except Exception as e:
        print(f"Failed to fetch company info for {ticker}: {e}")
    return None, None

def fetch_nifty_price():
    """
    Fetches the current Nifty 50 index price using yfinance.
    Returns:
        float: The current close price of the Nifty 50 index.
    """
    # The ticker for the Nifty 50 index is '^NSEI'
    df = fetch_stock_data('^NSEI', period='1d', interval='1m')
    if not df.empty and 'Close' in df.columns:
        return float(df['Close'].iloc[-1])
    return None

def fetch_sensex_price():
    """
    Fetches the current SENSEX index price using yfinance.
    Returns:
        float: The current close price of the SENSEX index.
    """
    # The ticker for the SENSEX index is '^BSESN'
    try:
        sensex = yf.Ticker('^BSESN')
        hist = sensex.history(period="1d", interval="1m")
        if not hist.empty and 'Close' in hist.columns:
            return float(hist['Close'].iloc[-1])
    except Exception as e:
        print(f"Failed to fetch Sensex price using Ticker object: {e}")
    # Fallback to the original method if the Ticker object fails
    df = fetch_stock_data('^BSESN', period='1d', interval='1m')
    if not df.empty and 'Close' in df.columns:
        return float(df['Close'].iloc[-1])
    return None

def preprocess_data(data, time_steps):
    """
    Scales the data and prepares it for training/testing split.
    Args:
        data (numpy.ndarray): The 'Close' price data (reshaped to -1, 1).
        time_steps (int): Number of past time steps for feature creation.
    Returns:
        tuple: (MinMaxScaler instance, scaled data, training data length)
    """
    # Scale the data to be between 0 and 1
    scaler = MinMaxScaler(feature_range=(0, 1))
    scaled_data = scaler.fit_transform(data)
    print(f"Data scaled. Min: {scaled_data.min()}, Max: {scaled_data.max()}")

    # Determine training data length (80% of total data)
    training_data_len = int(len(scaled_data) * 0.8)
    print(f"Training data length: {training_data_len} samples")

    return scaler, scaled_data, training_data_len

def create_dataset(data, time_steps):
    """
    Creates feature and target arrays for a traditional ML model.
    Each X sample will be a sequence of 'time_steps' past data points.
    Each Y sample will be the next data point after the sequence in X.
    Args:
        data (numpy.ndarray): Scaled data (either training or testing subset).
        time_steps (int): Number of past time steps to consider as features.
    Returns:
        tuple: (X_data, Y_data) numpy arrays.
    """
    X, Y = [], []
    for i in range(len(data) - time_steps): # Adjusted loop range for ML model
        X.append(data[i:(i + time_steps), 0]) # This appends a 1D array of shape (time_steps,)
        Y.append(data[i + time_steps, 0])
    return np.array(X), np.array(Y)
