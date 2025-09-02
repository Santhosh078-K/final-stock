import matplotlib
matplotlib.use('Agg') # Set the backend before importing pyplot
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.metrics import mean_absolute_percentage_error
import os

def generate_prediction_plot(historical_df, predictions, stock_ticker):
    """
    Generates and saves a plot comparing actual and predicted stock prices for the last month.
    
    Args:
        historical_df (pandas.DataFrame): DataFrame containing historical 'Close' data.
        predictions (numpy.ndarray): The predicted prices.
        stock_ticker (str): The ticker symbol for the plot title.
    Returns:
        str: The path to the saved plot image.
    """
    # Create the 'static' directory if it doesn't exist
    if not os.path.exists('static'):
        os.makedirs('static')

    # Ensure the predictions array is 1D for direct comparison
    predictions_1d = predictions.flatten()

    # Get the last month of data
    last_month_historical = historical_df.tail(30).copy()
    last_month_predictions = predictions_1d[-30:]
    
    # Calculate Mean Absolute Percentage Error (MAPE)
    try:
        mape = mean_absolute_percentage_error(last_month_historical['Close'], last_month_predictions)
        accuracy_percent = (1 - mape) * 100
        accuracy_text = f"Accuracy: {accuracy_percent:.2f}%"
    except Exception as e:
        accuracy_text = "Accuracy: N/A"
        print(f"Failed to calculate accuracy: {e}")

    # Set up the plot with a light background for better visibility
    plt.figure(figsize=(12, 7))
    plt.style.use('default') # Use default style for light background
    
    plt.title(f'{stock_ticker} Stock Price Prediction (Last 30 Days)\n{accuracy_text}', 
              fontsize=18, fontweight='bold', color='#111827') # Dark color for title
    plt.xlabel('Date', fontsize=14, color='#374151') # Dark color for x-axis label
    plt.ylabel('Closing Price (₹)', fontsize=14, color='#374151') # Dark color for y-axis label

    # Plot actual prices
    plt.plot(
        last_month_historical.index,
        last_month_historical['Close'],
        label='Actual Prices',
        color='#3b82f6', # A vibrant blue for actuals
        linewidth=2
    )
    
    # Plot predicted prices
    plt.plot(
        last_month_historical.index,
        last_month_predictions,
        label='Predicted Prices',
        color='#f59e0b', # A bright orange for predictions
        linestyle='--',
        linewidth=2
    )

    plt.legend(loc='lower right', fontsize=12, facecolor='#ffffff', framealpha=0.8)
    plt.xticks(rotation=45, ha='right', fontsize=10, color='#6b7280') # Dark color for x-axis ticks
    plt.yticks(fontsize=10, color='#6b7280') # Dark color for y-axis ticks
    
    plt.grid(True, linestyle=':', alpha=0.5, color='#9ca3af')
    plt.tight_layout()
    
    # Define a unique filename for the plot
    plot_filename = f'{stock_ticker}_prediction_plot.png'
    plot_path = os.path.join('static', plot_filename)
    
    print(f"Saving plot to {plot_path}")
    plt.savefig(plot_path)
    plt.close() # Close the plot to free up memory
    print("Plot saved successfully.")
    
    return plot_path
