import numpy as np
from sklearn.ensemble import RandomForestRegressor

def build_lstm_model(input_shape=None): # input_shape is not strictly used by RandomForest, but kept for compatibility
    """
    Builds and returns a RandomForestRegressor model.
    Args:
        input_shape (tuple): Placeholder for compatibility, not directly used by RandomForest.
    Returns:
        sklearn.ensemble.RandomForestRegressor: Configured Random Forest Regressor model.
    """
    # Initialize RandomForestRegressor
    # n_estimators: number of trees in the forest
    # random_state: for reproducibility
    model = RandomForestRegressor(n_estimators=100, random_state=42, n_jobs=-1) # n_jobs=-1 uses all available cores
    print("RandomForestRegressor model built.")
    return model

def train_model(model, X_train, y_train, epochs=None, batch_size=None): # epochs and batch_size are not used by RandomForest
    """
    Trains the RandomForestRegressor model.
    Args:
        model (sklearn.ensemble.RandomForestRegressor): The RandomForestRegressor model.
        X_train (numpy.ndarray): Training features.
        y_train (numpy.ndarray): Training labels.
        epochs (int): Not used by RandomForest.
        batch_size (int): Not used by RandomForest.
    """
    print("Training RandomForestRegressor model...")
    model.fit(X_train, y_train)
    print("Model training complete.")

def make_predictions(model, X_test, scaler):
    """
    Makes predictions on the test set and inverse transforms them.
    Args:
        model (sklearn.ensemble.RandomForestRegressor): The trained Random Forest model.
        X_test (numpy.ndarray): Test features.
        scaler (sklearn.preprocessing.MinMaxScaler): The scaler used for data.
    Returns:
        numpy.ndarray: Inverse transformed predictions.
    """
    print("Making predictions on test data...")
    predictions_scaled = model.predict(X_test)
    # RandomForestRegressor.predict returns a 1D array, reshape for inverse_transform
    predictions = scaler.inverse_transform(predictions_scaled.reshape(-1, 1))
    print("Predictions made and inverse transformed.")
    return predictions

def predict_next_day(model, scaled_data, scaler, time_steps):
    """
    Predicts the next day's stock price using the Random Forest model.
    Args:
        model (sklearn.ensemble.RandomForestRegressor): The trained Random Forest model.
        scaled_data (numpy.ndarray): All historical scaled data.
        scaler (sklearn.preprocessing.MinMaxScaler): The scaler used for data.
        time_steps (int): Number of past time steps required for prediction.
    Returns:
        float: The predicted next day's close price.
    """
    print("Predicting next day's price...")
    # Get the last 'time_steps' values from the scaled data to form the input for prediction
    last_time_steps_data = scaled_data[len(scaled_data) - time_steps:, 0] # Get 1D array of last N values
    
    # RandomForest expects a 2D array for a single sample (1, time_steps)
    next_day_input = last_time_steps_data.reshape(1, -1)
    
    next_day_prediction_scaled = model.predict(next_day_input)
    # Inverse transform the single predicted value
    next_day_prediction = scaler.inverse_transform(next_day_prediction_scaled.reshape(-1, 1))[0][0]
    print(f"Next day's predicted price: ₹{next_day_prediction:.2f}")
    return next_day_prediction
