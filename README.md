# Residential load forecasting with a hybrid residual-attention model

Code, trained weights and results for *Reducing Phase Lag and Noise in Residential Load Forecasting with a Hybrid Residual-Attention Model*. The model (`RobustRAN`) forecasts the short-term trend of household appliance energy use.

![Actual and predicted load over two days of the test period](Fig1_TimeSeries.png)

## Model

1. A 1-D convolution (64 filters) extracts local patterns.
2. A two-layer LSTM (128 units) models the sequence.
3. Four-head self-attention is added to the LSTM output through a residual connection.
4. Two dense layers produce the forecast.

The input is a window of 18 ten-minute steps (3 hours) with 11 features: six lags of the target, the hour of day as sine and cosine, outdoor temperature, outdoor humidity and wind speed.

The target is not the raw 10-minute load. It is the **one-hour rolling mean** of the `Appliances` column, so the metrics below describe the smoothed signal.

## Results

Metrics on the test period, the last 15% of the series in time order (2,939 predictions):

| R² | MAE | RMSE | MAPE | Peak accuracy | Peak F1 |
|---|---|---|---|---|---|
| 0.906 | 13.00 | 22.00 | 13.12% | 0.966 | 0.853 |

MAE and RMSE are in the unit of the dataset's `Appliances` column. The first four metrics can be recomputed from `predictions.csv`.

## Files

| File | Content |
|---|---|
| `model.ipynb` | Data preparation, training, evaluation and figures |
| `best_model.pth` | Trained PyTorch weights |
| `scaler_x.pkl`, `scaler_y.pkl` | Fitted input and target scalers |
| `predictions.csv` | Date, actual and predicted value for the test period |
| `Final_Metrics.txt` | Metrics as written by the notebook |
| `Fig1`–`Fig9` | Result figures |

## Running the notebook

1. Download `energydata_complete.csv` from the [UCI Appliances Energy Prediction dataset](https://archive.ics.uci.edu/dataset/374/appliances+energy+prediction) and put it next to `model.ipynb`.
2. Install the dependencies:

   ```bash
   pip install numpy pandas torch scikit-learn matplotlib seaborn joblib jupyter
   ```

3. Open `model.ipynb` and run the cells. A GPU is used if one is available.

The random seeds are fixed at 42, but results can still differ slightly between hardware and library versions.
