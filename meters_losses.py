import pandas as pd
import matplotlib.pyplot as plt
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.ensemble import RandomForestRegressor, HistGradientBoostingRegressor
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error, mean_absolute_error
from sklearn.neural_network import MLPRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
import numpy as np

pd.set_option("display.max_rows", 10)
pd.set_option("display.max_columns", None)
pd.set_option("display.width", None)

""" APPROACH M01:
- inputs: individual turbines' power output
- output: meters' power outputs
=> As simple as possible, no dependency on weather etc.
"""


def scatterthat(series_list, xaxis, title="Scatter Plot", xlabel="Index", ylabel="Value", figsize=(14, 10),
                color=['black'], alpha=0.1, s=1, ylim=None):
    """
    Create a scatterplot from a pandas Series.

    Parameters:
    -----------
    series : pd.Series
        The pandas Series to plot (shape: (n,))
    title : str
        Title of the plot
    xlabel : str
        Label for x-axis
    ylabel : str
        Label for y-axis
    figsize : tuple
        Figure size (width, height)
    color : str
        Color of the scatter points
    alpha : float
        Transparency of points (0-1)
    s : int
        Size of scatter points

    Returns:
    --------
    fig, ax : matplotlib figure and axes objects
    """
    # Create figure and axis
    fig, ax = plt.subplots(figsize=figsize)

    for i, series in enumerate(series_list):
        ax.scatter(xaxis, series.values, c=color[i], alpha=alpha, s=s)
    if not ylim is None:
        ax.set_ylim([ylim[0], ylim[1]])

    # Set labels and title
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.set_title(title)

    # Add grid for better readability
    ax.grid(True, alpha=0.3)

    # Tight layout for better spacing
    plt.tight_layout()
    plt.show()

    return fig, ax

# Example usage:
# series = pd.Series(np.random.randn(55409))
# fig, ax = plot_series_scatter(series, title="My Data", ylabel="Values")
# plt.show()

def _eval(y_pred, y_test, title=None):

    rmse = np.sqrt(mean_squared_error(y_test, y_pred))
    mae = mean_absolute_error(y_test, y_pred)
    mape = np.mean(np.abs((y_test - y_pred) / y_test)) * 100
    if title is not None:
        print(title)
    print(f"RMSE (test set): {rmse:.2f}")
    print(f"MAE  (test set): {mae:.2f}")
    print(f"MAPE (test set): {mape:.3f}%")

    return rmse, mae, mape


def ridgereg(X, y, X_test, y_test, scaling_values=None, title=None):

    if not scaling_values is None:
        X /= scaling_values[0]
        X_test /= scaling_values[0]
        y /= scaling_values[1]

    model = Ridge(alpha=1.0, random_state=42)
    model.fit(X, y)
    y_pred = model.predict(X_test) * scaling_values[1]

    return _eval(y_pred, y_test, title)


def hgbreg(X, y, X_test, y_test, scaling_values=None, title=None):

    if not scaling_values is None:
        X /= scaling_values[0]
        X_test /= scaling_values[0]
        y /= scaling_values[1]

    model = HistGradientBoostingRegressor(
        learning_rate=0.05,
        max_depth=6,
        max_bins=255,
        early_stopping=True,
        random_state=42
    )
    model.fit(X, y)
    y_pred = model.predict(X_test) * scaling_values[1]

    return _eval(y_pred, y_test, title)


def mlpreg(X, y, X_test, y_test, scaling_values=None, title=None):

    if not scaling_values is None:
        X /= scaling_values[0]
        X_test /= scaling_values[0]
        y /= scaling_values[1]

    model = Pipeline([
        ("scaler", StandardScaler()),
        ("mlp", MLPRegressor(
            hidden_layer_sizes=(64, 64),
            activation="relu",
            learning_rate_init=1e-3,
            alpha=1e-4,
            max_iter=1000,
            early_stopping=True,
            random_state=42
        ))
    ])
    model.fit(X, y)
    y_pred = model.predict(X_test) * scaling_values[1]

    return _eval(y_pred, y_test, title)


def rfreg(X, y, X_test, y_test, scaling_values=None, title=None):

    if not scaling_values is None:
        X /= scaling_values[0]
        X_test /= scaling_values[0]
        y /= scaling_values[1]

    # MODEL FIT (TRAINING SET)
    model = RandomForestRegressor(
        n_estimators=100,
        random_state=42,
        n_jobs=-1
    )
    model.fit(X, y)
    y_pred = model.predict(X_test) * scaling_values[1]

    return _eval(y_pred, y_test, title)


def percmodel(X, y, X_test, y_test, scaling_values=None, title=None):

    # Collapse features into total power
    X_sum = X.sum(axis=1).values.reshape(-1, 1)
    X_test_sum = X_test.sum(axis=1).values.reshape(-1, 1)

    # Fit alpha: least squares solution for y = alpha * sum(X)
    alpha = np.sum(X_sum.flatten() * y) / np.sum(X_sum.flatten()**2)

    # PRINT MODEL COEFFICIENTS
    if title:
        print(title)
    print(f"Alpha (scaling factor): {alpha:.8f}")

    # VALIDATION (TEST SET)
    y_pred = X_test_sum.flatten() * alpha

    return _eval(y_pred, y_test, None)


def linreg(X, y, X_test, y_test, scaling_values=None, title=None):

    # MODEL FIT (TRAINING SET)
    model = LinearRegression()
    model.fit(X, y)
    coeffs = dict(zip(X.columns, model.coef_))
    intercept = model.intercept_

    # PRINT MODEL COEFFICIENTS
    if title:
        print(title)
    print(f"Intercept (b): {intercept:.4f}")
    print("Coefficients (m_i):")
    for turbine, coef in coeffs.items():
        print(f"  {turbine}: {coef:.4f}")

    # VALIDATION (TEST SET)
    y_pred = model.predict(X_test)

    return _eval(y_pred, y_test, None)

def plot_columns(df, cols_solid=None, cols_dashed=None, cols_dotdashed=None, rowlim=[0, -1]):

    plt.figure(figsize=(12, 8))
    df = df.iloc[rowlim[0]:rowlim[1]]
    colors = ["green", "blue", "red", "orange", "purple", "brown"]
    all_cols = (cols_solid or []) + (cols_dashed or []) + (cols_dotdashed or [])
    color_map = {col: colors[i % len(colors)] for i, col in enumerate(all_cols)}

    if cols_solid is not None:
        for i, col in enumerate(cols_solid):
            plt.plot(df.index, df[col], '-',  color=color_map[col], label=col)
    if cols_dashed is not None:
        for i, col in enumerate(cols_dashed):
            plt.plot(df.index, df[col], '--', color=color_map[col], label=col)
    if cols_dotdashed is not None:
        for i, col in enumerate(cols_dotdashed):
            plt.plot(df.index, df[col], '.-', color=color_map[col], label=col)
    plt.legend()
    plt.xlabel("Index")
    plt.ylabel("Value")
    plt.tight_layout()
    plt.show()


if __name__ == '__main__':

    dataset = "data/windfarm_scada_15min_2025.parquet"
    turbineIds = [1, 2, 3, 4]
    meterIds = [111, 222, 333]
    filter_data = True
    filter_threshold = 0.5  # 0.1
    plot_verbose = False
    maxpower = 10000

    # LOAD IN
    data = pd.read_parquet(dataset)

    # TIME FORMAT
    data["timestamp"] = pd.to_datetime(data["timestamp"], format="%Y-%m-%d %H:%M:%S%z")

    # ADD MEAN COLS
    ws_cols = [col for col in list(data.columns) if col.endswith('Wind speed')]
    at_cols = [col for col in list(data.columns) if col.endswith('Ambient temperature')]
    data['ws_MEAN'] = data[ws_cols].mean(axis=1)
    data['temp_MEAN'] = data[at_cols].mean(axis=1)

    # DROP WHAT ISN'T NEEDED
    data = data[data["timestamp"] >= '2024-02-01']
    data = data.dropna(subset=["meter_111_Grid Meter Energy Export"])
    data = data.dropna(subset=["meter_222_Grid Meter Energy Export"])
    data = data.dropna(subset=["meter_333_Grid Meter Energy Export"])
    keep_cols = [f"meter_{i}_Grid Meter Energy Export" for i in meterIds]
    keep_cols.extend([f"turbine_{i}_Power" for i in turbineIds])
    keep_cols.append("timestamp")
    keep_cols.append("ws_MEAN")
    keep_cols.append("temp_MEAN")
    drop_cols = [col for col in data.columns if col not in keep_cols]
    data.drop(columns=drop_cols, inplace=True)

    # ADD SUMMARY COLS
    X1_turbineIds = [1, 2]
    X2_turbineIds = [3, 4]
    X3_turbineIds = [5, 6]
    X1 = [f"turbine_{i}_Power" for i in X1_turbineIds]
    X2 = [f"turbine_{i}_Power" for i in X2_turbineIds]
    X3 = [f"turbine_{i}_Power" for i in X3_turbineIds]
    data["X1"] = data[X1].sum(axis=1)
    data["X2"] = data[X2].sum(axis=1)
    data["X3"] = data[X3].sum(axis=1)   
    data["X1_meter"] = data["meter_111_Grid Meter Energy Export"]*4
    data["X2_meter"] = data["meter_222_Grid Meter Energy Export"]*4
    data["X3_meter"] = data["meter_333_Grid Meter Energy Export"]*4

    data.drop(columns=[f"meter_{i}_Grid Meter Energy Export" for i in meterIds], inplace=True)
    data = data.dropna(subset=[f"turbine_{i}_Power" for i in turbineIds])
    data = data.dropna(subset=[f"K{i+1}_meter" for i in range(3)])

    # CALCULATE LOSSES / LOSS FRACTIONS
    data["X1_loss"] = data["X1"] - data["X1_meter"]
    data["X2_loss"] = data["X2"] - data["X2_meter"]
    data["X3_loss"] = data["X3"] - data["X3_meter"]
    data["X1_loss_fraction"] = data["X1_loss"] / data["X1"]
    data["X2_loss_fraction"] = data["X2_loss"] / data["X2"]
    data["X3_loss_fraction"] = data["X3_loss"] / data["X3"]
    data["X1_loss_ratio"] = data["X1_meter"] / data["X1"]
    data["X2_loss_ratio"] = data["X2_meter"] / data["X2"]
    data["X3_loss_ratio"] = data["X3_meter"] / data["X3"]

    # FILTER OUTLIERS
    # (this means assuming these outliers are measurement errors and not the result of a clean measurement)
    if filter_data:
        data = data[data["X1_loss_ratio"] <= 1+filter_threshold]
        data = data[data["X2_loss_ratio"] <= 1+filter_threshold]
        data = data[data["X3_loss_ratio"] <= 1+filter_threshold]
        data = data[data["X1_loss_ratio"] >= 1-filter_threshold]
        data = data[data["X2_loss_ratio"] >= 1-filter_threshold]
        data = data[data["X3_loss_ratio"] >= 1-filter_threshold]

    # SHOW LOSS RATIOS
    if plot_verbose:
        datalist = list([data["X1_loss_ratio"], data["X2_loss_ratio"], data["X3_loss_ratio"]])
        scatterthat(datalist, data['timestamp'], color=['red', 'blue', 'black'], xlabel="Date", ylabel="loss ratio",
                    alpha=0.03, s=1, ylim=[0, 1.5])

    # --- TRAIN / TEST SPLIT -------------------------------------------------------------------------------------------

    # Features (all turbines)
    data_train, data_test = train_test_split(data, test_size=0.1, random_state=42)

    # --- STEP 1: PLOT LOSS FRACTIONS ----------------------------------------------------------------------------------

    if plot_verbose:
        plot_columns(data_train, cols_solid=["X1_loss_ratio", "X2_loss_ratio", "X3_loss_ratio"])

    # --- STEP 2: CALCULATE MEAN / STD ---------------------------------------------------------------------------------

    X1_fraction_loss_mean = data_train["X1_loss_fraction"].mean()
    X1_fraction_loss_std = data_train["X1_loss_fraction"].std()
    X2_fraction_loss_mean = data_train["X2_loss_fraction"].mean()
    X2_fraction_loss_std = data_train["X2_loss_fraction"].std()
    X3_fraction_loss_mean = data_train["X3_loss_fraction"].mean()
    X3_fraction_loss_std = data_train["X3_loss_fraction"].std()

    print()
    print(f"X1: mean losses {X1_fraction_loss_mean*100:.2f}% ± {X1_fraction_loss_std*100:.2f}%")
    print(f"X2: mean losses {X2_fraction_loss_mean*100:.2f}% ± {X2_fraction_loss_std*100:.2f}%")
    print(f"X3: mean losses {X3_fraction_loss_mean*100:.2f}% ± {X3_fraction_loss_std*100:.2f}%")

    if plot_verbose:
        plot_columns(data_train,
                     cols_solid=["X1", "X2", "X3"],
                     cols_dashed=["X1_meter", "X2_meter", "X3_meter"],
                     rowlim=[500, 1000])

    # --- STEP 3, MODEL COMPARISON -------------------------------------------------------------------------------------

    print()
    print(f"data_train.shape after pre-processing: {data_train.shape}")

    print(*list(data_train.columns), sep='\n')

    # pre-processing
    ws_MEAN_norm = (np.mean(data_train['ws_MEAN']), np.std(data_train['ws_MEAN']))
    temp_MEAN_norm = (np.mean(data_train['temp_MEAN']), np.std(data_train['temp_MEAN']))
    data_train['ws_MEAN'] = (data_train['ws_MEAN'] - ws_MEAN_norm[0]) / ws_MEAN_norm[1]
    data_test['ws_MEAN'] = (data_test['ws_MEAN'] - ws_MEAN_norm[0]) / ws_MEAN_norm[1]
    data_train['temp_MEAN'] = (data_train['temp_MEAN'] - temp_MEAN_norm[0]) / temp_MEAN_norm[1]
    data_test['temp_MEAN'] = (data_test['temp_MEAN'] - temp_MEAN_norm[0]) / temp_MEAN_norm[1]

    # X1
    print("\n" + "#"*80 + "\n" + "#"*38 + " X1 " + "#"*38 + "\n" + "#"*80)
    scaling_values = [maxpower/2, maxpower * 5/2]
    X = data_train[[f"turbine_{i}_Power" for i in X1_turbineIds]]
    y = data_train["X1_meter"]
    X_test = data_test[[f"turbine_{i}_Power" for i in X1_turbineIds]]
    y_test = data_test["X1_meter"]
    title = "\n========= METER X1: PERCENTAGE MODEL =========\n"
    percmodel(X.copy(), y.copy(), X_test.copy(), y_test.copy(), scaling_values, title)
    title = "\n========= METER X1: LINEAR REGRESSION =========\n"
    linreg(X.copy(), y.copy(), X_test.copy(), y_test.copy(), scaling_values, title)
    title = "\n========= METER X1: RANDOM FOREST =========\n"
    rfreg(X.copy(), y.copy(), X_test.copy(), y_test.copy(), scaling_values, title)
    title = "\n========= METER X1: RIDGE REGRESSION =========\n"
    ridgereg(X.copy(), y.copy(), X_test.copy(), y_test.copy(), scaling_values, title)
    title = "\n========= METER X1: BOOSTING =========\n"
    hgbreg(X.copy(), y.copy(), X_test.copy(), y_test.copy(), scaling_values, title)
    title = "\n========= METER X1: MLP =========\n"
    mlpreg(X.copy(), y.copy(), X_test.copy(), y_test.copy(), scaling_values, title)

    # X2
    print("\n" + "#"*80 + "\n" + "#"*38 + " X2 " + "#"*38 + "\n" + "#"*80)
    scaling_values = [maxpower/2, maxpower * 5/2]
    X = data_train[[f"turbine_{i}_Power" for i in X2_turbineIds]]
    y = data_train["X2_meter"]
    X_test = data_test[[f"turbine_{i}_Power" for i in X2_turbineIds]]
    y_test = data_test["X2_meter"]
    title = "\n========= METER X2: PERCENTAGE MODEL =========\n"
    percmodel(X.copy(), y.copy(), X_test.copy(), y_test.copy(), scaling_values, title)
    title = "\n========= METER X2: LINEAR REGRESSION =========\n"
    linreg(X.copy(), y.copy(), X_test.copy(), y_test.copy(), scaling_values, title)
    title = "\n========= METER X2: RANDOM FOREST =========\n"
    rfreg(X.copy(), y.copy(), X_test.copy(), y_test.copy(), scaling_values, title)
    title = "\n========= METER X2: RIDGE REGRESSION =========\n"
    ridgereg(X.copy(), y.copy(), X_test.copy(), y_test.copy(), scaling_values, title)
    title = "\n========= METER X2: BOOSTING =========\n"
    hgbreg(X.copy(), y.copy(), X_test.copy(), y_test.copy(), scaling_values, title)
    title = "\n========= METER X2: MLP =========\n"
    mlpreg(X.copy(), y.copy(), X_test.copy(), y_test.copy(), scaling_values, title)

    # X3
    print("\n" + "#"*80 + "\n" + "#"*38 + " X3 " + "#"*38 + "\n" + "#"*80)
    scaling_values = [maxpower/2, maxpower * 6/2]
    X = data_train[[f"turbine_{i}_Power" for i in X3_turbineIds]]
    y = data_train["X3_meter"]
    X_test = data_test[[f"turbine_{i}_Power" for i in X3_turbineIds]]
    y_test = data_test["X3_meter"]
    title = "\n========= METER X3: PERCENTAGE MODEL =========\n"
    percmodel(X.copy(), y.copy(), X_test.copy(), y_test.copy(), scaling_values, title)
    title = "\n========= METER X3: LINEAR REGRESSION =========\n"
    linreg(X.copy(), y.copy(), X_test.copy(), y_test.copy(), scaling_values, title)
    title = "\n========= METER X3: RANDOM FOREST =========\n"
    rfreg(X.copy(), y.copy(), X_test.copy(), y_test.copy(), scaling_values, title)
    title = "\n========= METER X3: RIDGE REGRESSION =========\n"
    ridgereg(X.copy(), y.copy(), X_test.copy(), y_test.copy(), scaling_values, title)
    title = "\n========= METER X3: BOOSTING =========\n"
    hgbreg(X.copy(), y.copy(), X_test.copy(), y_test.copy(), scaling_values, title)
    title = "\n========= METER X3: MLP =========\n"
    mlpreg(X.copy(), y.copy(), X_test.copy(), y_test.copy(), scaling_values, title)