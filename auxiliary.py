import torch
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


def plot_preds_targets(preds, df, out_cols, keyword=None, max_cols=8, savepath=None):
    """Plot target columns vs. predictions with proper alignment and one subplot per column.

    - Accepts `preds` as a NumPy array or torch.Tensor of shape (N, C).
    - Uses df[out_cols] for ground truth; trims/aligns lengths if needed.
    - Optional `keyword` filters the output columns to those containing the substring.
    - Plots up to `max_cols` columns for readability, prioritising AVG + wind-speed columns.
    """
    # Convert predictions to numpy
    if isinstance(preds, torch.Tensor):
        preds_np = preds.detach().cpu().numpy()
    else:
        preds_np = np.asarray(preds)

    # Apply keyword filter, if any
    if keyword is not None:
        out_cols = [c for c in out_cols if keyword in c]

    # Ground truth slice
    df_out = df[out_cols].copy()

    # Align lengths and columns defensively
    n = min(len(df_out), preds_np.shape[0])
    c = min(df_out.shape[1], preds_np.shape[1])
    if n == 0 or c == 0:
        print("plot_predictions: nothing to plot (empty inputs).")
        return
    df_out = df_out.iloc[:n, :c]
    preds_np = preds_np[:n, :c]

    # Build a DataFrame for preds to share index/columns
    preds_df = pd.DataFrame(preds_np, index=df_out.index, columns=df_out.columns)

    # Pick columns to plot (cap for readability)
    cols = list(df_out.columns)
    if len(cols) > max_cols:
        priority = [c for c in cols if 'AVG' in c]
        priority += [c for c in cols if 'Wind speed' in c]
        priority += cols  # fallback to preserve order
        picked, seen = [], set()
        for c in priority:
            if c not in seen:
                picked.append(c)
                seen.add(c)
            if len(picked) >= max_cols:
                break
        cols = picked

    if len(cols) == 0:
        print("plot_predictions: no columns selected after filtering.")
        return

    # Basic debug
    print(f"preds shape: {preds_np.shape}")
    print(f"df_out shape: {df_out.shape}")
    print(f"plotting columns (subplots): {cols}")

    # Create subplots in two columns
    n_plots = len(cols)
    ncols = 2
    nrows = (n_plots + ncols - 1) // ncols
    fig, axes = plt.subplots(nrows, ncols, figsize=(14, max(2.4 * nrows, 5)), sharex=True)

    # Normalize axes to a flat list
    if nrows == 1 and ncols == 1:
        axes = np.array([[axes]])
    elif nrows == 1:
        axes = np.array([axes])  # shape (1, ncols)
    elif ncols == 1:
        axes = axes.reshape(nrows, 1)

    axes_flat = axes.ravel()

    x = df_out.index
    for i, col in enumerate(cols):
        ax = axes_flat[i]
        ax.plot(x, df_out[col], linewidth=1, alpha=0.85, label=f"true {col}")
        ax.plot(x, preds_df[col], linewidth=1, alpha=0.85, linestyle='--', label=f"pred {col}")
        ax.set_ylabel("scaled units")
        ax.set_title(col)
        ax.legend(loc='upper right', fontsize=8)

    # Hide any unused axes
    for j in range(n_plots, len(axes_flat)):
        axes_flat[j].set_visible(False)

    # Shared labels and layout
    fig.suptitle("Predictions vs. Targets", y=0.995)
    fig.supxlabel("sample")
    fig.tight_layout()
    if savepath is None:
        plt.show()
    else:
        plt.savefig(savepath, dpi=300)
    plt.close(fig)


def deg2sincos(wd):
    return np.sin(np.deg2rad(wd)), np.cos(np.deg2rad(wd))


def preprocess_data(df,
                    scaling_factors=None,
                    cols_sincos1=[],
                    cols_sincos360=[],
                    cols_divmax=[],
                    cols_onehot=[[]],
                    onehot_categories=[[]],
                    onehot_replacenan=[]):

    assert len(cols_onehot) == len(onehot_categories), 'each set of onehot columns needs a matching set of categories to represent.'
    assert len(cols_onehot) == len(onehot_replacenan), 'each set of onehot columns needs a matching replacenan index (default: 0).'

    df_proc = df.copy()

    # differentiation between train and test set: train set gives rise to scaling factors, test set uses them.
    if scaling_factors is None:
        compute_scaling = True
        scaling_factors = {}
    else:
        compute_scaling = False

    # SCALING FOR POWER COLUMNS
    # For turbine power columns (ie cols ending on "Power") use same scaling factor across all
    power_cols = [col for col in cols_divmax if col.endswith("Power")]
    if compute_scaling and power_cols:
        global_power_max = df_proc[power_cols].abs().max().max()
        for col in power_cols:
            scaling_factors[col] = global_power_max
    # For turbine power columns (ie cols ending on "Power") use same scaling factor across all
    ws_cols = [col for col in cols_divmax if col.endswith("Wind speed")]
    if compute_scaling and ws_cols:
        global_ws_max = df_proc[ws_cols].abs().max().max()
        for col in ws_cols:
            scaling_factors[col] = global_ws_max

    # SCALING FOR ALL OTHER COLUMNS
    new_cols = {}
    for col in list(df_proc.columns):
        # columns where 1 and 0 are the same (e.g. year progress)
        if col in cols_sincos1:
            sin_vals = np.sin(2 * np.pi * df_proc[col])
            cos_vals = np.cos(2 * np.pi * df_proc[col])
            new_cols[col + "_sin"] = sin_vals
            new_cols[col + "_cos"] = cos_vals
            df_proc.drop(columns=col, inplace=True)
        # columns where 0 and 360 are the same (e.g., wind direction)
        elif col in cols_sincos360:
            sin_vals, cos_vals = deg2sincos(df_proc[col])
            new_cols[col + "_sin"] = sin_vals
            new_cols[col + "_cos"] = cos_vals
            df_proc.drop(columns=col, inplace=True)
        # default scaling: division by greatest value in column
        elif col in cols_divmax:
            # if this is the training set (ie compute_scaling is True) and the column is not yet listed in scaling_factors
            if compute_scaling and col not in scaling_factors:
                max_val = df_proc[col].abs().max()
                scaling_factors[col] = max_val
            scaling_factor = scaling_factors.get(col, 1)
            if scaling_factor == 0:  # avoid division by 0
                scaling_factor = 1
            df_proc[col] = df_proc[col] / scaling_factor

    # ONE-HOT ENCODING
    for idx, cols in enumerate(cols_onehot):
        cols = cols_onehot[idx]
        categories = onehot_categories[idx]
        for col in cols:
            df_proc[col] = df_proc[col].fillna(onehot_replacenan[idx])  # Replace nan
            df_proc[col] = pd.Categorical(df_proc[col], categories=categories)
            dummies = pd.get_dummies(df_proc[col], prefix=col).astype(int) # Create one-hot encoding
            df_proc = pd.concat([df_proc, dummies], axis=1)
            # df_proc.drop(columns=[col], inplace=True) # Option: Drop the original column

    df_proc = pd.concat([df_proc, pd.DataFrame(new_cols, index=df_proc.index)], axis=1)

    return df_proc, scaling_factors
