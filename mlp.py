import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sympy.matrices.expressions.kronecker import validate

import utils


def learning_curves(train_loss, val_loss, model_name, fname):
    # Convert loss lists to numpy arrays and define epoch indices
    train_loss = np.array(train_loss)
    epochs_train = np.arange(len(train_loss))
    if len(val_loss) > 0:
        val_loss = np.array(val_loss)
        epochs_val = np.arange(len(val_loss))

    # Create plots using epoch numbers as x-axis
    fig, axs = plt.subplots(1, 1, figsize=(8, 8))
    axs.plot(epochs_train, train_loss, label='train loss')
    if len(val_loss) > 0:
        axs.plot(epochs_val, val_loss, label='val loss')
    axs.grid()
    axs.legend()
    axs.set_title(model_name)
    axs.set_ylabel('loss')
    axs.set_xlabel('Epoch')
    plt.tight_layout()
    utils.make_sure_dir_exists(fname)
    plt.savefig(fname, dpi=300)
    print(f"figure saved: {fname}")
    plt.close()

    # Save the loss histories so they can be loaded when training is resumed
    loss_file = fname.replace('.png', '.npz')
    np.savez(loss_file, train_loss=train_loss, val_loss=val_loss)

    # Save loss histories to CSV for human readability
    csv_file = fname.replace('.png', '.csv')
    epochs = np.arange(1, len(train_loss) + 1)
    if len(val_loss) > 0:
        df = pd.DataFrame({'epoch': epochs, 'train_loss': train_loss, 'val_loss': val_loss})
    else:
        df = pd.DataFrame({'epoch': epochs, 'train_loss': train_loss})
    df.to_csv(csv_file, index=False)


def create_masked_dataset(df, input_cols, output_cols, n_turbines=16):
    """
    Returns X, y, mask as tensors:
      X: features
      y: power targets (shape: [n_samples, n_turbines])
      mask: 1/0 for each [row, turbine], shape: [n_samples, n_turbines]
            1 = valid entry (op_state==3 and curtail==0), 0 = ignore
    """
    X = df[input_cols].values
    y = df[output_cols].values  # e.g. [Power_000 ... Power_015]
    n_samples = len(df)

    # Build a mask of shape (n_samples, n_turbines)
    mask = torch.zeros((n_samples, n_turbines), dtype=torch.float32)
    for i in range(n_turbines):
        op_state_col = f"Operating state_{i:03d}"
        curtail_col = f"Curtailment mode_{i:03d}"
        # True (1.0) only where operating state == 3 AND curtailment == 0
        valid = (df[op_state_col] == 3) & (df[curtail_col] == 0)
        mask[:, i] = torch.tensor(valid.values, dtype=torch.float32)

    # Convert to tensors
    X_tensor = torch.tensor(X, dtype=torch.float32)
    y_tensor = torch.tensor(y, dtype=torch.float32)

    return X_tensor, y_tensor, mask


def masked_mse_loss(preds, targets, mask):
    """
    preds, targets, mask all shape = [batch_size, n_outputs].
    Returns mean MSE over all unmasked entries.
    mask should be 1.0 for valid entries, 0.0 for entries to ignore.
    """
    diff_sq = (preds - targets) ** 2
    diff_sq_masked = diff_sq * mask  # zero out ignored entries
    mse = diff_sq_masked.sum() / (mask.sum() + 1e-8)
    return mse


def pinball_loss(pred, true, quantiles, n_turbines=16):
    # pred, true shape = [batch_size, n_turbines * n_quantiles]
    total_loss = 0
    offset = 0
    for q in quantiles:
        # slice out this quantile's piece, e.g. columns offset : offset + n_turbines
        pred_q = pred[:, offset: offset + n_turbines]
        true_q = true[:, offset: offset + n_turbines]  # or the same columns if ground truth is repeated
        error = true_q - pred_q
        # pinball: (error * (q - (error < 0).float()))
        loss_q = torch.maximum(q * error, (q - 1) * error).mean()
        total_loss += loss_q
        offset += n_turbines
    return total_loss / len(quantiles)


class MLP(nn.Module):
    def __init__(self, input_dim, output_dim, hidden_dims=[64, 32], norm_type=None, residual=False, dropout=False):
        super(MLP, self).__init__()
        self.residual = residual
        self.blocks = nn.ModuleList()
        prev_dim = input_dim
        for h in hidden_dims:
            block = nn.Sequential(
                nn.Linear(prev_dim, h),
                nn.BatchNorm1d(h) if norm_type == 'batch' else (
                    nn.LayerNorm(h) if norm_type == 'layer' else nn.Identity()),
                nn.ReLU(),
                nn.Dropout(0.5) if dropout else nn.Identity()
            )
            self.blocks.append(block)
            prev_dim = h
        self.final = nn.Linear(prev_dim, output_dim)

    def forward(self, x):
        for block in self.blocks:
            out = block(x)
            if self.residual and out.shape == x.shape:
                # add residual connection if dimensions match
                x = x + out
            else:
                x = out
        x = self.final(x)
        return x


class MLPModel:
    def __init__(self,
                 input_cols,
                 output_cols,
                 hidden_dims=[64, 32],
                 lr=0.0001,
                 epochs=10,
                 batch_size=64,
                 residual=False,
                 dropout=False,
                 model_name='MLP',
                 model_dir='OUTPUT/models',
                 model_checkpoints='OUTPUT/checkpoints',
                 norm_type=None,
                 compute_quantiles=False,
                 quantiles=[],
                 post_hoc_early_stopping=True,
                 save_learning_curves=True,
                 ensemble_n=1,
                 use_masking=False):
        self.post_hoc_early_stopping = post_hoc_early_stopping
        self.save_learning_curves = save_learning_curves
        self.hidden_dims = hidden_dims
        self.compute_quantiles = compute_quantiles
        self.quantiles = quantiles
        self.norm_type = norm_type
        self.model_checkpoints = model_checkpoints
        self.model_dir = model_dir
        self.model_name = model_name
        self.input_cols = input_cols
        self.output_cols = output_cols
        self.epochs = epochs
        self.batch_size = batch_size
        self.lr = lr
        self.residual = residual
        self.dropout = dropout
        self.ensemble_n = ensemble_n
        self.use_masking = use_masking
        self.device = 'cpu'
        if torch.backends.mps.is_available():
            self.device = torch.device("mps")
        elif torch.cuda.is_available():
            self.device = torch.device("cuda")
        print(f"device: {self.device}")
        input_dim = len(input_cols)
        output_dim = len(output_cols)

        # Create ensemble of MLPs with different initial conditions
        self.models = nn.ModuleList([
            MLP(input_dim, output_dim, hidden_dims, norm_type=norm_type, residual=self.residual,
                dropout=self.dropout)
            for _ in range(self.ensemble_n)
        ]).to(self.device)

        # Keep self.model for backward compatibility (points to first model)
        self.model = self.models[0]

        self.print_settings()

    def print_settings(self):
        print(f'\nMLP initialized with the following settings:')
        print(f"\tModel name: {self.model_name}")
        print(f"\tEnsemble size: {self.ensemble_n}")
        print(f"\tInput columns: {self.input_cols}")
        print(f"\tOutput columns: {self.output_cols}")
        print(f"\tHidden dims: {self.hidden_dims}")
        print(f"\tLearning rate: {self.lr}")
        print(f"\tNormalization type: {self.norm_type}")
        print(f"\tResidual connections: {self.residual}")
        print(f"\tDropout: {self.dropout}")
        print(f"\tBatch size: {self.batch_size}")
        print(f"\tEpochs: {self.epochs}")
        print(f"\tCompute quantiles: {self.compute_quantiles}")
        print(f"\tQuantiles: {self.quantiles}")
        print(f"\tUse masking: {self.use_masking}")
        print()

    def _create_mask_from_targets(self, targets):
        """
        Create a mask based on NaN values in targets.
        Returns a tensor with 1.0 for valid (non-NaN) values and 0.0 for NaN values.
        """
        return (~torch.isnan(targets)).float()

    def train(self, df_train, df_val=None):
        # Train each model in the ensemble sequentially
        for model_idx in range(self.ensemble_n):
            print(f"\n{'=' * 50}")
            print(f"Training ensemble member {model_idx + 1}/{self.ensemble_n}")
            print(f"{'=' * 50}")
            self._train_single_model(df_train, df_val, model_idx)

    def _train_single_model(self, df_train, df_val, model_idx):
        """Train a single model in the ensemble."""
        model = self.models[model_idx]

        # PREPARATIONS
        X = torch.tensor(df_train[self.input_cols].values, dtype=torch.float32)
        y = torch.tensor(df_train[self.output_cols].values, dtype=torch.float32)

        # print("\n"*10)  # DEBUG
        # print(f"NaN count in X: {torch.isnan(X).sum().item()}")  # DEBUG
        # print("\n"*10)  # DEBUG

        if self.use_masking:
            # Create mask for valid targets (non-NaN values)
            mask = self._create_mask_from_targets(y)
            # Replace NaN with 0 in targets (won't affect loss due to mask)
            y = torch.nan_to_num(y, nan=0.0)
            dataset = torch.utils.data.TensorDataset(X, y, mask)
        else:
            dataset = torch.utils.data.TensorDataset(X, y)

        dataloader = torch.utils.data.DataLoader(dataset, batch_size=self.batch_size, shuffle=True, drop_last=False)
        optimizer = optim.Adam(model.parameters(), lr=self.lr)

        if self.compute_quantiles:
            criterion = lambda preds, targets: pinball_loss(preds, targets, self.quantiles, n_turbines=16)
        else:
            if self.use_masking:
                criterion = masked_mse_loss
            else:
                criterion = nn.MSELoss()

        train_loss_store = []
        val_loss_store = []
        val_loss_train_store = []
        min_val_loss_epoch = 0
        min_val_loss = np.inf
        model.train()

        # TRAINING LOOP
        for epoch in range(self.epochs):
            epoch_loss = 0.0
            counter = 0
            loss_sum = 0.0

            for batch_data in dataloader:
                if self.use_masking:
                    batch_X, batch_y, batch_mask = batch_data
                    batch_X = batch_X.to(self.device)
                    batch_y = batch_y.to(self.device)
                    batch_mask = batch_mask.to(self.device)
                else:
                    batch_X, batch_y = batch_data
                    batch_X = batch_X.to(self.device)
                    batch_y = batch_y.to(self.device)

                optimizer.zero_grad()
                preds = model(batch_X)

                if self.use_masking:
                    loss = criterion(preds, batch_y, batch_mask)
                else:
                    loss = criterion(preds, batch_y)

                loss.backward()
                optimizer.step()
                epoch_loss += loss.item() * batch_X.size(0)
                loss_sum += loss.item()
                counter += 1

            epoch_loss /= len(dataset)
            train_loss_store.append(epoch_loss)

            if df_val is not None and len(df_val) > 0:
                val_loss, _ = self._validate_single_model(df_val, model_idx)
                val_loss_store.append(val_loss)
                if val_loss < min_val_loss:
                    min_val_loss = val_loss
                    min_val_loss_epoch = epoch
                    if self.post_hoc_early_stopping:
                        self._save_single_model(
                            f'OUTPUT/{self.model_name}/checkpoints/chkpt_{self.model_name}_m{model_idx}_e{epoch}.pt',
                            model_idx
                        )
                val_loss_train, _ = self._validate_single_model(df_train, model_idx)
                val_loss_train_store.append(val_loss_train)
                print(
                    f"Epoch {epoch + 1}/{self.epochs} | Val Set Loss: {val_loss:.4f} | Train Set Loss: {val_loss_train:.4f}")
            else:
                print(
                    f"Epoch {epoch + 1}/{self.epochs} Loss: {epoch_loss:.4f}")

        # LEARNING CURVES PLOT
        if self.save_learning_curves:
            learning_curves(train_loss_store,
                            val_loss_store,
                            model_name=f"{self.model_name}_m{model_idx}",
                            fname=f"OUTPUT/{self.model_name}/visualizations/LC_{self.model_name}_m{model_idx}.png")

        # RELOAD BEST MODEL
        if self.post_hoc_early_stopping:
            self._update_single_model_parameters(
                f'OUTPUT/{self.model_name}/checkpoints/chkpt_{self.model_name}_m{model_idx}_e{min_val_loss_epoch}.pt',
                model_idx,
                device=self.device
            )
            print(
                f'best model reloaded: OUTPUT/{self.model_name}/checkpoints/chkpt_{self.model_name}_m{model_idx}_e{min_val_loss_epoch}.pt (val loss: {min_val_loss})')

    def _validate_single_model(self, df_val, model_idx, verbose=False):
        """Validate a single model in the ensemble."""
        model = self.models[model_idx]
        model.eval()
        X = torch.tensor(df_val[self.input_cols].values, dtype=torch.float32).to(self.device)
        y_true = df_val[self.output_cols].values

        with torch.no_grad():
            y_pred = model(X).cpu().numpy()

        if self.use_masking:
            # Create mask for valid targets (non-NaN values)
            valid_mask = ~np.isnan(y_true)
            # Only compute MSE on valid (non-NaN) values
            if valid_mask.sum() > 0:
                mse = ((y_pred[valid_mask] - y_true[valid_mask]) ** 2).mean()
            else:
                mse = 0.0
        else:
            mse = ((y_pred - y_true) ** 2).mean()

        if verbose:
            print(f"Validation MSE (model {model_idx}): {mse}")
        return mse, y_pred

    def validate(self, df_val, verbose=False):
        """Validate the ensemble by averaging predictions from all models."""
        # Set all models to eval mode
        for model in self.models:
            model.eval()

        X = torch.tensor(df_val[self.input_cols].values, dtype=torch.float32).to(self.device)
        y_true = df_val[self.output_cols].values

        # Collect predictions from all models
        all_preds = []
        with torch.no_grad():
            for model in self.models:
                y_pred = model(X).cpu().numpy()
                all_preds.append(y_pred)

        # Average predictions across ensemble
        y_pred_avg = np.mean(all_preds, axis=0)

        if self.use_masking:
            # Create mask for valid targets (non-NaN values)
            valid_mask = ~np.isnan(y_true)
            # Only compute MSE on valid (non-NaN) values
            if valid_mask.sum() > 0:
                mse = ((y_pred_avg[valid_mask] - y_true[valid_mask]) ** 2).mean()
            else:
                mse = 0.0
        else:
            mse = ((y_pred_avg - y_true) ** 2).mean()

        if verbose:
            print(f"Validation MSE (ensemble of {self.ensemble_n}): {mse}")
        return mse, y_pred_avg

    def predict(self, df):
        """Run inference on all ensemble members and average the output."""
        # Set all models to eval mode
        for model in self.models:
            model.eval()

        X = torch.tensor(df[self.input_cols].values, dtype=torch.float32).to(self.device)

        # Collect predictions from all models
        all_preds = []
        with torch.no_grad():
            for model in self.models:
                y_pred = model(X).cpu().numpy()
                all_preds.append(y_pred)

        # Average predictions across ensemble
        y_pred_avg = np.mean(all_preds, axis=0)
        return y_pred_avg

    def _save_single_model(self, filename, model_idx):
        """Save a single model from the ensemble."""
        utils.make_sure_dir_exists(filename)
        torch.save({
            "model_state_dict": self.models[model_idx].state_dict(),
            "model_idx": model_idx,
            "input_cols": self.input_cols,
            "output_cols": self.output_cols,
            "epochs": self.epochs,
            "batch_size": self.batch_size,
            "lr": self.lr,
            "hidden_dims": self.hidden_dims,
            "norm_type": self.norm_type,
            "residual": self.residual,
            "dropout": self.dropout,
            "ensemble_n": self.ensemble_n,
            "use_masking": self.use_masking
        }, filename)

    def save(self, filename):
        """Save the entire ensemble."""
        utils.make_sure_dir_exists(filename)
        # Collect state dicts for all models
        model_state_dicts = [model.state_dict() for model in self.models]
        torch.save({
            "model_state_dicts": model_state_dicts,
            "input_cols": self.input_cols,
            "output_cols": self.output_cols,
            "epochs": self.epochs,
            "batch_size": self.batch_size,
            "lr": self.lr,
            "hidden_dims": self.hidden_dims,
            "norm_type": self.norm_type,
            "residual": self.residual,
            "dropout": self.dropout,
            "ensemble_n": self.ensemble_n,
            "use_masking": self.use_masking
        }, filename)

    @classmethod
    def load(cls, filename, device=None):
        """Load an entire ensemble."""
        checkpoint = torch.load(filename, map_location=device, weights_only=False)
        input_cols = checkpoint["input_cols"]
        output_cols = checkpoint["output_cols"]
        hidden_dims = checkpoint["hidden_dims"]
        norm_type = checkpoint["norm_type"]
        residual = checkpoint["residual"]
        dropout = checkpoint["dropout"]
        ensemble_n = checkpoint.get("ensemble_n", 1)
        use_masking = checkpoint.get("use_masking", False)

        model = cls(input_cols, output_cols, hidden_dims=hidden_dims, lr=checkpoint["lr"],
                    epochs=checkpoint["epochs"], batch_size=checkpoint["batch_size"],
                    norm_type=norm_type, residual=residual, dropout=dropout,
                    ensemble_n=ensemble_n, use_masking=use_masking)

        # Load state dicts for all models
        if "model_state_dicts" in checkpoint:
            # New format: ensemble saved together
            for i, state_dict in enumerate(checkpoint["model_state_dicts"]):
                model.models[i].load_state_dict(state_dict)
        elif "model_state_dict" in checkpoint:
            # Old format: single model (backward compatibility)
            model.models[0].load_state_dict(checkpoint["model_state_dict"])

        return model

    def _update_single_model_parameters(self, filename, model_idx, device=None):
        """Update parameters for a single model in the ensemble from a checkpoint."""
        import warnings
        warnings.filterwarnings(
            "ignore",
            category=UserWarning,
            message="You are using `torch.load` with `weights_only=False`.*"
        )
        checkpoint = torch.load(filename, map_location=device, weights_only=False)
        self.models[model_idx].load_state_dict(checkpoint["model_state_dict"])

    def update_parameters(self, filename, device=None):
        """
        Updates the current model's parameters with those from a checkpoint.
        This method loads a checkpoint (saved by the save() method) and updates
        the internal model and attributes (such as hidden_dims, norm_type, etc.) to
        match the checkpoint.

        Parameters:
          filename (str): Path to the checkpoint file.
          device (torch.device, optional): Device for loading the checkpoint.
        """
        import warnings
        # Suppress the weights_only future warning.
        warnings.filterwarnings(
            "ignore",
            category=UserWarning,
            message="You are using `torch.load` with `weights_only=False`.*"
        )
        checkpoint = torch.load(filename, map_location=device, weights_only=False)

        # Load state dicts for all models
        if "model_state_dicts" in checkpoint:
            for i, state_dict in enumerate(checkpoint["model_state_dicts"]):
                self.models[i].load_state_dict(state_dict)
        elif "model_state_dict" in checkpoint:
            # Old format: single model (backward compatibility)
            self.models[0].load_state_dict(checkpoint["model_state_dict"])

        self.input_cols = checkpoint["input_cols"]
        self.output_cols = checkpoint["output_cols"]
        self.epochs = checkpoint["epochs"]
        self.batch_size = checkpoint["batch_size"]
        self.lr = checkpoint["lr"]
        self.hidden_dims = checkpoint["hidden_dims"]
        self.norm_type = checkpoint["norm_type"]
        self.ensemble_n = checkpoint.get("ensemble_n", 1)
        self.use_masking = checkpoint.get("use_masking", False)