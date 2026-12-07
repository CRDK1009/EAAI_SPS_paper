"""Basic temperature and velocity Gaussian-process models for SPS.

Install: pip install numpy pandas scikit-learn torch gpytorch
Set CSV_PATH below, then run this file. Cross-validation uses fixed model
settings; it does not repeat model selection or the complete paper analysis.
"""

import random

import gpytorch
import numpy as np
import pandas as pd
import torch
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import MinMaxScaler


# Change this path if your training dataset is in a different folder.
CSV_PATH = "final_data_finale4.csv"

# Optional: enter your own conditions as [[Ar, N2, H2, boiling point, particle size]].
NEW_CONDITIONS = None


# The same inputs are used for the separate temperature and velocity models.
FEATURES = ["Ar (SLM)", "N2 (SLM)", "H2 (SLM)", "BP(°C)", "PS"]

TARGETS = {
    "Temperature (°C)": {
        "column": "Mean Particle Temperature (°C)",
        "seed": 123,
        "iterations": 33,
        "initial_noise": 0.01,
    },
    "Velocity (m/s)": {
        "column": "Mean Particle Velocity (m/s)",
        "seed": 42,
        "iterations": 500,
        "initial_noise": 0.05,
    },
}

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


class ExactMaternGP(gpytorch.models.ExactGP):
    """Exact GP with a constant mean and a Matérn-2.5 ARD kernel."""

    def __init__(self, train_x, train_y, likelihood):
        super().__init__(train_x, train_y, likelihood)
        self.mean_module = gpytorch.means.ConstantMean()
        self.covar_module = gpytorch.kernels.ScaleKernel(
            gpytorch.kernels.MaternKernel(nu=2.5, ard_num_dims=train_x.shape[1])
        )

    def forward(self, x):
        return gpytorch.distributions.MultivariateNormal(
            self.mean_module(x), self.covar_module(x)
        )


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def fit_model(x, y, settings, seed):
    """Fit scalers and one GP using only the supplied training rows."""
    set_seed(seed)
    x_scaler = MinMaxScaler(feature_range=(-1, 1)).fit(x)
    y_scaler = MinMaxScaler(feature_range=(-1, 1)).fit(y.reshape(-1, 1))

    train_x = torch.tensor(
        x_scaler.transform(x), dtype=torch.float32, device=DEVICE
    )
    train_y = torch.tensor(
        y_scaler.transform(y.reshape(-1, 1)).ravel(),
        dtype=torch.float32,
        device=DEVICE,
    )

    likelihood = gpytorch.likelihoods.GaussianLikelihood().to(DEVICE)
    likelihood.initialize(noise=settings["initial_noise"])
    model = ExactMaternGP(train_x, train_y, likelihood).to(DEVICE)
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.1, weight_decay=0.0)
    mll = gpytorch.mlls.ExactMarginalLogLikelihood(likelihood, model)

    model.train()
    likelihood.train()
    for _ in range(settings["iterations"]):
        optimizer.zero_grad()
        loss = -mll(model(train_x), train_y)
        loss.backward()
        optimizer.step()

    model.eval()
    likelihood.eval()
    return model, likelihood, x_scaler, y_scaler


def predict(model_bundle, x):
    """Return the mean and nominal 95% interval for a future observation."""
    model, likelihood, x_scaler, y_scaler = model_bundle
    test_x = torch.tensor(
        x_scaler.transform(x), dtype=torch.float32, device=DEVICE
    )

    # The likelihood includes the learned observation-noise component.
    with torch.no_grad(), gpytorch.settings.fast_pred_var():
        distribution = likelihood(model(test_x))
        mean_scaled = distribution.mean.cpu().numpy().reshape(-1, 1)
        std_scaled = distribution.stddev.cpu().numpy()

    mean = y_scaler.inverse_transform(mean_scaled).ravel()
    std = std_scaled / abs(y_scaler.scale_[0])
    return mean, mean - 1.96 * std, mean + 1.96 * std


def cross_validate(x, y, settings, target_name):
    """Report pooled, held-out predictions from solvent-stratified five-fold CV."""
    # In the original dataset, water has BP ~100 °C; remaining rows are ethanol.
    solvent = np.where(np.isclose(x[:, 3], 100.0), 1, 0)
    labels, counts = np.unique(solvent, return_counts=True)
    if len(labels) != 2 or min(counts) < 5:
        raise ValueError("Five-fold stratification needs at least five rows per solvent.")

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=settings["seed"])
    means = np.empty(len(y))
    lower = np.empty(len(y))
    upper = np.empty(len(y))

    for fold, (train_index, test_index) in enumerate(cv.split(x, solvent), start=1):
        # These training seeds match the corresponding figure notebooks.
        train_seed = (
            settings["seed"] * 100 + fold
            if target_name == "Temperature (°C)"
            else settings["seed"]
        )
        model = fit_model(x[train_index], y[train_index], settings, train_seed)
        means[test_index], lower[test_index], upper[test_index] = predict(
            model, x[test_index]
        )

    print(f"\n{target_name}: {len(y)} held-out predictions")
    print(f"  RMSE: {np.sqrt(mean_squared_error(y, means)):.3f}")
    print(f"  MAE:  {mean_absolute_error(y, means):.3f}")
    print(f"  R²:   {r2_score(y, means):.3f}")
    print(f"  95% interval coverage: {100 * np.mean((y >= lower) & (y <= upper)):.1f}%")
    print(f"  Mean interval width:   {np.mean(upper - lower):.3f}")


# Load the dataset and run the temperature and velocity models.
data = pd.read_csv(CSV_PATH)
data.columns = data.columns.str.strip()

for name, settings in TARGETS.items():
    subset = data.dropna(subset=FEATURES + [settings["column"]])
    x = subset[FEATURES].to_numpy(dtype=np.float32)
    y = subset[settings["column"]].to_numpy(dtype=np.float32)

    # Fit scalers inside each fold and report held-out performance.
    cross_validate(x, y, settings, name)

    if NEW_CONDITIONS is not None:
        # A separate fit on all available rows is used for new predictions.
        model = fit_model(x, y, settings, settings["seed"])
        new_x = np.asarray(NEW_CONDITIONS, dtype=np.float32).reshape(-1, len(FEATURES))
        mean, lower, upper = predict(model, new_x)
        for index, (prediction, low, high) in enumerate(zip(mean, lower, upper), start=1):
            print(f"Condition {index}: {name} = {prediction:.2f} (95% PI: {low:.2f} to {high:.2f})")
