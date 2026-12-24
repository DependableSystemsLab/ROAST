"""Continuous-score detector adapters used by the confirmatory evaluation."""

from __future__ import annotations

import pickle
import random
from pathlib import Path

import numpy as np
from sklearn.neighbors import NearestNeighbors
from sklearn.svm import OneClassSVM

try:
    from pyod.models.deep_svdd import DeepSVDD as PyODDeepSVDD
    from pyod.models.knn import KNN as PyODKNN
except ImportError:  # clean smoke environments may use the explicit fallback
    PyODDeepSVDD = PyODKNN = None

try:
    import torch
    from torch import nn
    from torch.utils.data import DataLoader, TensorDataset
except ImportError:  # pragma: no cover - exercised only in minimal environments
    torch = None
    nn = None
    DataLoader = TensorDataset = None


def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    if torch is not None:
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)


def synchronize_accelerator():
    if torch is not None and torch.cuda.is_available():
        torch.cuda.synchronize()


class DetectorAdapter:
    requires_sequences = False

    def fit(self, values: np.ndarray):  # pragma: no cover - abstract protocol
        raise NotImplementedError

    def score(self, values: np.ndarray):  # pragma: no cover - abstract protocol
        raise NotImplementedError

    def save(self, path: Path | str):
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "wb") as handle:
            pickle.dump(self, handle, protocol=pickle.HIGHEST_PROTOCOL)

    @staticmethod
    def load(path: Path | str):
        with open(path, "rb") as handle:
            return pickle.load(handle)


class KNNAdapter(DetectorAdapter):
    def __init__(self, n_neighbors: int = 7, seed: int = 0, allow_fallback=False, **_):
        self.n_neighbors = int(n_neighbors)
        self.seed = seed
        self.allow_fallback = bool(allow_fallback)
        self.model = None
        self.pyod = PyODKNN is not None

    def fit(self, values):
        x = np.asarray(values, dtype=np.float64)
        neighbors = min(self.n_neighbors, len(x))
        if neighbors < 1:
            raise ValueError("KNN requires at least one training sample")
        if self.pyod:
            self.model = PyODKNN(n_neighbors=neighbors, contamination=0.1).fit(x)
        elif self.allow_fallback:
            self.model = NearestNeighbors(n_neighbors=neighbors).fit(x)
        else:
            raise RuntimeError("PyOD >=2.0 is required for the confirmatory KNN adapter")
        return self

    def score(self, values):
        if self.model is None:
            raise RuntimeError("detector is not fitted")
        values = np.asarray(values, dtype=np.float64)
        if self.pyod:
            return np.asarray(self.model.decision_function(values), dtype=np.float64).reshape(-1)
        distances, _ = self.model.kneighbors(values)
        return np.asarray(distances[:, -1], dtype=np.float64)


class OneClassSVMAdapter(DetectorAdapter):
    def __init__(self, nu: float = 0.05, seed: int = 0, **_):
        self.nu = float(nu)
        self.seed = seed
        self.model = OneClassSVM(kernel="rbf", gamma="scale", coef0=0, tol=0.001, nu=self.nu)

    def fit(self, values):
        self.model.fit(np.asarray(values, dtype=np.float64))
        return self

    def score(self, values):
        return -np.asarray(self.model.decision_function(np.asarray(values, dtype=np.float64))).reshape(-1)


class _DeepSVDDNet(nn.Module):
    def __init__(self, input_size: int, hidden_dims, dropout: float):
        super().__init__()
        layers = []
        current = input_size
        for width in hidden_dims:
            layers.extend([nn.Linear(current, int(width)), nn.ReLU(), nn.Dropout(float(dropout))])
            current = int(width)
        self.network = nn.Sequential(*layers)

    def forward(self, values):
        return self.network(values)


class DeepSVDDAdapter(DetectorAdapter):
    def __init__(
        self,
        hidden_dims=(64, 32),
        dropout=0.2,
        weight_decay=0.1,
        epochs=100,
        batch_size=32,
        learning_rate=1e-3,
        seed=0,
        device=None,
        allow_fallback=False,
        **_,
    ):
        if torch is None:
            raise RuntimeError("PyTorch is required for Deep SVDD")
        self.hidden_dims = tuple(hidden_dims)
        self.dropout = float(dropout)
        self.weight_decay = float(weight_decay)
        self.epochs = int(epochs)
        self.batch_size = int(batch_size)
        self.learning_rate = float(learning_rate)
        self.seed = int(seed)
        self.device_name = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.allow_fallback = bool(allow_fallback)
        self.pyod = PyODDeepSVDD is not None
        self.model = None
        self.center = None

    def fit(self, values):
        set_seed(self.seed)
        x = torch.as_tensor(np.asarray(values, dtype=np.float32))
        if x.ndim != 2 or len(x) == 0:
            raise ValueError("Deep SVDD requires a non-empty 2-D array")
        if self.pyod:
            self.model = PyODDeepSVDD(
                n_features=x.shape[1],
                hidden_neurons=list(self.hidden_dims),
                dropout_rate=self.dropout,
                l2_regularizer=self.weight_decay,
                epochs=self.epochs,
                batch_size=self.batch_size,
                contamination=0.1,
                random_state=self.seed,
                verbose=0,
            )
            self.model.fit(x.numpy())
            return self
        if not self.allow_fallback:
            raise RuntimeError("PyOD >=2.0 is required for the confirmatory Deep SVDD adapter")
        device = torch.device(self.device_name)
        self.model = _DeepSVDDNet(x.shape[1], self.hidden_dims, self.dropout).to(device)
        loader = DataLoader(TensorDataset(x), batch_size=self.batch_size, shuffle=True)
        self.model.eval()
        with torch.no_grad():
            self.center = self.model(x.to(device)).mean(dim=0).detach()
        optimizer = torch.optim.Adam(
            self.model.parameters(), lr=self.learning_rate, weight_decay=self.weight_decay
        )
        self.model.train()
        for _ in range(self.epochs):
            for (batch,) in loader:
                embedding = self.model(batch.to(device))
                loss = torch.square(embedding - self.center).sum(dim=1).mean()
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
        self.model.eval()
        return self

    def score(self, values):
        if self.model is None:
            raise RuntimeError("detector is not fitted")
        if self.pyod:
            return np.asarray(
                self.model.decision_function(np.asarray(values, dtype=np.float32)), dtype=np.float64
            ).reshape(-1)
        device = torch.device(self.device_name)
        x = torch.as_tensor(np.asarray(values, dtype=np.float32), device=device)
        self.model.eval()
        with torch.no_grad():
            scores = torch.square(self.model(x) - self.center).sum(dim=1)
        return scores.detach().cpu().numpy().astype(np.float64)


class _LSTMAutoencoder(nn.Module):
    def __init__(self, features: int, hidden_size: int):
        super().__init__()
        self.encoder = nn.LSTM(features, hidden_size, batch_first=True)
        self.decoder = nn.LSTM(hidden_size, hidden_size, batch_first=True)
        self.output = nn.Linear(hidden_size, features)

    def forward(self, values):
        _, (hidden, _) = self.encoder(values)
        repeated = hidden[-1].unsqueeze(1).repeat(1, values.shape[1], 1)
        decoded, _ = self.decoder(repeated)
        return self.output(decoded)


class LSTMAEAdapter(DetectorAdapter):
    requires_sequences = True

    def __init__(
        self,
        hidden_size=32,
        epochs=20,
        batch_size=256,
        learning_rate=1e-3,
        seed=0,
        device=None,
        **_,
    ):
        if torch is None:
            raise RuntimeError("PyTorch is required for LSTM-AE")
        self.hidden_size = int(hidden_size)
        self.epochs = int(epochs)
        self.batch_size = int(batch_size)
        self.learning_rate = float(learning_rate)
        self.seed = int(seed)
        self.device_name = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.model = None
        self.mean = None
        self.scale = None

    def fit(self, values):
        set_seed(self.seed)
        values = np.asarray(values, dtype=np.float32)
        self.mean = values.mean(axis=(0, 1), keepdims=True)
        self.scale = values.std(axis=(0, 1), keepdims=True)
        self.scale[self.scale <= np.finfo(np.float32).eps] = 1.0
        x = torch.as_tensor((values - self.mean) / self.scale)
        if x.ndim != 3 or len(x) == 0:
            raise ValueError("LSTM-AE requires non-empty [sample, time, feature] input")
        device = torch.device(self.device_name)
        self.model = _LSTMAutoencoder(x.shape[2], self.hidden_size).to(device)
        loader = DataLoader(TensorDataset(x), batch_size=self.batch_size, shuffle=True)
        optimizer = torch.optim.Adam(self.model.parameters(), lr=self.learning_rate)
        criterion = nn.MSELoss()
        self.model.train()
        for _ in range(self.epochs):
            for (batch,) in loader:
                batch = batch.to(device)
                loss = criterion(self.model(batch), batch)
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
        self.model.eval()
        return self

    def score(self, values):
        if self.model is None:
            raise RuntimeError("detector is not fitted")
        device = torch.device(self.device_name)
        values = np.asarray(values, dtype=np.float32)
        x = torch.as_tensor((values - self.mean) / self.scale, device=device)
        self.model.eval()
        with torch.no_grad():
            error = torch.square(self.model(x) - x).mean(dim=(1, 2))
        return error.detach().cpu().numpy().astype(np.float64)


class _MADGenerator(nn.Module):
    def __init__(self, latent_dim: int, features: int, hidden_size: int):
        super().__init__()
        self.rnn = nn.LSTM(latent_dim, hidden_size, batch_first=True)
        self.output = nn.Linear(hidden_size, features)

    def forward(self, noise):
        hidden, _ = self.rnn(noise)
        return self.output(hidden)


class _MADDiscriminator(nn.Module):
    def __init__(self, features: int, hidden_size: int):
        super().__init__()
        self.rnn = nn.LSTM(features, hidden_size, batch_first=True)
        self.output = nn.Linear(hidden_size, 1)

    def forward(self, values):
        hidden, _ = self.rnn(values)
        return torch.sigmoid(self.output(hidden))


class MADGANAdapter(DetectorAdapter):
    """MAD-GAN discriminator implementation exposing raw anomaly scores."""

    requires_sequences = True

    def __init__(
        self,
        hidden_size=100,
        latent_dim=15,
        epochs=100,
        batch_size=500,
        learning_rate=0.1,
        discriminator_rounds=1,
        generator_rounds=3,
        seed=0,
        device=None,
        **_,
    ):
        if torch is None:
            raise RuntimeError("PyTorch is required for MAD-GAN")
        self.hidden_size = int(hidden_size)
        self.latent_dim = int(latent_dim)
        self.epochs = int(epochs)
        self.batch_size = int(batch_size)
        self.learning_rate = float(learning_rate)
        self.discriminator_rounds = int(discriminator_rounds)
        self.generator_rounds = int(generator_rounds)
        self.seed = int(seed)
        self.device_name = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.generator = None
        self.discriminator = None

    def fit(self, values):
        set_seed(self.seed)
        x = torch.as_tensor(np.asarray(values, dtype=np.float32))
        if x.ndim != 3 or len(x) == 0:
            raise ValueError("MAD-GAN requires non-empty [sample, time, feature] input")
        device = torch.device(self.device_name)
        features = x.shape[2]
        self.generator = _MADGenerator(self.latent_dim, features, self.hidden_size).to(device)
        self.discriminator = _MADDiscriminator(features, self.hidden_size).to(device)
        loader = DataLoader(TensorDataset(x), batch_size=self.batch_size, shuffle=True)
        generator_optimizer = torch.optim.Adam(self.generator.parameters(), lr=self.learning_rate)
        discriminator_optimizer = torch.optim.Adam(self.discriminator.parameters(), lr=self.learning_rate)
        criterion = nn.BCELoss()
        for _ in range(self.epochs):
            self.generator.train()
            self.discriminator.train()
            for (real,) in loader:
                real = real.to(device)
                ones = torch.ones((len(real), real.shape[1], 1), device=device)
                zeros = torch.zeros_like(ones)
                for _ in range(self.discriminator_rounds):
                    noise = torch.randn(
                        len(real), real.shape[1], self.latent_dim, device=device
                    )
                    fake = self.generator(noise)
                    discriminator_loss = criterion(self.discriminator(real), ones) + criterion(
                        self.discriminator(fake.detach()), zeros
                    )
                    discriminator_optimizer.zero_grad()
                    discriminator_loss.backward()
                    torch.nn.utils.clip_grad_norm_(self.discriminator.parameters(), 5.0)
                    discriminator_optimizer.step()

                for _ in range(self.generator_rounds):
                    noise = torch.randn(
                        len(real), real.shape[1], self.latent_dim, device=device
                    )
                    generator_loss = criterion(self.discriminator(self.generator(noise)), ones)
                    generator_optimizer.zero_grad()
                    generator_loss.backward()
                    torch.nn.utils.clip_grad_norm_(self.generator.parameters(), 5.0)
                    generator_optimizer.step()
        self.generator.eval()
        self.discriminator.eval()
        return self

    def score(self, values):
        if self.discriminator is None:
            raise RuntimeError("detector is not fitted")
        device = torch.device(self.device_name)
        x = torch.as_tensor(np.asarray(values, dtype=np.float32), device=device)
        self.discriminator.eval()
        with torch.no_grad():
            real_probability = self.discriminator(x).mean(dim=(1, 2))
        return (1.0 - real_probability).detach().cpu().numpy().astype(np.float64)


DETECTORS = {
    "KNN": KNNAdapter,
    "OneClassSVM": OneClassSVMAdapter,
    "DeepSVDD": DeepSVDDAdapter,
    "LSTMAE": LSTMAEAdapter,
    "MADGAN": MADGANAdapter,
}


def make_detector(name: str, *, seed: int, parameters=None, nu=None):
    if name not in DETECTORS:
        raise KeyError(f"unknown detector {name}")
    options = dict(parameters or {})
    options["seed"] = seed
    if nu is not None:
        options["nu"] = nu
    return DETECTORS[name](**options)


def patient_windows(values, patient_ids, sequence_length: int, *, left_pad=False):
    """Create sliding windows without ever crossing a patient boundary."""

    x = np.asarray(values, dtype=np.float32)
    ids = np.asarray(patient_ids).astype(str)
    if len(x) != len(ids) or x.ndim != 2:
        raise ValueError("values and patient IDs must be aligned")
    windows, owners = [], []
    for patient_id in dict.fromkeys(ids.tolist()):
        patient_values = x[ids == patient_id]
        if left_pad and len(patient_values):
            padding = np.repeat(patient_values[:1], sequence_length - 1, axis=0)
            patient_values = np.concatenate([padding, patient_values], axis=0)
        if len(patient_values) < sequence_length:
            continue
        for start in range(0, len(patient_values) - sequence_length + 1):
            windows.append(patient_values[start : start + sequence_length])
            owners.append(patient_id)
    if not windows:
        return np.empty((0, sequence_length, x.shape[1]), dtype=np.float32), np.empty(0, dtype=str)
    return np.asarray(windows, dtype=np.float32), np.asarray(owners)
