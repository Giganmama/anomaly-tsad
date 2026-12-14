"""
recon.py — реконструкционные нейросетевые детекторы.

Общая идея: модель учится восстанавливать нормальные данные. На аномальном
фрагменте восстановление получается плохим, и ошибка реконструкции служит скором
аномальности.

  LSTMAutoEncoder — рекуррентный автоэнкодер: кодировщик сжимает окно в вектор
      скрытого состояния, декодировщик разворачивает его обратно.
  USAD — Audibert et al., KDD 2020: два декодировщика поверх общего кодировщика,
      обучаемые в состязательном режиме. Второй декодировщик учится отличать
      восстановленные данные от настоящих, а первый — обманывать его, что
      усиливает отклик на малых аномалиях.

Важно для корректности: обучение идёт ТОЛЬКО на нормальных данных, а валидация
при ранней остановке берётся из обучающих сегментов, а не из теста.
"""
from __future__ import annotations

import numpy as np

from .base import WindowDetector

try:
    import torch
    from torch import nn
    TORCH_AVAILABLE = True
except ImportError:  # pragma: no cover
    TORCH_AVAILABLE = False


def _device(prefer_gpu: bool = True) -> "torch.device":
    if prefer_gpu and torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


class _TorchWindowDetector(WindowDetector):
    """Общая обвязка обучения для нейросетевых оконных моделей."""

    uses_gpu = True

    def __init__(self, window: int = 10, stride: int = 1, hidden: int = 64,
                 latent: int = 16, epochs: int = 30, batch_size: int = 128,
                 lr: float = 1e-3, val_fraction: float = 0.15, patience: int = 5,
                 random_state: int = 0, prefer_gpu: bool = True, **kw) -> None:
        if not TORCH_AVAILABLE:
            raise ImportError("нужен PyTorch")
        super().__init__(window=window, stride=stride, random_state=random_state, **kw)
        self.hidden = hidden
        self.latent = latent
        self.epochs = epochs
        self.batch_size = batch_size
        self.lr = lr
        self.val_fraction = val_fraction
        self.patience = patience
        self.device = _device(prefer_gpu)
        self.model: nn.Module | None = None
        self.history_: list[dict] = []

    # --- переопределяется наследником -------------------------------------
    def _build(self, n_features: int) -> nn.Module:
        raise NotImplementedError

    def _loss(self, batch: "torch.Tensor") -> "torch.Tensor":
        """Функция потерь на батче окон (N, window, D)."""
        raise NotImplementedError

    def _anomaly_score(self, batch: "torch.Tensor") -> "torch.Tensor":
        """Скор аномальности для каждого окна батча."""
        raise NotImplementedError

    def _on_epoch_start(self, epoch: int) -> None:
        """Хук: вызывается перед каждой эпохой (USAD меняет веса слагаемых)."""
        return None

    # --- общая логика ------------------------------------------------------
    def _fit_windows(self, w: np.ndarray) -> None:
        torch.manual_seed(self.random_state)
        x = torch.from_numpy(np.asarray(w, dtype=np.float32))
        n_val = max(1, int(len(x) * self.val_fraction))
        # валидация для ранней остановки — последние окна обучающего пула
        x_tr, x_val = x[:-n_val], x[-n_val:]
        if len(x_tr) == 0:
            x_tr, x_val = x, x

        self.model = self._build(x.shape[2]).to(self.device)
        opt = torch.optim.Adam(self.model.parameters(), lr=self.lr)

        best, best_state, bad = float("inf"), None, 0
        for epoch in range(self.epochs):
            self._on_epoch_start(epoch)
            self.model.train()
            perm = torch.randperm(len(x_tr))
            total = 0.0
            for i in range(0, len(x_tr), self.batch_size):
                batch = x_tr[perm[i:i + self.batch_size]].to(self.device)
                opt.zero_grad()
                loss = self._loss(batch)
                loss.backward()
                opt.step()
                total += float(loss.detach()) * len(batch)
            train_loss = total / max(1, len(x_tr))

            self.model.eval()
            with torch.no_grad():
                vtotal = 0.0
                for i in range(0, len(x_val), self.batch_size):
                    batch = x_val[i:i + self.batch_size].to(self.device)
                    vtotal += float(self._loss(batch).detach()) * len(batch)
                val_loss = vtotal / max(1, len(x_val))

            self.history_.append({"epoch": epoch, "train_loss": train_loss,
                                  "val_loss": val_loss})
            if val_loss < best - 1e-6:
                best, bad = val_loss, 0
                best_state = {k: v.detach().clone() for k, v in self.model.state_dict().items()}
            else:
                bad += 1
                if bad >= self.patience:
                    break
        if best_state is not None:
            self.model.load_state_dict(best_state)

    def _score_windows(self, w: np.ndarray) -> np.ndarray:
        self.model.eval()
        x = torch.from_numpy(np.asarray(w, dtype=np.float32))
        out = []
        with torch.no_grad():
            for i in range(0, len(x), self.batch_size):
                batch = x[i:i + self.batch_size].to(self.device)
                out.append(self._anomaly_score(batch).cpu().numpy())
        return np.concatenate(out)


# ---------------------------------------------------------------------------
# LSTM-автоэнкодер
# ---------------------------------------------------------------------------
class _LSTMAE(nn.Module):
    def __init__(self, n_features: int, hidden: int, latent: int, window: int) -> None:
        super().__init__()
        self.window = window
        self.encoder = nn.LSTM(n_features, hidden, batch_first=True)
        self.to_latent = nn.Linear(hidden, latent)
        self.from_latent = nn.Linear(latent, hidden)
        self.decoder = nn.LSTM(hidden, hidden, batch_first=True)
        self.out = nn.Linear(hidden, n_features)

    def forward(self, x: "torch.Tensor") -> "torch.Tensor":
        _, (h, _) = self.encoder(x)
        z = self.to_latent(h[-1])                      # (N, latent)
        h0 = self.from_latent(z).unsqueeze(1)          # (N, 1, hidden)
        seq = h0.repeat(1, self.window, 1)             # повтор на всю длину окна
        dec, _ = self.decoder(seq)
        return self.out(dec)


class LSTMAutoEncoder(_TorchWindowDetector):
    """Реконструкционный детектор на LSTM-автоэнкодере."""

    name = "LSTM-AE"

    def _build(self, n_features: int) -> nn.Module:
        return _LSTMAE(n_features, self.hidden, self.latent, self.window)

    def _loss(self, batch):
        return torch.mean((self.model(batch) - batch) ** 2)

    def _anomaly_score(self, batch):
        return torch.mean((self.model(batch) - batch) ** 2, dim=(1, 2))


# ---------------------------------------------------------------------------
# USAD
# ---------------------------------------------------------------------------
class _USAD(nn.Module):
    """Общий кодировщик и два декодировщика (Audibert et al., KDD 2020)."""

    def __init__(self, input_dim: int, latent: int) -> None:
        super().__init__()
        h1, h2, h3 = input_dim // 2, input_dim // 4, max(latent, input_dim // 8)
        self.encoder = nn.Sequential(
            nn.Linear(input_dim, max(h1, latent)), nn.ReLU(),
            nn.Linear(max(h1, latent), max(h2, latent)), nn.ReLU(),
            nn.Linear(max(h2, latent), max(h3, latent)), nn.ReLU())
        d = max(h3, latent)
        self.decoder1 = self._decoder(d, h2, h1, input_dim, latent)
        self.decoder2 = self._decoder(d, h2, h1, input_dim, latent)

    @staticmethod
    def _decoder(d: int, h2: int, h1: int, input_dim: int, latent: int) -> nn.Sequential:
        return nn.Sequential(
            nn.Linear(d, max(h2, latent)), nn.ReLU(),
            nn.Linear(max(h2, latent), max(h1, latent)), nn.ReLU(),
            nn.Linear(max(h1, latent), input_dim), nn.Sigmoid())


class USAD(_TorchWindowDetector):
    """USAD: состязательное обучение двух автоэнкодеров.

    Эпоха n из N: первый декодировщик минимизирует
        1/n * ||x - AE1(x)||^2 + (1 - 1/n) * ||x - AE2(AE1(x))||^2,
    второй —
        1/n * ||x - AE2(x)||^2 - (1 - 1/n) * ||x - AE2(AE1(x))||^2.
    С ростом номера эпохи вес состязательного слагаемого увеличивается.

    Скор аномальности: alpha * ||x - AE1(x)||^2 + beta * ||x - AE2(AE1(x))||^2.

    Данные подаются в [0, 1]: выход декодировщиков проходит через сигмоиду, как
    в оригинальной работе, поэтому окна масштабируются по min-max обучающей
    выборки.
    """

    name = "USAD"

    def __init__(self, window: int = 10, latent: int = 16, alpha: float = 0.5,
                 beta: float = 0.5, **kw) -> None:
        super().__init__(window=window, latent=latent, **kw)
        self.alpha = alpha
        self.beta = beta
        self._epoch = 1
        self._lo: np.ndarray | None = None
        self._hi: np.ndarray | None = None

    # --- масштабирование в [0, 1] -----------------------------------------
    def _minmax_fit(self, w: np.ndarray) -> None:
        flat = w.reshape(-1, w.shape[-1])
        self._lo = flat.min(axis=0)
        hi = flat.max(axis=0)
        self._hi = np.where(hi - self._lo < 1e-12, self._lo + 1.0, hi)

    def _minmax(self, w: np.ndarray) -> np.ndarray:
        return np.clip((w - self._lo) / (self._hi - self._lo), 0.0, 1.0).astype(np.float32)

    def _fit_windows(self, w: np.ndarray) -> None:
        self._minmax_fit(w)
        super()._fit_windows(self._minmax(w))

    def _score_windows(self, w: np.ndarray) -> np.ndarray:
        return super()._score_windows(self._minmax(w))

    # --- модель ------------------------------------------------------------
    def _build(self, n_features: int) -> nn.Module:
        self._epoch = 1
        return _USAD(self.window * n_features, self.latent)

    def _on_epoch_start(self, epoch: int) -> None:
        # в оригинальной работе номер эпохи начинается с единицы
        self._epoch = epoch + 1

    def _flat(self, batch):
        return batch.reshape(len(batch), -1)

    def _loss(self, batch):
        x = self._flat(batch)
        n = max(1, self._epoch)
        z = self.model.encoder(x)
        w1 = self.model.decoder1(z)
        w2 = self.model.decoder2(z)
        w3 = self.model.decoder2(self.model.encoder(w1))
        l1 = (1 / n) * torch.mean((x - w1) ** 2) + (1 - 1 / n) * torch.mean((x - w3) ** 2)
        l2 = (1 / n) * torch.mean((x - w2) ** 2) - (1 - 1 / n) * torch.mean((x - w3) ** 2)
        return l1 + l2

    def _anomaly_score(self, batch):
        x = self._flat(batch)
        z = self.model.encoder(x)
        w1 = self.model.decoder1(z)
        w3 = self.model.decoder2(self.model.encoder(w1))
        return (self.alpha * torch.mean((x - w1) ** 2, dim=1)
                + self.beta * torch.mean((x - w3) ** 2, dim=1))
