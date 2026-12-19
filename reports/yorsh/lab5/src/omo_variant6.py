"""ОМО, вариант 6. Запуск: python omo_variant6.py --output results."""
import argparse
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


LAB_NUMBER = 5
WINDOW = 10
HIDDEN = 4
TRAIN = 266
VALID_END = 330
TOTAL = 394
STEP = 0.25
SEGMENT = 16
WARMUP = 32
EPOCHS = 600
RATES = (0.003, 0.01, 0.03)
SEED = 6


class Network:
    """Линейный выход и сигмоидный скрытый слой с двумя петлями обратной связи."""

    def __init__(self, recurrent):
        self.recurrent = recurrent
        rng = np.random.default_rng(SEED)
        self.weights = {
            "input": rng.normal(0, 0.3, (WINDOW, HIDDEN)),
            "bias": np.zeros(HIDDEN),
            "output": rng.normal(0, 0.4, HIDDEN),
            "offset": np.zeros(1),
        }
        if recurrent:
            self.weights["from_hidden"] = rng.normal(0, 0.12, (HIDDEN, HIDDEN))
            self.weights["from_output"] = rng.normal(0, 0.12, HIDDEN)

    def forward(self, x, hidden_previous, output_previous):
        w = self.weights
        z = x @ w["input"] + w["bias"]
        if self.recurrent:
            z += hidden_previous @ w["from_hidden"]
            z += output_previous[..., None] * w["from_output"]
        hidden = 1 / (1 + np.exp(-np.clip(z, -60, 60)))
        return hidden, hidden @ w["output"] + w["offset"][0]

    def loss_gradient(self, x, y):
        w = self.weights
        grad = {name: np.zeros_like(value) for name, value in w.items()}
        if not self.recurrent:
            h, prediction = self.forward(x, None, None)
            error = prediction - y
            dy = 2 * error / y.size
            dz = dy[:, None] * w["output"] * h * (1 - h)
            grad["input"] = x.T @ dz
            grad["bias"] = dz.sum(axis=0)
            grad["output"] = h.T @ dy
            grad["offset"][0] = dy.sum()
            return np.mean(error**2), grad

        h = np.zeros((len(x), HIDDEN))
        prediction = np.zeros(len(x))
        cache = []
        for t in range(x.shape[1]):
            prev_h, prev_y = h, prediction
            h, prediction = self.forward(x[:, t], prev_h, prev_y)
            cache.append((h, prev_h, prev_y, prediction - y[:, t]))

        # Вклад следующего шага приходит по обеим обратным связям.
        future_h = np.zeros_like(h)
        future_y = np.zeros_like(prediction)
        squared_error = 0.0
        for t in range(len(cache) - 1, -1, -1):
            h, prev_h, prev_y, error = cache[t]
            squared_error += error @ error
            dy = 2 * error / y.size + future_y
            dz = (dy[:, None] * w["output"] + future_h) * h * (1 - h)
            grad["input"] += x[:, t].T @ dz
            grad["bias"] += dz.sum(axis=0)
            grad["output"] += h.T @ dy
            grad["offset"][0] += dy.sum()
            grad["from_hidden"] += prev_h.T @ dz
            grad["from_output"] += prev_y @ dz
            future_h = dz @ w["from_hidden"].T
            future_y = dz @ w["from_output"]
        return squared_error / y.size, grad

    def observed(self, history):
        windows = np.lib.stride_tricks.sliding_window_view(history, WINDOW)[:-1]
        if not self.recurrent:
            return self.forward(windows, None, None)[1], None, None
        h, prediction = np.zeros(HIDDEN), np.asarray(0.0)
        predictions = []
        for window in windows:
            h, prediction = self.forward(window, h, prediction)
            predictions.append(prediction)
        return np.asarray(predictions), h, prediction

    def forecast(self, history, count):
        _, h, prediction = self.observed(history[-(WINDOW + WARMUP):])
        window = history[-WINDOW:].copy()
        predictions = []
        for _ in range(count):
            h, prediction = self.forward(window, h, prediction)
            predictions.append(prediction)
            window[:-1] = window[1:]
            window[-1] = prediction
        return np.asarray(predictions)


def metrics(reference, prediction):
    error = prediction - reference
    return {"rmse": float(np.sqrt(np.mean(error**2))),
            "mae": float(np.mean(np.abs(error)))}


def fit(recurrent, series):
    history = series[:TRAIN]
    validation = series[TRAIN:VALID_END]
    x = np.lib.stride_tricks.sliding_window_view(history, WINDOW)[:-1]
    y = history[WINDOW:]
    if recurrent:
        x = x.reshape(-1, SEGMENT, WINDOW)
        y = y.reshape(-1, SEGMENT)

    trials = []
    for rate in RATES:
        net = Network(recurrent)
        first = {key: np.zeros_like(value) for key, value in net.weights.items()}
        second = {key: np.zeros_like(value) for key, value in net.weights.items()}
        curve = []
        best_loss = float("inf")
        for epoch in range(1, EPOCHS + 1):
            train_loss, gradient = net.loss_gradient(x, y)
            for key, value in net.weights.items():
                g = gradient[key]
                first[key] = 0.9 * first[key] + 0.1 * g
                second[key] = 0.999 * second[key] + 0.001 * g**2
                m = first[key] / (1 - 0.9**epoch)
                v = second[key] / (1 - 0.999**epoch)
                value -= rate * m / (np.sqrt(v) + 1e-8)
            forecast = net.forecast(history, len(validation))
            loss = np.mean((forecast - validation)**2)
            curve.append((epoch, train_loss, loss))
            if loss < best_loss:
                best_loss = float(loss)
                best_epoch = epoch
                best_weights = {key: value.copy() for key, value in net.weights.items()}
        net.weights = best_weights
        trials.append((best_loss, rate, best_epoch, net, np.asarray(curve)))
    return min(trials, key=lambda trial: trial[0]), trials


def check():
    rng = np.random.default_rng(17)
    for recurrent in (False, True):
        net = Network(recurrent)
        shape = (3, 5, WINDOW) if recurrent else (5, WINDOW)
        x, y = rng.normal(size=shape), rng.normal(size=shape[:-1])
        _, analytic = net.loss_gradient(x, y)
        for key, weight in net.weights.items():
            for index in np.ndindex(weight.shape):
                saved = weight[index]
                weight[index] = saved + 1e-5
                plus = net.loss_gradient(x, y)[0]
                weight[index] = saved - 1e-5
                minus = net.loss_gradient(x, y)[0]
                weight[index] = saved
                np.testing.assert_allclose(
                    analytic[key][index], (plus - minus) / 2e-5, atol=1e-8
                )
        history = rng.normal(size=60)
        _, h, prev = net.observed(history[-(WINDOW + WARMUP):])
        window = history[-WINDOW:].copy()
        h, first = net.forward(window, h, prev)
        h, second = net.forward(np.r_[window[1:], first], h, first)
        np.testing.assert_allclose(net.forecast(history, 2), [first, second])
    print("Проверены градиенты и два шага прогноза.")


def save_rows(path, x, reference, prediction):
    with path.open("w", encoding="utf-8-sig", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(("x", "Эталон", "Полученное значение", "Отклонение"))
        for row in zip(x, reference, prediction, prediction - reference):
            writer.writerow([f"{value:.8f}" for value in row])


def draw(path, x, reference, xlabel, ylabel, label, prediction=None,
         other_label="Прогноз", selected_epoch=None):
    fig, ax = plt.subplots(figsize=(8, 3.1), layout="constrained")
    ax.plot(x, reference, label=label, color="#174580")
    if prediction is not None:
        ax.plot(x, prediction, "--", label=other_label, color="#ad4c20")
    if selected_epoch is not None:
        ax.set_yscale("log")
        ax.axvline(selected_epoch, ls=":", color="0.35", label="Выбранная итерация")
    ax.set(xlabel=xlabel, ylabel=ylabel)
    ax.grid(alpha=0.25)
    ax.legend()
    fig.savefig(path, dpi=160)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=f"ЛР № {LAB_NUMBER}, вариант 6")
    parser.add_argument("--output", type=Path, default=Path("results"))
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    if args.check:
        check()
        return

    x = np.arange(TOTAL) * STEP
    y = 0.2 * np.cos(0.6 * x) + 0.05 * np.sin(0.6 * x)
    mean, scale = y[:TRAIN].mean(), y[:TRAIN].std()
    normalized = (y - mean) / scale
    chosen, trials = fit(LAB_NUMBER == 6, normalized)
    val_loss, rate, epoch, net, curve = chosen
    train_prediction = net.observed(normalized[:TRAIN])[0] * scale + mean
    test_prediction = net.forecast(normalized[:VALID_END], TOTAL - VALID_END) * scale + mean

    folder = args.output
    folder.mkdir(parents=True, exist_ok=True)
    summary = {
        "rate": rate,
        "epoch": epoch,
        "validation_mse": val_loss * scale**2,
        "train": metrics(y[WINDOW:TRAIN], train_prediction),
        "test": metrics(y[VALID_END:], test_prediction),
        "trials": [
            {"rate": r, "epoch": e, "mse": loss * scale**2}
            for loss, r, e, _, _ in trials
        ],
    }
    if LAB_NUMBER == 6:
        baseline = fit(False, normalized)[0][3]
        base_prediction = baseline.forecast(normalized[:VALID_END], TOTAL - VALID_END) * scale + mean
        summary["baseline"] = metrics(y[VALID_END:], base_prediction)

    save_rows(folder / "training.csv", x[WINDOW:TRAIN], y[WINDOW:TRAIN], train_prediction)
    save_rows(folder / "forecast.csv", x[VALID_END:], y[VALID_END:], test_prediction)
    draw(folder / "series.png", x[:TRAIN], y[:TRAIN], "x", "y", "Исходный ряд")
    draw(folder / "loss.png", curve[:, 0], curve[:, 1] * scale**2, "Итерация",
         "MSE", "Обучение (до обновления весов)", curve[:, 2] * scale**2,
         "Прогноз на валидации", selected_epoch=epoch)
    draw(folder / "forecast.png", x[VALID_END:], y[VALID_END:], "x", "y", "Эталон",
         test_prediction)
    report = json.dumps(summary, ensure_ascii=False, indent=2)
    (folder / "metrics.json").write_text(report + "\n", encoding="utf-8")
    print(report)


if __name__ == "__main__":
    main()
