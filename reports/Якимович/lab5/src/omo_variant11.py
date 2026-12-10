"""ЛР №5. Вариант 11. И. А. Якимович, АС-67.

Зависимости: python -m pip install numpy matplotlib
Запуск: python omo_variant11.py --output results
"""
import argparse
import base64
import csv
from html import escape
from io import BytesIO
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

WINDOW = 8
HIDDEN = 3
TRAIN = 264
VALID_END = 328
TOTAL = 392
STEP = 0.25
EPOCHS = 600
SEGMENT = 16
RATES = (0.003, 0.01, 0.03)
SEED = 11


class Network:
    """Сигмоидный скрытый слой и линейный скалярный выход."""

    def __init__(self, jordan):
        self.jordan = jordan
        rng = np.random.default_rng(SEED)
        self.parameters = {
            "weights": rng.normal(0, 0.33, (WINDOW, HIDDEN)),
            "bias": np.zeros(HIDDEN),
            "output": rng.normal(0, 0.4, HIDDEN),
            "offset": np.zeros(1),
        }
        if jordan:
            self.parameters["feedback"] = rng.normal(0, 0.15, HIDDEN)

    def forward(self, x, previous):
        p = self.parameters
        z = x @ p["weights"] + p["bias"]
        if self.jordan:
            z += previous[..., None] * p["feedback"]
        hidden = 1 / (1 + np.exp(-np.clip(z, -60, 60)))
        return hidden @ p["output"] + p["offset"][0], hidden

    def loss_and_gradient(self, x, target, initial):
        p = self.parameters
        gradient = {name: np.zeros_like(value) for name, value in p.items()}
        if not self.jordan:
            prediction, hidden = self.forward(x, np.zeros(x.shape[0]))
            error = prediction - target
            dy = 2 * error / error.size
            dz = dy[:, None] * p["output"] * hidden * (1 - hidden)
            gradient["weights"] = x.T @ dz
            gradient["bias"] = dz.sum(axis=0)
            gradient["output"] = hidden.T @ dy
            gradient["offset"][0] = dy.sum()
            return np.mean(error**2), gradient

        previous = initial
        cache = []
        squared_error = 0.0
        for step in range(x.shape[1]):
            prediction, hidden = self.forward(x[:, step], previous)
            error = prediction - target[:, step]
            squared_error += error @ error
            cache.append((hidden, previous, error))
            previous = prediction

        recurrent_gradient = np.zeros_like(initial)
        for step in range(len(cache) - 1, -1, -1):
            hidden, previous, error = cache[step]
            dy = 2 * error / target.size + recurrent_gradient
            dz = dy[:, None] * p["output"] * hidden * (1 - hidden)
            gradient["weights"] += x[:, step].T @ dz
            gradient["bias"] += dz.sum(axis=0)
            gradient["output"] += hidden.T @ dy
            gradient["offset"][0] += dy.sum()
            gradient["feedback"] += previous @ dz
            recurrent_gradient = dz @ p["feedback"]
        return squared_error / target.size, gradient

    def observed(self, history):
        """Одношаговые оценки с фактическими значениями во входном окне."""
        x = np.lib.stride_tricks.sliding_window_view(history, WINDOW)[:-1]
        if not self.jordan:
            return self.forward(x, np.zeros(len(x)))[0]
        previous = np.asarray(history[WINDOW - 1])
        predictions = np.empty(len(x))
        for i, window in enumerate(x):
            previous, _ = self.forward(window, np.asarray(previous))
            predictions[i] = previous
        return predictions

    def forecast(self, history, count, context=None):
        """Каждый прогноз становится входом для следующих шагов."""
        window = history[-WINDOW:].copy()
        previous = window[-1] if context is None else context
        predictions = []
        for _ in range(count):
            prediction, _ = self.forward(window, np.asarray(previous))
            predictions.append(prediction)
            window[:-1] = window[1:]
            window[-1] = prediction
            previous = prediction
        return np.asarray(predictions)


def mse(reference, prediction):
    return float(np.mean((reference - prediction) ** 2))


def train(jordan, normalized, rate):
    model = Network(jordan)
    train_values = normalized[:TRAIN]
    validation = normalized[TRAIN:VALID_END]
    windows = np.lib.stride_tricks.sliding_window_view(train_values, WINDOW)[:-1]
    targets = train_values[WINDOW:]
    initial = np.zeros(0)
    if jordan:
        windows = windows.reshape(-1, SEGMENT, WINDOW)
        targets = targets.reshape(-1, SEGMENT)
        initial = windows[:, 0, -1].copy()

    first = {key: np.zeros_like(value) for key, value in model.parameters.items()}
    second = {key: value.copy() for key, value in first.items()}
    scores = []
    best = None
    for epoch in range(1, EPOCHS + 1):
        loss, gradient = model.loss_and_gradient(windows, targets, initial)
        for name, value in model.parameters.items():
            g = gradient[name]
            first[name] = 0.9 * first[name] + 0.1 * g
            second[name] = 0.999 * second[name] + 0.001 * g**2
            corrected_first = first[name] / (1 - 0.9**epoch)
            corrected_second = second[name] / (1 - 0.999**epoch)
            value -= rate * corrected_first / (np.sqrt(corrected_second) + 1e-8)

        # A full roll-forward validation does not use validation targets as inputs.
        context = model.observed(train_values)[-1] if jordan else None
        validation_prediction = model.forecast(train_values, len(validation), context)
        validation_mse = mse(validation, validation_prediction)
        scores.append((epoch, loss, validation_mse))
        if best is None or validation_mse < best[0]:
            best = (validation_mse, epoch, {k: v.copy() for k, v in model.parameters.items()})

    model.parameters = best[2]
    return model, best[0], best[1], np.asarray(scores)


def check_math():
    """Проверить градиенты обеих моделей центральной разностью."""
    rng = np.random.default_rng(0)
    for jordan in (False, True):
        model = Network(jordan)
        shape = (2, 4, WINDOW) if jordan else (4, WINDOW)
        x = rng.normal(size=shape)
        y = rng.normal(size=shape[:-1])
        initial = rng.normal(size=shape[0])
        _, gradient = model.loss_and_gradient(x, y, initial)
        for key, parameter in model.parameters.items():
            for index in np.ndindex(parameter.shape):
                original = parameter[index]
                parameter[index] = original + 1e-5
                plus = model.loss_and_gradient(x, y, initial)[0]
                parameter[index] = original - 1e-5
                minus = model.loss_and_gradient(x, y, initial)[0]
                parameter[index] = original
                calculated = (plus - minus) / 2e-5
                np.testing.assert_allclose(calculated, gradient[key][index], atol=1e-7)
        history = rng.normal(size=30)
        np.testing.assert_allclose(model.forecast(history, 1)[0],
                                   model.forward(history[-WINDOW:], np.asarray(history[-1]))[0])
    print("Проверки градиентов и первого шага прогноза пройдены.")


def plot(draw):
    figure, axis = plt.subplots(figsize=(8.4, 3.0), layout="constrained")
    draw(axis)
    axis.grid(alpha=0.24)
    buffer = BytesIO()
    figure.savefig(buffer, format="png", dpi=150)
    plt.close(figure)
    return base64.b64encode(buffer.getvalue()).decode("ascii")


def series_plot(x, reference, prediction=None):
    def draw(axis):
        axis.plot(x, reference, label="Эталон", lw=2)
        if prediction is not None:
            axis.plot(x, prediction, "--", label="Прогноз", lw=1.8)
            axis.legend()
        axis.set(xlabel="x", ylabel="y")
    return plot(draw)


def loss_plot(scores, variance, epoch):
    def draw(axis):
        axis.semilogy(scores[:, 0], np.maximum(scores[:, 1] * variance, 1e-16),
                      label="Обучение, до обновления весов")
        axis.semilogy(scores[:, 0], np.maximum(scores[:, 2] * variance, 1e-16),
                      label="Многошаговый прогноз на валидации")
        axis.axvline(epoch, color="0.35", ls=":", label=f"Выбрана итерация {epoch}")
        axis.set(xlabel="Итерация Adam", ylabel="MSE в масштабе исходного ряда")
        axis.legend(fontsize=8)
    return plot(draw)


def table(headers, rows):
    head = "".join(f"<th>{escape(header)}</th>" for header in headers)
    body = []
    for row in rows:
        body.append("<tr>" + "".join(f"<td>{escape(str(cell))}</td>" for cell in row) + "</tr>")
    return f"<table><thead><tr>{head}</tr></thead><tbody>{''.join(body)}</tbody></table>"


def write_csv(path, header, rows):
    with path.open("w", encoding="utf-8-sig", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(header)
        writer.writerows(rows)


def observation_rows(x, reference, prediction):
    return zip(x, reference, prediction, prediction - reference)


def observations(x, reference, prediction):
    rows = (tuple(f"{value:.8f}" for value in row)
            for row in observation_rows(x, reference, prediction))
    return table(("x", "Эталонное значение", "Полученное значение", "Отклонение"), rows)


def statistics(reference, prediction):
    return (mse(reference, prediction)**0.5,
            float(np.mean(np.abs(prediction - reference))))


def write_report(folder, number, model_results, baseline, x, y, mean, scale, student, group):
    runs, chosen, train_prediction, test_prediction = model_results
    rate, _, _, epoch, scores = chosen
    title = ("Нелинейные ИНС в задачах регрессии" if number == 5
             else "Рекуррентные нейронные сети")
    goal = ("Построить и обучить нелинейную многослойную сеть для прогнозирования ряда."
            if number == 5 else
            "Реализовать рекуррентную сеть Джордана и сравнить её прогноз с результатом ЛР № 5.")
    architecture = (
        "Сеть 8 → 3 → 1 получает восемь предыдущих значений ряда. "
        "Сигмоидный скрытый слой преобразует входное окно, а линейный выход формирует прогноз."
        if number == 5 else
        "Сеть 8 → 3 → 1 получает восемь предыдущих значений ряда и один отдельный сигнал обратной связи. "
        "Контекст равен предыдущему выходу сети в нормализованном масштабе. "
        "На шаге t скрытый слой вычисляет hₜ = σ(xₜW + b + cₜ₋₁r), "
        "а линейный выход ŷₜ = hₜv + β сразу становится следующим контекстом cₜ. "
        "Для обучения используется обратное распространение ошибки во времени "
        "на отрезках по 16 шагов. В каждом отрезке начальный контекст равен "
        "последнему наблюдению перед первым прогнозом. При оценке контекст переносится по непрерывному ряду."
    )
    reference_train = y[WINDOW:TRAIN]
    reference_test = y[VALID_END:]
    rmse, mae = statistics(reference_test, test_prediction)
    train_rmse, train_mae = statistics(reference_train, train_prediction)
    trials = table(("Шаг α", "Итерация", "MSE валидации", "RMSE валидации"),
                   ((f"{r:g}", tick, f"{loss * scale**2:.9g}", f"{loss**0.5 * scale:.9g}")
                    for r, _, loss, tick, _ in runs))
    comparison = ""
    if number == 6:
        base_rmse, base_mae = statistics(reference_test, baseline)
        comparison = "<h2>Сравнение с ЛР № 5</h2>" + table(
            ("Модель", "RMSE прогноза", "MAE прогноза"),
            (("ИНС 8 → 3 → 1", f"{base_rmse:.8f}", f"{base_mae:.8f}"),
             ("Сеть Джордана", f"{rmse:.8f}", f"{mae:.8f}")))
        delta = 100 * (rmse - base_rmse) / base_rmse
        if abs(delta) < 0.005:
            comparison += "<p>RMSE двух сетей совпали с точностью до 0,01 %.</p>"
        else:
            change = "выше" if delta > 0 else "ниже"
            comparison += (f"<p>На этом горизонте RMSE сети Джордана на {abs(delta):.2f} % "
                           f"{change}, чем у сети из ЛР № 5.</p>")

    answers = ""
    if number == 5:
        answers = """<h2>Контрольные вопросы</h2><ol>
<li>Используется полносвязный перцептрон с 8 входами, одним скрытым слоем из 3 нейронов и линейным выходом.</li>
<li>Скрытый слой вычисляет взвешенные суммы и пропускает их через сигмоиду. Выход складывает три активации с обучаемыми весами и добавляет смещение.</li>
<li>Вычисляется MSE, затем его градиент проходит от выхода к скрытому слою. Adam обновляет веса по оценкам первого и второго моментов градиента.</li>
<li>Входные окна строятся скольжением по ряду. Каждому окну из восьми значений соответствует следующее значение в качестве цели.</li>
<li>После каждого шага полученное значение добавляется в окно, а самое раннее удаляется. Эталонные значения внутри прогнозного горизонта при этом скрыты от модели.</li>
<li>Качество измеряется RMSE и MAE. RMSE сильнее реагирует на крупные ошибки, а MAE показывает средний модуль отклонения.</li>
</ol>"""

    train_chart = series_plot(x[:TRAIN], y[:TRAIN])
    error_chart = loss_plot(scores, scale**2, epoch)
    prediction_chart = series_plot(x[VALID_END:], reference_test, test_prediction)
    document = f"""<!doctype html>
<html lang="ru"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>ОМО. ЛР № {number}. Вариант 11</title>
<style>
body {{font: 16px/1.55 system-ui,sans-serif; color:#20252a; max-width: 860px; margin: 2rem auto; padding:0 1rem}}
h1,h2 {{line-height:1.2; color:#103752}} .cover {{text-align:center; padding:4rem 0; border-bottom:1px solid #abc}}
.identity {{margin:2rem auto; text-align:left; width:max-content; max-width:100%}}
table {{border-collapse:collapse; width:100%; font-variant-numeric:tabular-nums; font-size:.9rem; margin-bottom:1rem}}
td,th {{border-bottom:1px solid #d6e0e7; padding:.35rem .5rem; text-align:right}}
thead {{background:#eaf1f6}} img {{width:100%; height:auto}} figure {{margin:1rem 0}}
figcaption {{font-size:.9rem}} .results {{overflow-x:auto}}
@media print {{.cover {{break-after:page; border:0}} thead {{display:table-header-group}}
tr,figure {{break-inside:avoid}} h2 {{break-after:avoid}} body {{margin:0; padding:0}}}}
</style>
<section class="cover"><p>Основы машинного обучения</p><h1>Лабораторная работа № {number}</h1>
<p>{title}</p><p>Вариант 11</p>
<div class="identity">Выполнил(а) {escape(student or '____________________')}<br>
Группа {escape(group or '__________')}<br>Преподаватель А. А. Крощенко</div></section>
<main><h2>Цель работы</h2><p>{goal}</p><h2>Задание</h2>
<p>Получить прогноз функции y = 0,3 cos(0,5x) + 0,05 sin(0,5x) и оценить отклонения от эталона.</p>
<h2>Модель и эксперимент</h2><p>{architecture}</p>
<p>Ряд состоит из 392 точек с шагом x = 0,25. Первые 264 точки относятся к обучению,
следующие 64 к валидации, последние 64 к тесту. Первые 8 точек обучающей части
образуют входное окно. Для стандартизации использованы только значения обучающей части.
Среднее равно {mean:.8f}, стандартное отклонение равно {scale:.8f}. </p>
<p>Шаг α принят за скорость обучения Adam. Для каждого из трёх значений начальные
веса фиксированы генератором с seed = {SEED}. Проведено по {EPOCHS} итераций.
Шаг и итерация выбраны по наименьшей MSE 64-шагового прогноза на валидации.
При запуске тестового прогноза известны предыдущие измерения, затем в окно добавляются прогнозы.
Тестовые эталоны используются только для оценки.</p>
<h2>Ряд на участке обучения</h2>
<figure><img alt="График исходной функции" src="data:image/png;base64,{train_chart}">
<figcaption>Исходный ряд на обучающем участке.</figcaption></figure>
<h2>Результаты обучения</h2>{trials}
<p>Выбран шаг α = {rate:g}, итерация {epoch}. Ошибки одношаговой оценки на обучающем
участке составили RMSE = {train_rmse:.8f}, MAE = {train_mae:.8f}.
Отклонение во всех таблицах вычисляется как полученное значение минус эталон.</p>
<figure><img alt="График ошибки по итерациям" src="data:image/png;base64,{error_chart}">
<figcaption>Ошибка обучения и валидации по итерациям при выбранном шаге.</figcaption></figure>
<div class="results">{observations(x[WINDOW:TRAIN], reference_train, train_prediction)}</div>
<h2>Результаты прогнозирования</h2>
<figure><img alt="График многошагового прогноза" src="data:image/png;base64,{prediction_chart}">
<figcaption>Многошаговый прогноз на 64 тестовых точки.</figcaption></figure>
<div class="results">{observations(x[VALID_END:], reference_test, test_prediction)}</div>
{comparison}
<h2>Выводы</h2>
<p>Из трёх шагов обучения наименьшую ошибку валидации дал α = {rate:g}.
Тестовый прогноз дал RMSE = {rmse:.8f} и MAE = {mae:.8f}.
На обучении окно содержит наблюдения, а на тесте со второго шага в него попадают
собственные прогнозы. Поэтому ошибки на этих участках характеризуют разные режимы работы.</p>
{answers}</main></html>"""
    (folder / f"lab{number}_report.html").write_text(document, encoding="utf-8")
    header = ("x", "reference", "prediction", "prediction_minus_reference")
    write_csv(folder / f"lab{number}_training.csv", header,
              observation_rows(x[WINDOW:TRAIN], reference_train, train_prediction))
    write_csv(folder / f"lab{number}_forecast.csv", header,
              observation_rows(x[VALID_END:], reference_test, test_prediction))
    write_csv(folder / f"lab{number}_curves.csv",
              ("alpha", "iteration", "train_mse_before_update", "validation_mse"),
              ((r, int(tick), train_mse * scale**2, val_mse * scale**2)
               for r, _, _, _, curve in runs for tick, train_mse, val_mse in curve))
    print(f"ЛР {number}: alpha={rate:g}, iteration={epoch}, "
          f"test RMSE={rmse:.8f}, MAE={mae:.8f}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("results"))
    parser.add_argument("--student", default="И. А. Якимович")
    parser.add_argument("--group", default="АС-67")
    parser.add_argument("--check", action="store_true", help="Проверить градиенты и прогноз, не обучая сети")
    args = parser.parse_args()
    check_math()
    if args.check:
        return

    x = STEP * np.arange(TOTAL)
    y = 0.3 * np.cos(0.5 * x) + 0.05 * np.sin(0.5 * x)
    mean, scale = y[:TRAIN].mean(), y[:TRAIN].std()
    # Never pass test targets to a fitting or forecast function.
    normalized = (y[:VALID_END] - mean) / scale
    args.output.mkdir(parents=True, exist_ok=True)
    results = []
    for jordan in (False,):
        runs = [(rate, *train(jordan, normalized, rate)) for rate in RATES]
        chosen = min(runs, key=lambda run: run[2])
        model = chosen[1]
        observed_train = model.observed(normalized[:TRAIN])
        context = model.observed(normalized)[-1] if jordan else None
        test = model.forecast(normalized, TOTAL - VALID_END, context)
        assert np.isfinite(observed_train).all() and np.isfinite(test).all()
        results.append((runs, chosen, observed_train * scale + mean, test * scale + mean))

    for number, result in enumerate(results, start=5):
        write_report(args.output, number, result, results[0][-1],
                     x, y, mean, scale, args.student, args.group)


if __name__ == "__main__":
    main()

