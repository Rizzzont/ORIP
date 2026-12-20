import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from evidently.metric_preset import DataDriftPreset
from evidently.metrics import ColumnDistributionMetric
from evidently.report import Report


FEATURES = ["sepal_length", "sepal_width", "petal_length", "petal_width"]
ALERT_THRESHOLD = 0.50


def samples(simulate):
    reference = pd.DataFrame([
        [5.1, 3.5, 1.4, 0.2],
        [4.9, 3.0, 1.4, 0.2],
        [4.7, 3.2, 1.3, 0.2],
        [4.6, 3.1, 1.5, 0.2],
        [5.0, 3.6, 1.4, 0.2],
    ], columns=FEATURES)
    current = pd.DataFrame([
        [12.1, 8.5, 15.0, 4.5],
        [12.8, 8.2, 15.2, 4.9],
        [11.9, 8.7, 14.8, 4.2],
        [5.1, 3.5, 1.4, 0.2],
        [12.5, 8.4, 15.1, 4.7],
    ], columns=FEATURES)
    if simulate:
        rng = np.random.default_rng(42)
        source = Path(__file__).resolve().parents[1] / "data" / "dataset.csv"
        reference = pd.read_csv(source).drop(columns="target")
        reference.columns = FEATURES
        current = pd.DataFrame([[5.1, 3.5, 1.4, 0.2]] * 100, columns=FEATURES)
        noise = rng.normal(0, 0.5, 90)
        current.iloc[:90] = np.column_stack((
            12.4 + noise, np.full(90, 8.5), np.full(90, 15.0), 4.8 + noise
        ))
    return reference, current


def detect_drift(reference, current):
    report = Report(metrics=[
        DataDriftPreset(stattest="ks", stattest_threshold=0.05),
        ColumnDistributionMetric(column_name="petal_length"),
    ])
    report.run(reference_data=reference, current_data=current)
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--simulate", action="store_true", help="100 строк, 90% аномалий")
    args = parser.parse_args()
    reference, current = samples(args.simulate)
    print("Эталон ЛР1 и симуляция 90% аномальных запросов" if args.simulate else "Пример из методички")
    print(f"Размеры выборок: {len(reference)} и {len(current)}. KS-тест, p < 0.05")
    report = detect_drift(reference, current)
    path = Path(__file__).with_name("data_drift_report.html")
    report.save_html(str(path))
    print(f"Отчёт сохранён: {path.name}")
    metrics = json.loads(report.json())["metrics"][0]["result"]
    share = metrics["share_of_drifted_columns"]
    print(f"Всего признаков: {metrics['number_of_columns']}")
    print(f"Признаков с дрейфом: {metrics['number_of_drifted_columns']}")
    print(f"Доля признаков с дрейфом: {share:.2%}")
    if share >= ALERT_THRESHOLD:
        print(f"КРИТИЧЕСКИЙ АЛЕРТ: ОБНАРУЖЕН СДВИГ КОВАРИАТ (DATA DRIFT). Порог: {ALERT_THRESHOLD:.0%}")
        print("Проверьте входные данные и качество предсказаний модели.")
    else:
        print("Порог оповещения не достигнут.")
