"""Local Streamlit dashboard for prediction distributions, without S3 or API."""
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parent


def read_predictions(frame, column):
    values = pd.to_numeric(frame[column], errors="coerce").replace([np.inf, -np.inf], np.nan)
    clean = values.dropna().astype(float)
    if clean.empty:
        raise ValueError(f"В столбце {column} нет конечных числовых значений")
    return clean, int(len(values) - len(clean))


def stats(series):
    return {
        "Объектов": len(series), "Среднее": series.mean(), "Медиана": series.median(),
        "Стандартное отклонение": series.std(ddof=0), "Минимум": series.min(),
        "P10": series.quantile(0.1), "P90": series.quantile(0.9), "Максимум": series.max(),
    }


def histogram(series_by_name, bins=30):
    low = min(s.min() for s in series_by_name.values())
    high = max(s.max() for s in series_by_name.values())
    if low == high:
        low -= 0.5
        high += 0.5
    edges = np.linspace(low, high, bins + 1)
    centers = (edges[:-1] + edges[1:]) / 2
    table = {name: 100 * np.histogram(s, bins=edges)[0] / len(s)
             for name, s in series_by_name.items()}
    return pd.DataFrame(table, index=pd.Index(centers, name="Прогноз price"))


def percentile_curves(series_by_name):
    q = np.linspace(0, 1, 101)
    return pd.DataFrame(
        {name: s.quantile(q).to_numpy() for name, s in series_by_name.items()},
        index=pd.Index(q * 100, name="Перцентиль, %"),
    )


def load_one(upload, fallback, label):
    source = upload if upload is not None else fallback
    if source is None:
        return None
    try:
        frame = pd.read_csv(source)
    except Exception as exc:
        st.error(f"{label}: невозможно прочитать CSV ({type(exc).__name__})")
        return None
    if frame.empty:
        st.error(f"{label}: CSV не содержит строк.")
        return None
    default = next((name for name in ("prediction", "predicted_price", "price_prediction")
                    if name in frame.columns), frame.columns[0])
    column = st.selectbox(f"Столбец прогноза — {label}", list(frame.columns),
                         index=frame.columns.get_loc(default), key=f"column_{label}")
    try:
        values, removed = read_predictions(frame, column)
    except ValueError as exc:
        st.error(str(exc))
        return None
    if removed:
        st.warning(f"{label}: исключено некорректных значений — {removed}.")
    return values


def main():
    st.set_page_config(page_title="Анализ прогнозов цены", layout="wide")
    st.title("Анализ прогнозов стоимости аренды")
    st.caption("Сравнение распределений базовой и новой выборок. Цены показаны в единицах price.")

    with st.sidebar:
        st.header("Данные")
        baseline_upload = st.file_uploader("Базовая выборка CSV", type="csv", key="baseline")
        new_upload = st.file_uploader("Новая выборка CSV", type="csv", key="new")
        st.caption("По умолчанию выбирается столбец prediction.")
        use_local = st.checkbox("Загрузить CSV, созданные src.train из artifacts/")
        bins = st.slider("Число интервалов гистограммы", min_value=10, max_value=60, value=30)

    baseline_path = ROOT / "artifacts" / "baseline_predictions.csv"
    new_path = ROOT / "artifacts" / "new_predictions.csv"
    fallback_base = baseline_path if use_local and baseline_path.is_file() else None
    fallback_new = new_path if use_local and new_path.is_file() else None

    if use_local and (fallback_base is None or fallback_new is None):
        st.warning("Не все локальные CSV найдены. Выполните python -m src.train или загрузите CSV вручную.")

    base = load_one(baseline_upload, fallback_base, "Базовая")
    new = load_one(new_upload, fallback_new, "Новая")
    series = {}
    if base is not None:
        series["Базовая"] = base
    if new is not None:
        series["Новая"] = new
    if not series:
        st.info("Загрузите хотя бы один CSV с предсказаниями. Для сравнения загрузите два.")
        return

    cols = st.columns(len(series))
    for col, (name, values) in zip(cols, series.items()):
        col.metric(f"{name} — объектов", f"{len(values):,}".replace(",", " "))
        col.metric(f"{name} — медиана", f"{values.median():,.2f}")

    st.subheader("Сводная статистика")
    st.dataframe(pd.DataFrame({name: stats(s) for name, s in series.items()}).T.round(2))

    left, right = st.columns(2)
    with left:
        st.subheader("Распределение прогнозов")
        st.bar_chart(histogram(series, bins), stack=False, y_label="Доля объектов, %")
    with right:
        st.subheader("Перцентильные кривые")
        st.line_chart(percentile_curves(series), y_label="Прогноз price")

    if base is not None and new is not None:
        diff = new.mean() - base.mean()
        st.subheader("Сравнение выборок")
        c1, c2 = st.columns(2)
        c1.metric("Изменение среднего", f"{diff:+.2f}")
        c2.metric("Изменение медианы", f"{new.median() - base.median():+.2f}")
        st.caption("Гистограмма нормирована на размер каждой выборки с одинаковыми границами интервалов. "
                   "Различие распределений — описательный сигнал, не доказательство ухудшения качества. "
                   "Локальный baseline получен на раннем снимке train, new — на новых ID из test.")


if __name__ == "__main__":
    main()
