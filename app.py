
import pandas as pd
import streamlit as st
import altair as alt


st.set_page_config(page_title="Inference Monitor",page_icon=None,layout="wide")

st.title("Анализ результатов инференса")
st.write("Локальный анализ и сравнение распределений предсказаний ""базовой и новой моделей.")


def load_predictions(uploaded_file):
    if uploaded_file is None:
        return None

    df = pd.read_csv(uploaded_file)

    if df.empty:
        st.error(f"Файл {uploaded_file.name} пуст.")
        return None

    numeric_columns = df.select_dtypes(include="number").columns.tolist()

    if not numeric_columns:
        st.error(
            f"В файле {uploaded_file.name} нет числовых столбцов."
        )
        return None

    default_candidates = [
        "predicted_price",
        "prediction",
        "predictions",
        "y_pred",
        "price",
    ]

    default_column = next(
        (
            column
            for column in default_candidates
            if column in numeric_columns
        ),
        numeric_columns[0],
    )

    selected_column = st.selectbox(
        f"Столбец предсказаний — {uploaded_file.name}",
        options=numeric_columns,
        index=numeric_columns.index(default_column),
        key=f"column_{uploaded_file.name}",
    )

    predictions = pd.to_numeric(
        df[selected_column],
        errors="coerce",
    ).dropna()

    if predictions.empty:
        st.error("В выбранном столбце нет корректных значений.")
        return None

    return predictions


def show_statistics(predictions):
    statistics = pd.DataFrame({
        "Метрика": [
            "Количество объектов",
            "Среднее",
            "Медиана",
            "Минимум",
            "Максимум",
            "Стандартное отклонение",
        ],
        "Значение": [
            len(predictions),
            predictions.mean(),
            predictions.median(),
            predictions.min(),
            predictions.max(),
            predictions.std(),
        ],
    })

    st.dataframe(
        statistics,
        hide_index=True,
        use_container_width=True,
    )


def show_distribution(predictions, title):
    chart_data = pd.DataFrame({
        "Предсказание": predictions,
    })

    histogram = (
        alt.Chart(chart_data)
        .mark_bar()
        .encode(
            x=alt.X(
                "Предсказание:Q",
                bin=alt.Bin(maxbins=30),
                title="Предсказанная цена",
            ),
            y=alt.Y(
                "count():Q",
                title="Количество объектов",
            ),
            tooltip=["count()"],
        )
        .properties(
            title=title,
            height=350,
        )
    )

    st.altair_chart(
        histogram,
        use_container_width=True,
    )

    boxplot = (
        alt.Chart(chart_data)
        .mark_boxplot()
        .encode(
            x=alt.X(
                "Предсказание:Q",
                title="Предсказанная цена",
            ),
        )
        .properties(
            title=f"Boxplot: {title}",
            height=200,
        )
    )

    st.altair_chart(
        boxplot,
        use_container_width=True,
    )


def show_comparison(baseline, new):
    baseline_df = pd.DataFrame({
        "Предсказание": baseline,
        "Модель": "Baseline",
    })

    new_df = pd.DataFrame({
        "Предсказание": new,
        "Модель": "New",
    })

    comparison_df = pd.concat(
        [baseline_df, new_df],
        ignore_index=True,
    )


    chart = (
        alt.Chart(comparison_df)
        .transform_density(
            "Предсказание",
            groupby=["Модель"],
            as_=["Предсказание", "Плотность"],
        )
        .mark_line()
        .encode(
            x=alt.X(
                "Предсказание:Q",
                title="Предсказанная цена",
            ),
            y=alt.Y(
                "Плотность:Q",
                title="Плотность распределения",
            ),
            color=alt.Color(
                "Модель:N",
                title="Модель",
            ),
            tooltip=[
                alt.Tooltip("Модель:N"),
                alt.Tooltip("Предсказание:Q"),
                alt.Tooltip("Плотность:Q"),
            ],
        )
        .properties(
            title="Сравнение распределений предсказаний",
            height=400,
        )
    )


    st.altair_chart(chart,use_container_width=True)

    comparison_stats = pd.DataFrame({
        "Метрика": [
            "Количество объектов",
            "Среднее",
            "Медиана",
            "Стандартное отклонение",
        ],
        "Baseline": [
            len(baseline),
            baseline.mean(),
            baseline.median(),
            baseline.std(),
        ],
        "New": [
            len(new),
            new.mean(),
            new.median(),
            new.std(),
        ],
    })

    st.subheader("Сравнение статистик")

    st.dataframe(
        comparison_stats,
        hide_index = True,
        use_container_width = True,)


st.header("Загрузка CSV")

col1, col2 = st.columns(2)

with col1:
    baseline_file = st.file_uploader(
        "Baseline, базовая модель",
        type=["csv"],
        key="baseline",
    )

with col2:
    new_file = st.file_uploader(
        "New, новая модель",
        type=["csv"],
        key="new",
    )


baseline_predictions = load_predictions(baseline_file)
new_predictions = load_predictions(new_file)


if baseline_predictions is not None:
    st.header("Baseline")

    st.metric("Количество объектов",len(baseline_predictions),)

    show_statistics(baseline_predictions)
    show_distribution(baseline_predictions,"Распределение Baseline",)


if new_predictions is not None:
    st.header("New")

    st.metric("Количество объектов",len(new_predictions),)

    show_statistics(new_predictions)

    show_distribution(new_predictions,"Распределение New",)


if (baseline_predictions is not None and new_predictions is not None):
    st.header("Сравнение моделей")
    show_comparison(baseline_predictions, new_predictions,)
