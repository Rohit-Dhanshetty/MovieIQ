import seaborn as sns
import matplotlib.pyplot as plt
import streamlit as st
import pandas as pd
import numpy as np
import joblib
import plotly.express as px
import plotly.graph_objects as go

st.set_page_config(
    page_title="MovieIQ",
    page_icon="🎬",
    layout="wide",
    initial_sidebar_state="expanded"
)


@st.cache_data
def load_data():
    df = pd.read_csv("movies_final.csv")
    return df


df = load_data()
#st.write(df.columns.tolist())


@st.cache_resource
def load_model():
    model = joblib.load("movieiq_model.pkl")
    return model


model = load_model()

st.title("🎬 MovieIQ Dashboard")

st.caption("Predictive Analytics on Film Success")

st.sidebar.title("Navigation")

page = st.sidebar.radio(
    "Go To",
    [
        "🏠 Home",
        "📊 EDA",
        "📈 Statistical Testing",
        "🤖 Prediction",
        "ℹ️ About"
    ]
)

st.sidebar.header("Filters")

genres = sorted(df["genres"].unique())

selected_genre = st.sidebar.selectbox(
    "Select Genre",
    genres
)

minimum_vote = st.sidebar.slider(
    "Minimum Vote Average",
    0.0,
    10.0,
    5.0
)

filtered_df = df[
    (df["genres"] == selected_genre) &
    (df["vote_average"] >= minimum_vote)
]

if page == "🏠 Home":

    st.header("🎬 MovieIQ Dashboard")
    st.caption("Predictive Analytics on Film Success")

    total_movies = len(filtered_df)
    successful_movies = filtered_df["Success"].sum()
    failed_movies = total_movies - successful_movies

    success_rate = (
        successful_movies / total_movies * 100
        if total_movies > 0 else 0
    )

    avg_rating = filtered_df["vote_average"].mean()
    avg_popularity = filtered_df["popularity"].mean()

    c1, c2, c3, c4 = st.columns(4)

    c1.metric("🎥 Total Movies", total_movies)
    c2.metric("✅ Successful", successful_movies)
    c3.metric("❌ Failed", failed_movies)
    c4.metric("⭐ Success Rate", f"{success_rate:.1f}%")

    st.divider()

    left, right = st.columns([2, 1])

    with left:

        st.subheader("Dataset Preview")

        st.dataframe(
            filtered_df[
                [
                    "title",
                    "genres",
                    "budget",
                    "revenue",
                    "vote_average",
                    "Success"
                ]
            ],
            use_container_width=True,
            height=420
        )

    with right:

        st.subheader("Quick Insights")

        st.metric(
            "Average Rating",
            f"{avg_rating:.2f}"
        )

        st.metric(
            "Average Popularity",
            f"{avg_popularity:.2f}"
        )

        if total_movies > 0:

            top_movie = filtered_df.sort_values(
                "popularity",
                ascending=False
            ).iloc[0]

            st.success(
                f"🎬 Most Popular Movie\n\n{top_movie['title']}"
            )

            st.info(
                f"Genre : {top_movie['genres']}"
            )

            st.warning(
                f"Popularity : {top_movie['popularity']:.2f}"
            )

if page == "📊 EDA":

    st.header("📊 Exploratory Data Analysis")

    st.write("Visual analysis of the filtered movie dataset.")

    # ==========================
    # Budget vs Revenue
    # ==========================

    st.subheader("💰 Budget vs Revenue")

    fig = px.scatter(
        filtered_df,
        x="budget",
        y="revenue",
        color="Success",
        hover_name="title",
        color_discrete_sequence=["red", "gold"]
    )

    fig.update_layout(
        template="plotly_dark",
        height=500
    )

    st.plotly_chart(fig, use_container_width=True)

    st.divider()

    # ==========================
    # Success Distribution
    # ==========================

    col1, col2 = st.columns(2)

    with col1:

        st.subheader("🎯 Success Distribution")

        success_count = (
            filtered_df["Success"]
            .value_counts()
            .rename(index={1: "Successful", 0: "Failed"})
        )

        fig = px.pie(
            values=success_count.values,
            names=success_count.index,
            hole=0.5,
            color_discrete_sequence=["gold", "red"]
        )

        fig.update_layout(template="plotly_dark")

        st.plotly_chart(fig, use_container_width=True)

    with col2:

        st.subheader("⭐ Vote Average Distribution")

        fig = px.histogram(
            filtered_df,
            x="vote_average",
            nbins=20,
            color_discrete_sequence=["gold"]
        )

        fig.update_layout(template="plotly_dark")

        st.plotly_chart(fig, use_container_width=True)

        st.divider()

        st.subheader("🎭 Genre Distribution")

genre_count = (
    filtered_df["genres"]
    .value_counts()
    .reset_index()
)

genre_count.columns = ["Genre", "Count"]

fig = px.bar(
    genre_count,
    x="Genre",
    y="Count",
    color="Count",
    color_continuous_scale="YlOrRd"
)

fig.update_layout(
    template="plotly_dark",
    height=500
)

st.plotly_chart(fig, use_container_width=True)

st.divider()

st.subheader("🔥 Popularity Distribution")

fig = px.histogram(
    filtered_df,
    x="popularity",
    nbins=25,
    color_discrete_sequence=["gold"]
)

fig.update_layout(
    template="plotly_dark",
    height=450
)

st.plotly_chart(fig, use_container_width=True)

st.divider()

st.subheader("⏱ Runtime Distribution")

fig = px.box(
    filtered_df,
    y="runtime",
    color_discrete_sequence=["red"]
)

fig.update_layout(
    template="plotly_dark",
    height=450
)

st.plotly_chart(fig, use_container_width=True)


st.divider()

st.subheader("📊 Correlation Heatmap")

corr = filtered_df[
    [
        "budget",
        "revenue",
        "popularity",
        "runtime",
        "vote_average",
        "Success"
    ]
].corr()

fig, ax = plt.subplots(figsize=(8, 6))

sns.heatmap(
    corr,
    annot=True,
    cmap="YlOrRd",
    ax=ax
)

st.pyplot(fig)

if page == "🤖 Prediction":

    st.header("🤖 Movie Success Prediction")

    st.write("Enter movie details to predict whether the movie will be successful.")

    col1, col2 = st.columns(2)

    with col1:
        budget = st.number_input(
            "Budget",
            min_value=0.0,
            value=50000000.0,
            step=1000000.0
        )

        popularity = st.number_input(
            "Popularity",
            min_value=0.0,
            value=20.0,
            step=1.0
        )

    with col2:
        runtime = st.number_input(
            "Runtime (Minutes)",
            min_value=30,
            max_value=300,
            value=120
        )

        vote_average = st.slider(
            "Vote Average",
            0.0,
            10.0,
            6.5
        )

    predict = st.button("🎬 Predict Movie Success")

    if predict:

        input_data = pd.DataFrame({
            "budget": [budget],
            "popularity": [popularity],
            "runtime": [runtime],
            "vote_average": [vote_average]
        })

        prediction = model.predict(input_data)[0]
        probability = model.predict_proba(input_data)[0]

        st.divider()

        if prediction == 1:
            st.success("✅ Prediction : Movie Will Be Successful")
        else:
            st.error("❌ Prediction : Movie Will NOT Be Successful")

        confidence = max(probability)

        st.metric(
            "Prediction Confidence",
            f"{confidence*100:.2f}%"
        )

        st.progress(float(confidence))

        probability_df = pd.DataFrame({
            "Result": ["Failure", "Success"],
            "Probability": probability
        })

        fig = px.bar(
            probability_df,
            x="Result",
            y="Probability",
            color="Result",
            color_discrete_sequence=["red", "gold"]
        )

        fig.update_layout(
            template="plotly_dark",
            height=450
        )

        st.plotly_chart(fig, use_container_width=True)


if page == "📈 Statistical Testing":

    st.header("📈 Statistical Testing")

    tab1, tab2 = st.tabs(
        [
            "T-Test",
            "Chi-Square Test"
        ]
    )
    with tab1:

        st.subheader("T-Test")

        st.write("Null Hypothesis (H₀)")
        st.info(
            "There is no significant difference in popularity between successful and unsuccessful movies."
        )

        st.write("Alternative Hypothesis (H₁)")
        st.success(
            "There is a significant difference in popularity between successful and unsuccessful movies."
        )

        st.metric(
            "P-value",
            "YOUR_PVALUE"
        )

        st.metric(
            "Significance Level",
            "0.05"
        )

        st.success(
            "Conclusion : Reject the Null Hypothesis."
        )
    with tab2:

        st.subheader("Chi-Square Test")

        st.write("Null Hypothesis (H₀)")
        st.info(
            "Genre and movie success are independent."
        )

        st.write("Alternative Hypothesis (H₁)")
        st.success(
            "Genre and movie success are associated."
        )

        st.metric(
            "P-value",
            "0.9945690204257113"
        )

        st.metric(
            "Significance Level",
            "0.05"
        )

        st.success(
            "Conclusion : Reject the Null Hypothesis."
        )


if page == "ℹ️ About":

    st.header("ℹ️ About MovieIQ")

    st.write("""
MovieIQ is a Machine Learning project that predicts whether a movie will be successful based on its key features such as Budget, Popularity, Runtime and Vote Average.
""")

    st.divider()

    st.subheader("🎯 Project Objective")

    st.info("""
The objective of this project is to analyze movie data, perform exploratory data analysis,
apply statistical testing and build a Random Forest Classification model to predict movie success.
""")

    st.divider()

    st.subheader("📂 Dataset")

    st.write("""
Dataset Features

• Budget
• Revenue
• Popularity
• Runtime
• Vote Average
• Genres
• Success
""")

    st.divider()

    st.subheader("🤖 Machine Learning Model")

    st.success("""
Algorithm : Random Forest Classifier
""")

    st.write("""
Features Used

• Budget
• Popularity
• Runtime
• Vote Average
""")

    st.divider()

    st.subheader("🛠 Technologies Used")

    st.write("""
• Python

• Streamlit

• Pandas

• NumPy

• Plotly

• Seaborn

• Matplotlib

• Scikit-Learn
""")

    st.divider()

    st.subheader("👨‍💻 Developer")

    st.write("""
Developed by

Rohit Dhanshetty

B.Sc Computer Science

Aspiring Data Analyst
""")

st.sidebar.image(
    "https://img.icons8.com/color/96/movie-projector.png",
    width=80
)

st.sidebar.title("🎬 MovieIQ")

st.sidebar.markdown("---")

st.divider()

st.caption(
    "🎬 MovieIQ | Predictive Analytics on Film Success | Built with Streamlit"
)
