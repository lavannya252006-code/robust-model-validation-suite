import streamlit as st
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import tensorflow as tf

from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (
    accuracy_score, precision_score,
    recall_score, f1_score, confusion_matrix
)

st.set_page_config(
    page_title="Model Validation Suite",
    page_icon="🧠",
    layout="wide"
)

st.title("🧠 Robust Model Validation Suite")
st.write(
    "An interactive deep learning project to study "
    "overfitting and regularization techniques."
)

st.sidebar.title("Project Navigation")
page = st.sidebar.radio(
    "Select Section",
    ["Overview", "Model Training", "Performance Analysis"]
)

@st.cache_resource(show_spinner=False)
def train_models():
    tf.keras.utils.set_random_seed(42)

    data = load_breast_cancer()
    X, y = data.data, data.target

    X_train, X_temp, y_train, y_temp = train_test_split(
        X, y, test_size=0.30, random_state=42, stratify=y
    )

    X_val, X_test, y_val, y_test = train_test_split(
        X_temp, y_temp, test_size=0.50,
        random_state=42, stratify=y_temp
    )

    scaler = StandardScaler()
    X_train = scaler.fit_transform(X_train)
    X_val = scaler.transform(X_val)
    X_test = scaler.transform(X_test)

    def create_model(kind):
        layers = [
            tf.keras.layers.Input(shape=(30,)),
            tf.keras.layers.Dense(64, activation="relu")
        ]

        if kind == "Dropout":
            layers.append(tf.keras.layers.Dropout(0.3))
        
        if kind == "L2":
            layers[-1] = tf.keras.layers.Dense(
                64, activation="relu",
                kernel_regularizer=tf.keras.regularizers.l2(0.01)
            )

        layers.append(tf.keras.layers.Dense(32, activation="relu"))

        if kind == "Dropout":
            layers.append(tf.keras.layers.Dropout(0.2))

        if kind == "L2":
            layers[-1] = tf.keras.layers.Dense(
                32, activation="relu",
                kernel_regularizer=tf.keras.regularizers.l2(0.01)
            )

        layers.append(tf.keras.layers.Dense(1, activation="sigmoid"))

        model = tf.keras.Sequential(layers)
        model.compile(
            optimizer="adam",
            loss="binary_crossentropy",
            metrics=["accuracy"]
        )
        return model

    models = {}
    histories = {}
    results = []

    for name in ["Baseline", "Dropout", "L2"]:
        model = create_model(name)

        history = model.fit(
            X_train, y_train,
            validation_data=(X_val, y_val),
            epochs=100,
            batch_size=32,
            verbose=0
        )

        predictions = (
            model.predict(X_test, verbose=0).ravel() >= 0.5
        ).astype(int)

        models[name] = model
        histories[name] = history

        results.append({
            "Model": name,
            "Test Loss": model.evaluate(
                X_test, y_test, verbose=0
            )[0],
            "Accuracy": accuracy_score(y_test, predictions) * 100,
            "Precision": precision_score(y_test, predictions) * 100,
            "Recall": recall_score(y_test, predictions) * 100,
            "F1 Score": f1_score(y_test, predictions) * 100
        })

    return histories, pd.DataFrame(results), models, X_test, y_test

if page == "Overview":
    st.header("Project Overview")
    st.write(
        "This project investigates how regularization "
        "improves neural network generalization."
    )

    col1, col2, col3 = st.columns(3)
    col1.metric("Dataset Records", "569")
    col2.metric("Input Features", "30")
    col3.metric("Models", "3")

    st.subheader("Regularization Techniques")
    st.write("**Baseline:** Neural network without regularization.")
    st.write("**Dropout:** Randomly disables neurons during training.")
    st.write("**L2:** Penalizes large model weights.")

    st.subheader("Dataset")
    st.write("Breast Cancer Wisconsin Diagnostic Dataset")

elif page == "Model Training":
    st.header("Train Neural Network Models")
    st.write("Train three models and compare their learning curves.")

    if st.button("🚀 Train All Models"):
        with st.spinner("Training models. Please wait..."):
            histories, results, models, X_test, y_test = train_models()
            st.session_state["histories"] = histories
            st.session_state["results"] = results
            st.session_state["models"] = models
            st.session_state["X_test"] = X_test
            st.session_state["y_test"] = y_test

        st.success("All three models trained successfully!")

    if "histories" in st.session_state:
        st.subheader("Training and Validation Loss")

        fig, ax = plt.subplots(figsize=(10, 5))

        for name, history in st.session_state["histories"].items():
            ax.plot(history.history["loss"], label=f"{name} Training")
            ax.plot(history.history["val_loss"], linestyle="--",
                    label=f"{name} Validation")

        ax.set_xlabel("Epochs")
        ax.set_ylabel("Loss")
        ax.set_title("Learning Curves")
        ax.legend()
        ax.grid(True)
        st.pyplot(fig)
        plt.close(fig)

        st.success("Learning curves generated.")

elif page == "Performance Analysis":
    st.header("Model Performance Analysis")

    if "results" not in st.session_state:
        st.info("Please train the models first in Model Training.")
    else:
        results = st.session_state["results"]

        st.subheader("Performance Comparison")
        st.dataframe(
            results.round(2),
            use_container_width=True,
            hide_index=True
        )

        st.subheader("Test Accuracy Comparison")

        fig, ax = plt.subplots(figsize=(8, 4))
        ax.bar(results["Model"], results["Accuracy"])
        ax.set_ylabel("Accuracy (%)")
        ax.set_ylim(0, 100)
        ax.set_title("Model Accuracy")
        st.pyplot(fig)
        plt.close(fig)

        st.subheader("Confusion Matrices")

        for name, model in st.session_state["models"].items():
            predictions = (
                model.predict(st.session_state["X_test"],
                               verbose=0).ravel() >= 0.5
            ).astype(int)

            st.write(f"**{name} Model**")
            st.write(
                confusion_matrix(
                    st.session_state["y_test"], predictions
                )
            )

        best = results.loc[results["Accuracy"].idxmax()]

        st.subheader("Best Model")
        st.success(
            f"{best['Model']} achieved the highest test accuracy "
            f"of {best['Accuracy']:.2f}%."
        )
if page == "Performance Analysis" and "results" in st.session_state:
    st.subheader("Project Findings and Conclusion")

    st.write("""
    This experiment compared three neural network models:
    Baseline, Dropout and L2 Regularization.

    The Baseline model achieved the highest test accuracy
    in this experiment. Dropout and L2 were also evaluated
    to understand how regularization affects model performance.

    The learning curves help us observe training and
    validation loss and identify possible overfitting.

    Regularization can help reduce overfitting and improve
    a model's ability to generalize to unseen data.

    **Conclusion:** Regularization is an important technique
    in deep learning. Its effectiveness depends on the dataset
    and model configuration.
    """)

st.sidebar.markdown("---")
st.sidebar.caption("Deep Learning Project | Viva College")
