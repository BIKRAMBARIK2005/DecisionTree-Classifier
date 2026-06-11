import streamlit as st
import numpy as np
import matplotlib.pyplot as plt

from sklearn.tree import DecisionTreeRegressor
from sklearn.model_selection import train_test_split
from sklearn.metrics import r2_score

# ---------------- TITLE ----------------

st.title("Decision Tree Regressor")

# ---------------- RANDOM NON-LINEAR DATASET ----------------

np.random.seed(42)

X = np.sort(5 * np.random.rand(150, 1), axis=0)

y = np.sin(X).ravel()

y += 0.2 * np.random.randn(150)

# ---------------- TRAIN TEST SPLIT ----------------

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

# ---------------- SIDEBAR ----------------

criterion = st.sidebar.selectbox(
    "Criterion",
    (
        "squared_error",
        "friedman_mse",
        "absolute_error"
    )
)

splitter = st.sidebar.selectbox(
    "Splitter",
    (
        "best",
        "random"
    )
)

max_depth = st.sidebar.number_input(
    "Max Depth",
    min_value=0,
    value=0,
    step=1
)

min_samples_split = st.sidebar.slider(
    "Min Samples Split",
    1,
    150,
    2
)

min_samples_leaf = st.sidebar.slider(
    "Min Samples Leaf",
    1,
    150,
    1
)

max_leaf_nodes = st.sidebar.number_input(
    "Max Leaf Nodes",
    min_value=0,
    value=0,
    step=1
)

min_impurity_decrease = st.sidebar.number_input(
    "Min Impurity Decrease",
    min_value=0.0,
    value=0.0,
    step=0.01
)

# ---------------- RUN BUTTON ----------------

run = st.sidebar.button("Run Algorithm")

# ---------------- MODEL ----------------

if run:

    regressor = DecisionTreeRegressor(
        criterion=criterion,
        splitter=splitter,
        max_depth=max_depth if max_depth > 0 else None,
        min_samples_split=min_samples_split,
        min_samples_leaf=min_samples_leaf,
        max_leaf_nodes=max_leaf_nodes if max_leaf_nodes > 0 else None,
        min_impurity_decrease=min_impurity_decrease,
        random_state=42
    )

    regressor.fit(X_train, y_train)

    # ---------------- PREDICTION ----------------

    y_pred = regressor.predict(X_test)

    score = r2_score(y_test, y_pred)

    st.write(f"## R2 Score: {score:.2f}")

    # ---------------- PLOT ----------------

    X_grid = np.arange(
        X.min(),
        X.max(),
        0.01
    )

    X_grid = X_grid.reshape(
        (len(X_grid), 1)
    )

    fig, ax = plt.subplots(
        figsize=(8, 6)
    )

    ax.scatter(
        X,
        y,
        color="yellow",
        edgecolor="black"
    )

    ax.plot(
        X_grid,
        regressor.predict(X_grid),
        color="blue"
    )

    ax.set_xlabel("X")

    ax.set_ylabel("Y")

    st.pyplot(fig)