import streamlit as st
import pandas as pd
import numpy as np
import joblib
import networkx as nx
import plotly.express as px
import plotly.graph_objects as go
from pathlib import Path

# ===================== PAGE CONFIGURATION =====================
st.set_page_config(
    page_title="Bitcoin Fraud Intelligence",
    page_icon="🔍",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ===================== CUSTOM DESIGN =====================
st.markdown("""
<style>
.stApp {
    background: linear-gradient(135deg, #0b1220 0%, #101a2d 100%);
    color: #e5e7eb;
}
[data-testid="stSidebar"] {
    background: #0b1322;
    border-right: 1px solid #263449;
}
[data-testid="stMetric"] {
    background: #172338;
    border: 1px solid #2b3b55;
    padding: 17px 18px;
    border-radius: 13px;
}
[data-testid="stMetricLabel"] { color: #a8b7cc; }
[data-testid="stMetricValue"] { color: #eaf4ff; }
h1, h2, h3 { color: #f1f5f9; }
.hero {
    padding: 22px 26px;
    border: 1px solid #2b3b55;
    border-radius: 16px;
    background: linear-gradient(110deg, #172943, #142033);
    margin-bottom: 20px;
}
.hero p { color: #b8c7da; margin-bottom: 0; }
.block-container { padding-top: 1.7rem; padding-bottom: 2rem; }
</style>
""", unsafe_allow_html=True)

# ===================== PROJECT PATHS =====================
BASE_DIR = Path(__file__).resolve().parent
DATASET_DIR = BASE_DIR / "elliptic_bitcoin_dataset"
MODEL_PATH = BASE_DIR / "expanded_xgb_model.pkl"
COLUMNS_PATH = BASE_DIR / "feature_columns.pkl"
GRAPH_FEATURES_PATH = BASE_DIR / "graph_features.pkl"
FEATURES_PATH = DATASET_DIR / "elliptic_txs_features.csv"
CLASSES_PATH = DATASET_DIR / "elliptic_txs_classes.csv"
EDGES_PATH = DATASET_DIR / "elliptic_txs_edgelist.csv"

# ===================== LOAD MODEL AND DATA =====================
@st.cache_resource
def load_model():
    return joblib.load(MODEL_PATH), joblib.load(COLUMNS_PATH)


@st.cache_data(show_spinner="Loading Elliptic transaction data...")
def load_data():
    features = pd.read_csv(FEATURES_PATH, header=None)
    expected = ["txId", "time_step"] + [
        f"feature_{i}" for i in range(1, 166)
    ]
    if features.shape[1] != len(expected):
        raise ValueError(
            f"Features file has {features.shape[1]} columns; "
            f"{len(expected)} were expected."
        )
    features.columns = expected
    features["txId"] = features["txId"].astype(str).str.strip()
    features["time_step"] = pd.to_numeric(
        features["time_step"], errors="coerce"
    )

    classes = pd.read_csv(
        CLASSES_PATH, header=None, names=["txId", "class"], dtype=str
    )
    classes = classes[
        classes["class"].astype(str).str.lower() != "class"
    ].copy()
    classes["txId"] = classes["txId"].astype(str).str.strip()
    classes["class"] = classes["class"].astype(str).str.strip().str.lower()

    graph_features = joblib.load(GRAPH_FEATURES_PATH).copy()
    graph_features["txId"] = (
        graph_features["txId"].astype(str).str.strip()
    )

    data = features.merge(
        graph_features, on="txId", how="left", validate="one_to_one"
    )
    data = data.merge(
        classes, on="txId", how="left", validate="one_to_one"
    )

    for col in ["in_degree", "out_degree", "pagerank"]:
        data[col] = pd.to_numeric(data[col], errors="coerce").fillna(0)

    edges = pd.read_csv(
        EDGES_PATH, header=None, names=["txId1", "txId2"], dtype=str
    )
    edges["txId1"] = edges["txId1"].astype(str).str.strip()
    edges["txId2"] = edges["txId2"].astype(str).str.strip()
    edges = edges[
        (edges["txId1"] != "txId1") & (edges["txId2"] != "txId2")
    ].copy()
    return data, edges


try:
    model, feature_columns = load_model()
    data, edges = load_data()
except FileNotFoundError as error:
    st.error(f"Required project file not found: {error}")
    st.info(
        "Check that app.py, the three .pkl files and the "
        "elliptic_bitcoin_dataset folder are in the same project folder."
    )
    st.stop()
except Exception as error:
    st.error(f"Could not load project data: {error}")
    st.exception(error)
    st.stop()

missing_columns = [
    col for col in feature_columns if col not in data.columns
]
if missing_columns:
    st.error(
        "Model input columns missing from merged data: "
        + ", ".join(map(str, missing_columns[:10]))
    )
    st.stop()

# ===================== HELPERS =====================
def class_name(value):
    value = str(value).lower()
    if value == "1":
        return "Illicit"
    if value == "2":
        return "Licit"
    return "Unknown"


def style_chart(fig, height=380):
    fig.update_layout(
        template="plotly_dark",
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font=dict(color="#dbe7f5"),
        margin=dict(l=20, r=20, t=55, b=20),
        legend_title_text="",
        height=height
    )
    return fig


def get_illicit_probability(model, X):
    probabilities = model.predict_proba(X)[0]
    classes = list(model.classes_)
    if 1 in classes:
        return float(probabilities[classes.index(1)])
    if "1" in classes:
        return float(probabilities[classes.index("1")])
    return float(probabilities[-1])


# ===================== SIDEBAR =====================
st.sidebar.markdown("## 🔍 Fraud Intelligence")
st.sidebar.caption("Bitcoin transaction analysis platform")
st.sidebar.divider()
page = st.sidebar.radio(
    "WORKSPACE",
    [
        "Dashboard Overview",
        "Transaction Prediction",
        "Transaction Network",
        "Fraud Investigation",
        "Explainable AI",
        "Model Analysis",
        "Investigation Report"
    ]
)
st.sidebar.divider()
st.sidebar.markdown("**Dataset snapshot**")
st.sidebar.metric("Transactions", f"{len(data):,}")
st.sidebar.metric("Relationships", f"{len(edges):,}")
st.sidebar.caption("Source: Elliptic Bitcoin Transaction Dataset")

# ===================== PAGE 1: DASHBOARD =====================
if page == "Dashboard Overview":
    st.markdown("""
    <div class="hero">
        <h1>Bitcoin Fraud Intelligence Dashboard</h1>
        <p>Explore transaction labels, temporal activity and graph-based
        transaction characteristics across the Elliptic dataset.</p>
    </div>
    """, unsafe_allow_html=True)

    min_step = int(data["time_step"].min())
    max_step = int(data["time_step"].max())
    f1, f2 = st.columns([2, 1])
    with f1:
        selected_steps = st.slider(
            "Filter by time-step range",
            min_value=min_step,
            max_value=max_step,
            value=(min_step, max_step)
        )
    with f2:
        selected_classes = st.multiselect(
            "Transaction classes",
            ["Illicit", "Licit", "Unknown"],
            default=["Illicit", "Licit", "Unknown"]
        )

    class_lookup = {
        "Illicit": "1", "Licit": "2", "Unknown": "unknown"
    }
    raw_classes = [class_lookup[x] for x in selected_classes]
    filtered = data[
        data["time_step"].between(*selected_steps) &
        data["class"].isin(raw_classes)
    ].copy()

    illicit = int((filtered["class"] == "1").sum())
    licit = int((filtered["class"] == "2").sum())
    unknown = int((filtered["class"] == "unknown").sum())

    st.markdown("### Dataset overview")
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Filtered transactions", f"{len(filtered):,}")
    c2.metric("Illicit transactions", f"{illicit:,}")
    c3.metric("Licit transactions", f"{licit:,}")
    c4.metric("Unknown transactions", f"{unknown:,}")

    if filtered.empty:
        st.warning("No transactions match the selected filters.")
    else:
        st.divider()
        chart1, chart2 = st.columns(2)
        with chart1:
            st.subheader("Transaction class distribution")
            counts = pd.DataFrame({
                "Class": ["Illicit", "Licit", "Unknown"],
                "Transactions": [illicit, licit, unknown]
            })
            counts = counts[counts["Transactions"] > 0]
            fig = px.pie(
                counts, names="Class", values="Transactions", hole=0.62,
                color="Class",
                color_discrete_map={
                    "Illicit": "#ef4444",
                    "Licit": "#22c55e",
                    "Unknown": "#64748b"
                }
            )
            fig.update_traces(textposition="inside", textinfo="percent+label")
            st.plotly_chart(style_chart(fig), width="stretch")

        with chart2:
            st.subheader("Transaction activity over time")
            time_counts = (
                filtered.groupby(["time_step", "class"])
                .size().reset_index(name="Transactions")
            )
            time_counts["Class"] = time_counts["class"].map({
                "1": "Illicit", "2": "Licit", "unknown": "Unknown"
            }).fillna("Unknown")
            fig = px.line(
                time_counts, x="time_step", y="Transactions",
                color="Class", markers=True,
                color_discrete_map={
                    "Illicit": "#ef4444",
                    "Licit": "#22c55e",
                    "Unknown": "#94a3b8"
                },
                labels={
                    "time_step": "Time step",
                    "Transactions": "Transaction count"
                }
            )
            st.plotly_chart(style_chart(fig), width="stretch")

        st.divider()
        st.subheader("Graph activity")
        g1, g2 = st.columns(2)
        with g1:
            fig = px.histogram(
                filtered, x="in_degree", nbins=35,
                color_discrete_sequence=["#38bdf8"],
                labels={"in_degree": "Incoming connections"}
            )
            fig.update_layout(title="Incoming connection distribution")
            st.plotly_chart(style_chart(fig, 320), width="stretch")
        with g2:
            fig = px.histogram(
                filtered, x="out_degree", nbins=35,
                color_discrete_sequence=["#a78bfa"],
                labels={"out_degree": "Outgoing connections"}
            )
            fig.update_layout(title="Outgoing connection distribution")
            st.plotly_chart(style_chart(fig, 320), width="stretch")

        st.divider()
        st.subheader("Transaction records")
        table = filtered[
            ["txId", "time_step", "class", "in_degree", "out_degree", "pagerank"]
        ].copy()
        table["class"] = table["class"].apply(class_name)
        st.dataframe(
            table.head(100), width="stretch", hide_index=True
        )
        st.caption(
            f"Showing up to 100 of {len(table):,} filtered transactions."
        )

# ===================== PAGE 2: PREDICTION =====================
elif page == "Transaction Prediction":
    st.markdown("## 🔎 Transaction Investigation")
    st.write(
        "Enter a transaction ID to obtain an XGBoost prediction and inspect "
        "its graph characteristics."
    )
    tx_id = st.text_input(
        "Bitcoin transaction ID",
        placeholder="Enter a transaction ID from the Elliptic dataset"
    )

    if st.button("Analyse transaction", type="primary"):
        selected_id = tx_id.strip()
        transaction = data[data["txId"] == selected_id]
        if not selected_id:
            st.warning("Please enter a transaction ID.")
        elif transaction.empty:
            st.error("Transaction ID was not found in the dataset.")
        else:
            transaction = transaction.iloc[[0]]
            X = transaction[feature_columns]
            try:
                prediction = model.predict(X)[0]
                probability = get_illicit_probability(model, X)
            except Exception as error:
                st.error(f"Prediction failed: {error}")
                st.stop()

            st.divider()
            st.subheader("Model assessment")
            r1, r2, r3 = st.columns(3)
            predicted_illicit = str(prediction) in ["1", "1.0"]
            r1.metric(
                "Predicted class",
                "ILLICIT" if predicted_illicit else "LICIT"
            )
            r2.metric("Illicit probability", f"{probability * 100:.2f}%")
            r3.metric("Time step", int(transaction["time_step"].iloc[0]))
            st.progress(min(max(probability, 0.0), 1.0))

            if probability >= 0.70:
                st.error("Higher model-estimated illicit probability")
            elif probability >= 0.40:
                st.warning("Intermediate model-estimated illicit probability")
            else:
                st.success("Lower model-estimated illicit probability")

            st.caption(
                "This is the model's estimated probability for class 1, "
                "not a guarantee that a transaction is fraudulent."
            )
            st.divider()
            st.subheader("Transaction graph characteristics")
            a, b, c = st.columns(3)
            a.metric("In-degree", f"{int(transaction['in_degree'].iloc[0]):,}")
            b.metric("Out-degree", f"{int(transaction['out_degree'].iloc[0]):,}")
            c.metric("PageRank", f"{float(transaction['pagerank'].iloc[0]):.8f}")

            original = class_name(transaction["class"].iloc[0])
            st.info(f"Original Elliptic dataset label: **{original}**")
            st.caption(
                "The original dataset label is a reference label, separate "
                "from the model prediction."
            )
            with st.expander("View model input features"):
                st.dataframe(
                    X.T.rename(columns={X.index[0]: "Value"}),
                    width="stretch"
                )

# ===================== PAGE 3: NETWORK =====================
elif page == "Transaction Network":
    st.markdown("## 🌐 Transaction Network Explorer")
    st.write(
        "Inspect direct incoming and outgoing transaction relationships "
        "for a selected transaction."
    )
    network_tx_id = st.text_input(
        "Transaction ID to explore",
        key="network_transaction_id",
        placeholder="Enter a transaction ID"
    )
    max_neighbors = st.slider(
        "Maximum connected transactions to display",
        5, 50, 20
    )

    if st.button("Explore transaction network", type="primary"):
        selected_id = network_tx_id.strip()
        if not selected_id:
            st.warning("Please enter a transaction ID.")
        elif selected_id not in set(data["txId"]):
            st.error("Transaction ID was not found in the dataset.")
        else:
            with st.spinner("Finding connected transactions..."):
                graph = nx.from_pandas_edgelist(
                    edges, source="txId1", target="txId2",
                    create_using=nx.DiGraph()
                )
                if selected_id not in graph:
                    st.info("This transaction has no recorded edge connections.")
                else:
                    incoming = list(graph.predecessors(selected_id))
                    outgoing = list(graph.successors(selected_id))
                    neighbors = list(dict.fromkeys(incoming + outgoing))
                    neighbors = neighbors[:max_neighbors]

                    if not neighbors:
                        st.info("No direct connected transactions were found.")
                    else:
                        subgraph = graph.subgraph(
                            [selected_id] + neighbors
                        ).copy()
                        labels = data.set_index("txId")["class"].to_dict()
                        positions = nx.spring_layout(
                            subgraph, seed=42, k=0.8
                        )

                        edge_x, edge_y = [], []
                        for source, target in subgraph.edges():
                            x0, y0 = positions[source]
                            x1, y1 = positions[target]
                            edge_x.extend([x0, x1, None])
                            edge_y.extend([y0, y1, None])

                        edge_trace = go.Scatter(
                            x=edge_x, y=edge_y, mode="lines",
                            line=dict(width=1.2, color="#64748b"),
                            hoverinfo="none"
                        )
                        node_x, node_y, node_text, node_colors = [], [], [], []
                        for node in subgraph.nodes():
                            x, y = positions[node]
                            node_x.append(x)
                            node_y.append(y)
                            original = class_name(labels.get(node, "unknown"))
                            node_text.append(
                                f"Transaction: {node}<br>Original label: {original}"
                            )
                            if node == selected_id:
                                node_colors.append("#f59e0b")
                            elif str(labels.get(node)) == "1":
                                node_colors.append("#ef4444")
                            elif str(labels.get(node)) == "2":
                                node_colors.append("#22c55e")
                            else:
                                node_colors.append("#94a3b8")

                        node_trace = go.Scatter(
                            x=node_x, y=node_y, mode="markers",
                            marker=dict(
                                size=18, color=node_colors,
                                line=dict(width=1, color="#e2e8f0")
                            ),
                            text=node_text, hoverinfo="text"
                        )
                        fig = go.Figure(data=[edge_trace, node_trace])
                        fig.update_layout(
                            title="Direct transaction connections",
                            showlegend=False,
                            xaxis=dict(visible=False),
                            yaxis=dict(visible=False)
                        )
                        st.plotly_chart(
                            style_chart(fig, 620), width="stretch"
                        )

                        n1, n2, n3 = st.columns(3)
                        n1.metric("Incoming links", len(incoming))
                        n2.metric("Outgoing links", len(outgoing))
                        n3.metric("Displayed neighbors", len(neighbors))
                        st.caption(
                            "Orange = selected | Red = originally illicit | "
                            "Green = originally licit | Gray = unknown. "
                            "Colors show original dataset labels, not predictions."
                        )


# ===================== PAGE 4: FRAUD INVESTIGATION =====================
elif page == "Fraud Investigation":
    st.markdown("## 🕸️ Multi-hop Fraud Investigation")
    st.write("Explore a transaction's neighborhood across multiple relationship levels.")
    tx = st.text_input("Transaction ID", key="multihop_tx")
    hops = st.slider("Relationship depth (hops)", 1, 3, 2)
    limit = st.slider("Maximum nodes to display", 10, 150, 60)
    if st.button("Investigate graph", type="primary"):
        tx = tx.strip()
        if tx not in set(data["txId"]):
            st.error("Enter a valid transaction ID from the dataset.")
        else:
            with st.spinner("Exploring connected transactions..."):
                graph = nx.from_pandas_edgelist(
                    edges, source="txId1", target="txId2",
                    create_using=nx.DiGraph()
                )
                if tx not in graph:
                    st.info("No graph relationships are recorded for this transaction.")
                else:
                    distances = nx.single_source_shortest_path_length(
                        graph.to_undirected(), tx, cutoff=hops
                    )
                    chosen = list(distances.keys())[:limit]
                    sub = graph.subgraph(chosen).copy()
                    pos = nx.spring_layout(sub, seed=21)
                    ex, ey = [], []
                    for u, v in sub.edges():
                        ex += [pos[u][0], pos[v][0], None]
                        ey += [pos[u][1], pos[v][1], None]
                    edge_trace = go.Scatter(x=ex, y=ey, mode="lines",
                        line=dict(color="#64748b", width=1), hoverinfo="none")
                    label_map = data.set_index("txId")["class"].to_dict()
                    nx_, ny_, texts, colors = [], [], [], []
                    for node in sub.nodes():
                        nx_.append(pos[node][0]); ny_.append(pos[node][1])
                        lab = class_name(label_map.get(node, "unknown"))
                        texts.append(f"Transaction: {node}<br>Dataset label: {lab}<br>Hops: {distances[node]}")
                        colors.append("#f59e0b" if node == tx else
                                      "#ef4444" if lab == "Illicit" else
                                      "#22c55e" if lab == "Licit" else "#94a3b8")
                    nodes = go.Scatter(x=nx_, y=ny_, mode="markers",
                        marker=dict(size=13, color=colors, line=dict(width=1,color="#e2e8f0")),
                        text=texts, hoverinfo="text")
                    fig = go.Figure([edge_trace, nodes])
                    fig.update_layout(showlegend=False, xaxis_visible=False, yaxis_visible=False)
                    st.plotly_chart(style_chart(fig, 600), width="stretch")
                    st.metric("Transactions explored", len(chosen))
                    summary = pd.DataFrame({"txId": chosen,
                        "Hops from selected": [distances[n] for n in chosen],
                        "Dataset label": [class_name(label_map.get(n, "unknown")) for n in chosen]})
                    st.dataframe(summary, width="stretch", hide_index=True)
                    st.caption("Node colors represent original dataset labels, not model predictions. The graph is directed; hop distance is calculated on an undirected view to inspect relationships in either direction.")

# ===================== PAGE 5: EXPLAINABLE AI =====================
elif page == "Explainable AI":
    st.markdown("## 🧠 Explainable AI – Feature Importance")
    st.write("Inspect which input features influence the trained XGBoost model globally and for an individual transaction.")
    if not hasattr(model, "feature_importances_"):
        st.warning("The loaded model does not expose feature_importances_.")
    else:
        importance = pd.DataFrame({
            "Feature": feature_columns,
            "Importance": model.feature_importances_
        }).sort_values("Importance", ascending=False)
        top_n = st.slider("Number of top features", 5, 30, 15)
        fig = px.bar(importance.head(top_n).sort_values("Importance"),
                     x="Importance", y="Feature", orientation="h",
                     title=f"Top {top_n} XGBoost feature importances")
        st.plotly_chart(style_chart(fig, 520), width="stretch")
        st.caption("These are model-level split/gain importance scores exposed by the saved XGBoost estimator. They are not causal explanations or SHAP values.")
        explain_id = st.text_input("Transaction ID for feature profile", key="explain_tx")
        if st.button("Show transaction feature profile"):
            row = data[data["txId"] == explain_id.strip()]
            if row.empty:
                st.error("Transaction ID not found.")
            else:
                values = row.iloc[0][feature_columns].astype(float)
                profile = pd.DataFrame({"Feature": feature_columns, "Value": values.values})
                profile = profile.merge(importance, on="Feature", how="left")
                profile = profile.sort_values("Importance", ascending=False).head(top_n)
                st.dataframe(profile, width="stretch", hide_index=True)
                st.caption("The table combines the transaction's raw feature values with global model importance. It does not claim per-record attribution.")

# ===================== LIVE TEST EVALUATION =====================
elif page == "Model Analysis":
    st.markdown("## 📈 Model Performance Analysis")
    st.write("Historical model comparison results are shown below. A separate live evaluation is computed for the saved expanded XGBoost model on known transactions from time steps 39–49.")
    results = pd.DataFrame({
        "Model": ["Logistic Regression", "Random Forest", "XGBoost", "GCN", "Hybrid GCN + XGBoost"],
        "Precision": [0.1243, 0.9883, 0.6967, 0.2021, 0.6696],
        "Recall": [0.9205, 0.5900, 0.6471, 0.6109, 0.6360],
        "F1 Score": [0.2190, 0.7389, 0.6710, 0.3037, 0.6524],
        "Average Precision": [0.1739, 0.6977, 0.6983, 0.3030, 0.6831],
        "Accuracy": [0.6193, 0.9758, 0.9632, 0.8376, 0.9607]
    })
    st.subheader("Historical model comparison")
    st.dataframe(results.style.format({c:"{:.4f}" for c in results.columns if c != "Model"}), width="stretch", hide_index=True)
    metric = st.selectbox("Historical metric", ["F1 Score", "Precision", "Recall", "Average Precision", "Accuracy"])
    fig = px.bar(results.sort_values(metric, ascending=False), x="Model", y=metric, color=metric, text_auto=".3f", color_continuous_scale="Teal")
    fig.update_layout(yaxis_range=[0,1])
    st.plotly_chart(style_chart(fig, 400), width="stretch")
    st.warning("Historical comparison values are recorded experiment results; they are not recomputed here.")
    test = data[data["time_step"].between(39,49) & data["class"].isin(["1","2"])].copy()
    if not test.empty:
        from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, average_precision_score, confusion_matrix
        st.subheader("Live evaluation – saved expanded XGBoost")
        try:
            X_test = test[feature_columns]
            y_test = (test["class"] == "1").astype(int)
            # Select the probability column corresponding to encoded illicit class 1.
            class_list = list(model.classes_)
            positive_index = class_list.index(1) if 1 in class_list else class_list.index("1")
            probs = model.predict_proba(X_test)[:, positive_index]
            preds = (probs >= 0.5).astype(int)
            m1,m2,m3,m4,m5 = st.columns(5)
            m1.metric("Test transactions", f"{len(test):,}")
            m2.metric("Accuracy", f"{accuracy_score(y_test,preds):.3f}")
            m3.metric("Precision", f"{precision_score(y_test,preds,zero_division=0):.3f}")
            m4.metric("Recall", f"{recall_score(y_test,preds,zero_division=0):.3f}")
            m5.metric("F1 score", f"{f1_score(y_test,preds,zero_division=0):.3f}")
            st.metric("Average precision (PR-AUC)", f"{average_precision_score(y_test,probs):.4f}")
            cm = confusion_matrix(y_test,preds,labels=[0,1])
            cmfig = px.imshow(cm, text_auto=True, x=["Predicted licit","Predicted illicit"], y=["Actual licit","Actual illicit"], color_continuous_scale="Blues", title="Confusion matrix")
            st.plotly_chart(style_chart(cmfig,400), width="stretch")
            st.caption("Evaluation uses labelled transactions from time steps 39–49. The saved graph features were computed from the full transaction graph in the notebook, so graph-feature construction may include structural information beyond the training period. Treat these metrics as an exploratory holdout evaluation, not a leakage-free benchmark.")
        except Exception as error:
            st.error(f"Live evaluation could not be completed: {error}")
    else:
        st.info("No labelled transactions were found in time steps 39–49.")

# ===================== INVESTIGATION REPORT =====================
elif page == "Investigation Report":
    st.markdown("## 📄 Transaction Investigation Report")
    report_id = st.text_input("Transaction ID", key="report_tx")
    if st.button("Generate report", type="primary"):
        row = data[data["txId"] == report_id.strip()]
        if row.empty:
            st.error("Transaction ID not found.")
        else:
            row = row.iloc[[0]]
            X = row[feature_columns]
            pred = model.predict(X)[0]
            classes_ = list(model.classes_)
            pos_idx = classes_.index(1) if 1 in classes_ else classes_.index("1")
            prob = float(model.predict_proba(X)[0, pos_idx])
            label = "Illicit" if int(pred) == 1 else "Licit"
            original = class_name(row["class"].iloc[0])
            report = pd.DataFrame([{
                "Transaction ID": report_id.strip(),
                "Time step": int(row["time_step"].iloc[0]),
                "Model prediction": label,
                "Estimated illicit probability": round(prob,6),
                "Risk band": "High" if prob >= .70 else "Medium" if prob >= .40 else "Low",
                "Original dataset label": original,
                "In-degree": int(row["in_degree"].iloc[0]),
                "Out-degree": int(row["out_degree"].iloc[0]),
                "PageRank": float(row["pagerank"].iloc[0])
            }])
            st.dataframe(report, width="stretch", hide_index=True)
            st.download_button("Download CSV report", report.to_csv(index=False).encode("utf-8"), file_name=f"transaction_{report_id.strip()}_investigation.csv", mime="text/csv")
            st.caption("The report contains a model assessment, not a definitive finding of criminal activity. Unknown original labels remain unknown.")

# ===================== FOOTER =====================
st.divider()
st.caption(
    "Bitcoin Fraud Intelligence | Elliptic Bitcoin Transaction Dataset | "
    "Machine Learning • Graph Analytics"
)
