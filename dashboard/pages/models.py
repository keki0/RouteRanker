"""Model lab: classifier comparison, validation, importance, prediction explorer."""
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from dashboard import ui
from routeranker.config import CLASS_COLORS, CLASS_ORDER


def render(ctx: dict):
    b, f = ctx["bundle"], ctx["features"]
    ui.panel("Model lab", "How well the models predict whether a route is underused, balanced or overcrowded.")
    if not b["xgboost_available"]:
        ui.note("XGBoost isn't installed in this environment, so a scikit-learn gradient-boosting model stands in for it. "
                "Run <code>pip install xgboost</code> and retrain to compare against real XGBoost.", warn=True)

    res = b["results"]
    rows = []
    for name, m in res.items():
        rows.append({"Model": name, "Accuracy (hold-out)": m["accuracy"], "Macro F1 (hold-out)": m["macro_f1"],
                     "Macro F1 (5-fold CV)": m["cv_macro_f1"].mean(),
                     "Macro F1 (unseen cities)": m["cross_city_macro_f1"].mean() if "cross_city_macro_f1" in m else float("nan")})
    cmp_df = pd.DataFrame(rows)
    best = b["best_model"]

    c = st.columns(4)
    mb = res[best]
    with c[0]:
        ui.kpi("Selected model", best.split(" (")[0], f"trained on {b['n_train']:,} routes · {b['n_cities']} cities", "#1F5FBF")
    with c[1]:
        ui.kpi("Hold-out accuracy", f"{mb['accuracy']:.0%}", "20% of routes never seen in training", "#1B998B")
    with c[2]:
        ui.kpi("Cross-validated F1", f"{mb['cv_macro_f1'].mean():.2f}", f"± {mb['cv_macro_f1'].std():.2f} across 5 folds", "#E8A200")
    with c[3]:
        cc = mb.get("cross_city_macro_f1")
        ui.kpi("F1 on unseen cities", f"{cc.mean():.2f}" if cc is not None else "n/a", "train on some cities, test on others", "#7B2CBF")

    st.write("")
    ui.panel("Model comparison")
    ui.show_df(cmp_df.round(3))

    pick = st.radio("Inspect model", list(res), index=list(res).index(best), horizontal=True)
    m = res[pick]
    l, r = st.columns(2)
    with l:
        ui.panel("Confusion matrix", "Rows are the true class, columns the predicted class (hold-out routes).")
        cm = m["confusion"]
        fig = px.imshow(cm, x=b["classes"], y=b["classes"], text_auto=True, color_continuous_scale=["#FFFFFF", "#1F5FBF"],
                        labels=dict(x="Predicted", y="Actual"))
        fig.update_coloraxes(showscale=False)
        ui.style(fig, 360)
        ui.show_plotly(fig, "m_cm")
        ui.show_df(m["per_class"].round(3))
    with r:
        ui.panel("What drives the prediction", "Share of the model's decisions attributable to each feature.")
        imp = m["importance"].head(12).iloc[::-1]
        fig = go.Figure(go.Bar(x=imp.importance, y=imp.feature, orientation="h", marker_color="#1F5FBF"))
        fig.update_xaxes(tickformat=".0%")
        ui.style(fig, 430)
        ui.show_plotly(fig, "m_imp")

    ui.note("The 'actual' class comes from the demand estimate (see About), and the classifier only sees schedule and "
            "network-structure features - not the load factors that define the label. If you have measured ridership, "
            "swap it in and the same pipeline learns from real labels.")

    ui.panel("Prediction explorer", "Out-of-fold predictions for the demo data, so numbers are not inflated by training on the same routes.")
    c1, c2 = st.columns([2, 1])
    classes = c1.multiselect("Predicted class", CLASS_ORDER, default=["Overcrowded"])
    conf = c2.slider("Minimum confidence", 0.0, 1.0, 0.5, 0.05)
    d = f[f.pred_class.isin(classes) & (f.confidence >= conf)].sort_values("confidence", ascending=False)
    show = pd.DataFrame({"City": d.city, "Route": d.route_short_name, "Predicted": d.pred_class,
                         "Estimated": d.performance_class, "Confidence (%)": (d.confidence * 100).round(0),
                         "Underutilised (%)": (d.prob_Underutilised * 100).round(0),
                         "Balanced (%)": (d.prob_Balanced * 100).round(0),
                         "Overcrowded (%)": (d.prob_Overcrowded * 100).round(0)})
    pc = {k: st.column_config.ProgressColumn(min_value=0, max_value=100, format="%.0f%%") for k in
          ["Confidence (%)", "Underutilised (%)", "Balanced (%)", "Overcrowded (%)"]}
    ui.show_df(show, height=360, column_config=pc)
