"""Dubai crash-rate explorer. Run with: streamlit run main.py"""

import pickle
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

HERE = Path(__file__).parent
BLUE, ORANGE, MUTED = "#257de0", "#f47230", "#b6d5f8"
DAY_TYPES = {"Weekday": 0, "Weekend": 1}

st.set_page_config(page_title="Dubai crash rates", page_icon="🚦", layout="wide")


@st.cache_resource
def load_model():
    with open(HERE / "crash_model.pkl", "rb") as f:
        return pickle.load(f)


@st.cache_data
def load_rates():
    return pd.read_csv(HERE / "rates.csv")


@st.cache_data
def predict(grid: pd.DataFrame) -> pd.DataFrame:
    """Add the model's crashes-per-hour estimate and 95% interval to each row.

    The model is log(rate) = intercept + area + hour + weekend. The first area
    and hour 0 are baselines, so they have no column of their own.
    """
    model = load_model()
    names = list(model.model.exog_names)
    position = {name: i for i, name in enumerate(names)}

    X = np.zeros((len(grid), len(names)))
    X[:, position["intercept"]] = 1
    X[:, position["weekend"]] = grid["weekend"]
    for row, (area, hour) in enumerate(zip(grid["area"], grid["hour"])):
        for name in (f"area[{area}]", f"hour[{hour}]"):
            if name in position:
                X[row, position[name]] = 1

    log_rate = X @ np.asarray(model.params)
    se = np.sqrt(np.einsum("ij,jk,ik->i", X, np.asarray(model.cov_params()), X))
    return grid.assign(
        rate=np.exp(log_rate),
        low=np.exp(log_rate - 1.96 * se),
        high=np.exp(log_rate + 1.96 * se),
    )


def clock(hour: int) -> str:
    return f"{hour:02d}:00"


def waiting_time(rate: float) -> str:
    hours = 1 / rate
    return f"{hours:,.1f} hours" if hours < 48 else f"{hours / 24:,.0f} days"


def fmt_rate(rate: float) -> str:
    return f"{rate:.3g}" if rate >= 0.001 else f"{rate:.6f}"


def fmt_chance(rate: float) -> str:
    chance = 1 - np.exp(-rate)
    return f"{chance:.1%}" if chance >= 0.001 else "under 0.1%"


def style(fig: go.Figure, height: int, x_title: str, y_title: str = "") -> go.Figure:
    fig.update_layout(
        height=height,
        margin=dict(l=10, r=30, t=30, b=10),
        xaxis_title=x_title,
        yaxis_title=y_title,
        legend=dict(orientation="h", y=1.02, yanchor="bottom", x=0),
        bargap=0.25,
    )
    return fig


def show(fig: go.Figure, key: str) -> None:
    st.plotly_chart(fig, key=key, config={"displayModeBar": False})


rates = load_rates()
areas = sorted(rates["area"].unique())
everything = predict(rates[["area", "hour", "weekend"]])

st.title("Dubai crash rates by area and hour")
st.write(
    "Pick a place and time to see how many crashes per hour the model expects there."
)

c1, c2, c3 = st.columns([2, 2, 1])
area = c1.selectbox("Area", areas, index=areas.index("Business Bay"))
hour = c2.slider("Hour of day", 0, 23, 17, format="%d:00")
day = c3.radio("Day type", list(DAY_TYPES), horizontal=True,
               help="Weekend means Saturday and Sunday.")

same_day = everything[everything["weekend"] == DAY_TYPES[day]]
now = same_day[same_day["hour"] == hour].sort_values("rate", ascending=False)
now = now.reset_index(drop=True)
rank = int(now.index[now["area"] == area][0]) + 1
pick = now.iloc[rank - 1]

tab_predict, tab_compare, tab_model = st.tabs(
    ["Prediction", "Compare areas", "How the model works"]
)

with tab_predict:
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Expected crashes per hour", fmt_rate(pick.rate))
    m2.metric("Average time between crashes", waiting_time(pick.rate),
              help="If this hour's rate held constantly: 1 ÷ rate.")
    m3.metric("Chance of at least one crash", fmt_chance(pick.rate),
              help="Within this one hour, from the Poisson distribution.")
    m4.metric("Rank among areas", f"{rank} of {len(areas)}",
              help="1 is the highest crash rate.")
    st.caption(
        f"95% interval for the rate: {fmt_rate(pick.low)} to {fmt_rate(pick.high)} crashes per hour."
    )
    if pick.high / pick.low > 4:
        st.warning(
            f"The estimate for {area} is very uncertain: the top of its interval is "
            f"{pick.high / pick.low:,.0f} times the bottom."
        )

    st.subheader(f"{area} through the day")
    fig = go.Figure()
    for label, color in (("Weekday", BLUE), ("Weekend", ORANGE)):
        line = everything[
            (everything["area"] == area) & (everything["weekend"] == DAY_TYPES[label])
        ].sort_values("hour")
        fig.add_scatter(
            x=line["hour"], y=line["rate"], name=label, mode="lines",
            line=dict(color=color, width=2),
            hovertemplate="%{y:.3g} crashes/hour",
        )
    fig.add_scatter(
        x=[hour], y=[pick.rate], mode="markers", showlegend=False, hoverinfo="skip",
        marker=dict(size=12, color=BLUE if day == "Weekday" else ORANGE,
                    line=dict(color="white", width=2)),
    )
    style(fig, 360, "Hour of day", "Crashes per hour")
    fig.update_layout(hovermode="x unified")
    fig.update_xaxes(tickvals=list(range(0, 24, 3)),
                     ticktext=[clock(h) for h in range(0, 24, 3)])
    fig.update_yaxes(rangemode="tozero")
    show(fig, "profile")

with tab_compare:
    st.subheader(f"Highest crash rates, {day.lower()} at {clock(hour)}")
    top_n = st.slider("Areas to show", 5, 30, 15)
    top = now.head(top_n)
    if rank > top_n:
        top = pd.concat([top, now.iloc[[rank - 1]]])
    fig = go.Figure(go.Bar(
        x=top["rate"], y=top["area"], orientation="h",
        marker=dict(color=[BLUE if a == area else MUTED for a in top["area"]],
                    cornerradius=4),
        customdata=top[["low", "high"]],
        hovertemplate="<b>%{y}</b><br>%{x:.3g} crashes/hour"
                      "<br>95% interval %{customdata[0]:.3g} to %{customdata[1]:.3g}"
                      "<extra></extra>",
    ))
    style(fig, 90 + 26 * len(top), "Expected crashes per hour")
    fig.update_yaxes(autorange="reversed", type="category")
    show(fig, "ranking")
    st.caption(
        f"{area} is in dark blue. The order of areas is the same at every hour, because "
        "the model gives every area the same daily pattern."
    )

    st.subheader("All areas")
    table = now.rename(columns={
        "area": "Area", "rate": "Crashes per hour",
        "low": "95% low", "high": "95% high",
    })[["Area", "Crashes per hour", "95% low", "95% high"]]
    st.dataframe(
        table, hide_index=True,
        column_config={
            c: st.column_config.NumberColumn(format="%.5f") for c in table.columns[1:]
        },
    )
    st.download_button("Download as CSV", table.to_csv(index=False).encode("utf-8-sig"),
                       "crash_rates.csv", "text/csv")

with tab_model:
    model = load_model()
    params = pd.Series(np.asarray(model.params), index=model.model.exog_names)
    weekend_change = np.exp(params["weekend"]) - 1

    st.subheader("A Poisson regression on crash counts")
    st.write(
        "The model predicts how many crashes to expect, adjusted for the number of hours "
        "observed. It multiplies three effects together: where, what time, and whether "
        "it is a weekend."
    )
    st.latex(r"\log(\text{crashes per hour}) = "
             r"\text{intercept} + \text{area} + \text{hour} + \text{weekend}")

    k1, k2, k3 = st.columns(3)
    k1.metric("Rows used for training", f"{int(model.nobs):,}")
    k2.metric("Coefficients", len(params))
    k3.metric("Weekend effect", f"{weekend_change:+.1%}",
              help="Change in crash rate compared with a weekday, at the same place and hour.")

    # Results from crash_model_training.ipynb
    st.subheader("Test on later data")
    st.write(
        "The model was trained on January 2025 to June 2026, then tested on July to "
        "December 2026, which it had not seen."
    )
    t1, t2, t3 = st.columns(3)
    t1.metric("Crashes predicted", "29,225")
    t2.metric("Crashes recorded", "28,910")
    t3.metric("Deviance explained", "22.3%",
              help="Improvement in Poisson deviance over using one average rate everywhere.")

    st.subheader("Effect of the hour")
    effect = np.exp([params.get(f"hour[{h}]", 0.0) for h in range(24)])
    fig = go.Figure(go.Bar(
        x=list(range(24)), y=effect, marker=dict(color=BLUE, cornerradius=4),
        hovertemplate="%{x}:00<br>%{y:.2f} × the midnight rate<extra></extra>",
    ))
    style(fig, 320, "Hour of day", "Multiple of the midnight rate")
    fig.update_xaxes(tickvals=list(range(0, 24, 3)),
                     ticktext=[clock(h) for h in range(0, 24, 3)])
    show(fig, "hours")

    st.subheader("What to keep in mind")
    st.markdown(
        "- **This is not risk per driver.** The model doesn't include traffic volume, so "
        "busy or large areas can rank high simply because more people drive there.\n"
        "- **Every area shares one daily pattern.** The model has no area-by-hour effects, "
        "so it can't show, for example, a nightlife area peaking later.\n"
        "- **Intervals may be too narrow.** They assume crash counts vary exactly as a "
        "Poisson distribution predicts, and real counts often vary more.\n"
        "- **Area names are approximate.** AI was used to turn crash coordinates into area "
        "names, and some points were matched to the nearest place."
    )
