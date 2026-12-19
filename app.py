"""
Streamlit Web App
Wind Turbine Blade Shape Optimizer
ML model for instant predictions, sweep data for analysis
"""

import streamlit as st
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib
import plotly.graph_objects as go
from turbine_anim import turbine_animation_html
from flow_maps import plot_flow_maps
import io
import os
import sys
from sklearn.ensemble import GradientBoostingRegressor
from scipy.interpolate import RectBivariateSpline
from sklearn.preprocessing import StandardScaler

matplotlib.rcParams["axes.unicode_minus"] = False
matplotlib.rcParams.update({
    "font.size": 12, "axes.labelsize": 12, "axes.titlesize": 14, "legend.fontsize": 11,
    "axes.grid": True, "grid.alpha": 0.3,
})

# Korean font setup
import matplotlib.font_manager as fm
import platform

if platform.system() == "Linux":
    # Streamlit Cloud (Linux) - use NanumGothic installed via packages.txt
    font_path = "/usr/share/fonts/truetype/nanum/NanumGothic.ttf"
    if os.path.exists(font_path):
        fm.fontManager.addfont(font_path)
        matplotlib.rcParams["font.family"] = "NanumGothic"
elif platform.system() == "Windows":
    matplotlib.rcParams["font.family"] = "Malgun Gothic"
elif platform.system() == "Darwin":
    matplotlib.rcParams["font.family"] = "AppleGothic"

SRC_DIR = os.path.dirname(os.path.abspath(__file__))
OUTPUT_DIR = SRC_DIR
sys.path.insert(0, SRC_DIR)

FEATURES = ["wind_speed_ms", "radius_m", "thickness", "camber", "twist_root_deg"]


@st.cache_data
def load_sweep_data():
    return pd.read_csv(os.path.join(OUTPUT_DIR, "sweep_results.csv"))


@st.cache_resource
def train_model():
    """CSV data -> train model on startup"""
    df = pd.read_csv(os.path.join(OUTPUT_DIR, "sweep_results.csv"))
    X = df[FEATURES].values
    y = df["cp"].values
    scaler = StandardScaler()
    X_s = scaler.fit_transform(X)
    model = GradientBoostingRegressor(n_estimators=200, max_depth=6, learning_rate=0.1, random_state=42)
    model.fit(X_s, y)
    return model, scaler


def predict_cp(model, scaler, wind_speed, radius, thickness, camber, twist_root):
    """ML model prediction (instant)"""
    X = np.array([[wind_speed, radius, thickness, camber, twist_root]])
    X_s = scaler.transform(X)
    return float(model.predict(X_s)[0])


def naca4_coords(max_camber, camber_pos, thickness, n_points=100):
    """NACA 4-digit airfoil coordinates"""
    x = (1 - np.cos(np.linspace(0, np.pi, n_points))) / 2

    # Thickness distribution
    yt = 5 * thickness * (
        0.2969 * np.sqrt(x) - 0.1260 * x - 0.3516 * x**2
        + 0.2843 * x**3 - 0.1015 * x**4
    )

    if max_camber == 0 or camber_pos == 0:
        xu, yu = x, yt
        xl, yl = x, -yt
    else:
        m, p = max_camber, camber_pos
        yc = np.where(x < p,
                      m / p**2 * (2 * p * x - x**2),
                      m / (1 - p)**2 * ((1 - 2 * p) + 2 * p * x - x**2))
        dyc = np.where(x < p,
                       2 * m / p**2 * (p - x),
                       2 * m / (1 - p)**2 * (p - x))
        theta = np.arctan(dyc)
        xu = x - yt * np.sin(theta)
        yu = yc + yt * np.cos(theta)
        xl = x + yt * np.sin(theta)
        yl = yc - yt * np.cos(theta)

    return xu, yu, xl, yl


def plot_cp_surface(df, ws):
    """Cp surface over twist x camber at one wind speed, other variables fixed at the best design."""
    sub = df[df["wind_speed_ms"] == ws]
    best = sub.loc[sub["cp"].idxmax()]
    sl = sub[(sub["radius_m"] == best["radius_m"]) & (sub["thickness"] == best["thickness"])]
    piv = sl.pivot(index="camber", columns="twist_root_deg", values="cp")
    tw, cb = piv.columns.values, piv.index.values * 100

    spline = RectBivariateSpline(cb, tw, piv.values, kx=3, ky=3)
    tw_f = np.linspace(tw.min(), tw.max(), 60)
    cb_f = np.linspace(cb.min(), cb.max(), 60)
    z = spline(cb_f, tw_f)
    tw_g, cb_g = np.meshgrid(tw, cb)

    fig = go.Figure()
    fig.add_trace(go.Surface(
        x=tw_f, y=cb_f, z=z, colorscale="Jet", opacity=0.95,
        colorbar=dict(title="Cp", len=0.7),
        contours=dict(z=dict(show=True, usecolormap=False, color="rgba(60,60,60,0.6)",
                             start=float(z.min()), end=float(z.max()),
                             size=float(z.max() - z.min()) / 12)),
        hovertemplate="비틀림 %{x:.1f}°<br>곡률 %{y:.1f}%<br>Cp %{z:.3f}<extra></extra>",
    ))
    fig.add_trace(go.Scatter3d(
        x=tw_g.ravel(), y=cb_g.ravel(), z=piv.values.ravel(), mode="markers",
        marker=dict(size=3, color="black"), name="BEM 계산값",
        hovertemplate="비틀림 %{x:.0f}°<br>곡률 %{y:.0f}%<br>Cp %{z:.3f}<extra></extra>",
    ))
    fig.add_trace(go.Scatter3d(
        x=[best["twist_root_deg"]], y=[best["camber"] * 100], z=[best["cp"]],
        mode="markers+text", marker=dict(size=9, color="red", symbol="diamond"),
        text=[f"최적 Cp {best['cp']:.3f}"], textposition="top center",
        textfont=dict(size=16, color="red"), name="최적 형상",
    ))
    fig.update_layout(
        title=dict(text=f"풍속 {ws:g} m/s · 날개 길이 {best['radius_m']:g} m · 두께 비율 {best['thickness']:g}"),
        scene=dict(
            xaxis_title="비틀림 각도 (deg)", yaxis_title="곡률 (%)", zaxis_title="Cp",
            aspectmode="manual", aspectratio=dict(x=1, y=1, z=0.6),
            camera=dict(eye=dict(x=-1.1, y=-1.35, z=0.8)),
        ),
        height=560, margin=dict(l=0, r=0, t=50, b=0),
        legend=dict(orientation="h", y=0.02),
    )
    return fig


def embed_html(html, height):
    # st.iframe replaces the deprecated components.html on newer Streamlit.
    if hasattr(st, "iframe"):
        st.iframe(html, height=height)
    else:
        import streamlit.components.v1 as components
        components.html(html, height=height)


@st.cache_data(show_spinner=False, max_entries=64)
def flow_maps_png(wind_speed, radius, thickness, camber, twist_root, tsr, cp):
    fig, wake_mean = plot_flow_maps(wind_speed, radius, thickness, camber, twist_root, tsr, cp)
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=110)
    plt.close(fig)
    return buf.getvalue(), float(wake_mean)


def estimate_power(cp, wind_speed, radius, rho=1.225):
    """P = Cp * 0.5 * rho * A * V^3"""
    A = np.pi * radius ** 2
    return cp * 0.5 * rho * A * wind_speed ** 3


LABELS = {
    "radius_m": "날개 길이 (m)",
    "thickness": "두께 비율",
    "camber": "곡률",
    "twist_root_deg": "비틀림 각도 (deg)",
    "optimal_tsr": "최적 TSR",
}
USER_COLOR, BEST_COLOR = "#2563eb", "#dc2626"

PAGE_CSS = """
<style>
  .block-container { padding-top: 2.2rem; max-width: 1300px; }
  h1 { font-size: 2rem !important; padding-bottom: 0.2rem !important; }
  [role="tab"] p { font-size: 1.02rem; font-weight: 600; }
  [data-testid="stMetricValue"] { font-size: 1.9rem; font-weight: 700; }
</style>
"""


def main():
    st.set_page_config(page_title="풍력 터빈 날개 형상 최적화", layout="wide")
    st.markdown(PAGE_CSS, unsafe_allow_html=True)

    model, scaler = train_model()
    df = load_sweep_data()

    st.title("풍력 터빈 날개 형상 최적화")
    st.caption(f"풍속에 따른 날개 형상별 효율 분석 및 최적 형상 추천 · "
               f"BEM 시뮬레이션 {len(df):,}건 + 머신러닝 예측")

    # --- 1. 입력 설정 ---
    sb = st.sidebar
    sb.header("1. 입력 설정")
    wind_speed = sb.slider("풍속 (m/s)", 4.0, 25.0, 10.0, 0.5, format="%.1f")
    sb.subheader("날개 형상")
    radius = sb.slider("날개 길이 (m)", 3.0, 7.0, 5.0, 0.5, format="%.1f")
    thickness = sb.slider("두께 비율", 0.09, 0.21, 0.15, 0.01,
                          help="날개 단면의 최대 두께 ÷ 단면 길이")
    camber = sb.slider("곡률", 0.0, 0.08, 0.04, 0.01,
                       help="날개 단면이 휘어진 정도 ÷ 단면 길이")
    twist_root = sb.slider("비틀림 각도 (deg)", 10.0, 30.0, 20.0, 1.0, format="%.0f",
                           help="날개 뿌리 쪽 비틀림 각도 (날개 끝은 2°로 고정)")

    user_cp = float(np.clip(predict_cp(model, scaler, wind_speed, radius, thickness, camber, twist_root),
                            0, 0.593))
    user_power = estimate_power(user_cp, wind_speed, radius)

    speeds = df["wind_speed_ms"].unique()
    ws_selected = speeds[np.argmin(np.abs(speeds - wind_speed))]
    sub = df[df["wind_speed_ms"] == ws_selected]
    best_row = sub.loc[sub["cp"].idxmax()]
    opt_power = estimate_power(best_row["cp"], ws_selected, best_row["radius_m"])
    ratio = user_cp / best_row["cp"] * 100

    dist = (((df["wind_speed_ms"] - wind_speed) / 21) ** 2
            + ((df["radius_m"] - radius) / 4) ** 2
            + ((df["thickness"] - thickness) / 0.12) ** 2
            + ((df["camber"] - camber) / 0.08) ** 2
            + ((df["twist_root_deg"] - twist_root) / 20) ** 2)
    user_tsr = float(df.loc[dist.idxmin(), "optimal_tsr"])

    # --- 핵심 수치 ---
    k1, k2, k3, k4 = st.columns(4)
    k1.metric("입력 형상 발전 효율", f"{user_cp * 100:.1f} %", border=True,
              help="출력계수 Cp. 이론 한계(베츠 한계)는 59.3 %입니다.")
    k2.metric("입력 형상 발전 출력", f"{user_power / 1000:.1f} kW", border=True)
    k3.metric(f"최적 형상 발전 효율 (풍속 {ws_selected:g} m/s)", f"{best_row['cp'] * 100:.1f} %", border=True,
              help="시뮬레이션 데이터에서 이 풍속에 효율이 가장 높았던 형상입니다.")
    k4.metric("최적 대비 달성률", f"{ratio:.1f} %", border=True)

    tab_shape, tab_result, tab_wind, tab_best, tab_data = st.tabs([
        "2. 날개 형상 시각화",
        "3. 시뮬레이션 결과",
        "4. 풍속별 발전 효율 비교",
        "5. 최적 형상 탐색 및 결과 비교",
        "6. 데이터 탐색",
    ])

    # === 2. 날개 형상 시각화 ===
    with tab_shape:
        maps_png, wake_mean = flow_maps_png(wind_speed, radius, thickness, camber,
                                            twist_root, user_tsr, user_cp)

        st.markdown("#### 터빈 작동 모습")
        embed_html(
            turbine_animation_html(naca4_coords, wind_speed, radius, thickness, camber,
                                   twist_root, user_cp, user_power, user_tsr,
                                   induction=(1 - wake_mean / wind_speed) / 2),
            height=610,
        )

        st.markdown("#### 풍속 분포")
        st.image(maps_png)
        st.caption("BEM으로 계산한 날개 위치별 감속률로 그린 풍속 분포입니다. (CFD 해석이 아닌 이론 모델)")

    # === 3. 시뮬레이션 결과 ===
    with tab_result:
        st.markdown(f"#### 입력 형상과 최적 형상 비교 (풍속 {ws_selected:g} m/s 기준)")
        left, right = st.columns([2, 3], gap="large")
        with left:
            st.markdown(f"""
| 항목 | 입력 형상 | 최적 형상 |
|---|---|---|
| 날개 길이 | {radius:g} m | {best_row['radius_m']:g} m |
| 두께 비율 | {thickness:g} | {best_row['thickness']:g} |
| 곡률 | {camber:g} | {best_row['camber']:g} |
| 비틀림 각도 | {twist_root:g}° | {best_row['twist_root_deg']:g}° |
| **발전 효율 (Cp)** | **{user_cp:.3f}** | **{best_row['cp']:.3f}** |
| **발전 출력** | **{user_power / 1000:.1f} kW** | **{opt_power / 1000:.1f} kW** |
""")
            st.info(f"입력 형상의 발전 효율은 최적 형상의 {ratio:.1f} %입니다. "
                    f"(Cp 차이 {user_cp - best_row['cp']:+.3f})")
        with right:
            st.markdown("**날개 단면 비교**")
            fig, ax = plt.subplots(figsize=(8, 3.6))
            for m, t, color, style, label in [
                (camber, thickness, USER_COLOR, "-", "입력 형상"),
                (best_row["camber"], best_row["thickness"], BEST_COLOR, "--", "최적 형상"),
            ]:
                xu, yu, xl, yl = naca4_coords(m, 0.4 if m > 0 else 0, t)
                ax.fill(np.concatenate([xu, xl[::-1]]), np.concatenate([yu, yl[::-1]]),
                        color=color, alpha=0.18)
                ax.plot(np.concatenate([xu, xl[::-1]]), np.concatenate([yu, yl[::-1]]),
                        style, color=color, linewidth=2.2, label=label)
            ax.set_xlim(-0.05, 1.05)
            ax.set_ylim(-0.2, 0.25)
            ax.set_aspect("equal")
            ax.set_xlabel("단면 길이 방향 (x/c)")
            ax.set_ylabel("두께 방향 (y/c)")
            ax.legend(loc="upper right")
            fig.tight_layout()
            st.pyplot(fig)
            plt.close(fig)
            st.caption("단면 길이를 1로 맞춰 그린 모양입니다. 실제 크기는 날개 길이에 비례합니다.")

    # === 4. 풍속별 발전 효율 비교 ===
    with tab_wind:
        st.markdown("#### 풍속에 따른 효율과 출력")
        v_range = np.arange(4, 25.5, 0.5)
        cp_vs_v = np.clip([predict_cp(model, scaler, v, radius, thickness, camber, twist_root)
                           for v in v_range], 0, 0.593)
        kw_vs_v = np.array([estimate_power(c, v, radius) for c, v in zip(cp_vs_v, v_range)]) / 1000

        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 4.4))
        for ax, y, y_now, ylabel, title in [
            (ax1, cp_vs_v, user_cp, "발전 효율 (Cp)", "발전 효율"),
            (ax2, kw_vs_v, user_power / 1000, "발전 출력 (kW)", "발전 출력"),
        ]:
            ax.plot(v_range, y, color=USER_COLOR, linewidth=2.2)
            ax.axvline(wind_speed, color=BEST_COLOR, linestyle="--", alpha=0.6)
            ax.scatter([wind_speed], [y_now], color=BEST_COLOR, s=90, zorder=5,
                       label=f"현재 풍속 {wind_speed:g} m/s")
            ax.set_xlabel("풍속 (m/s)")
            ax.set_ylabel(ylabel)
            ax.set_title(title, fontweight="bold")
            ax.legend()
        ax1.set_ylim(0, 0.6)
        fig.tight_layout()
        st.pyplot(fig)
        plt.close(fig)

        st.markdown(f"#### 설계 변수를 하나씩 바꿨을 때의 효율 (풍속 {wind_speed:g} m/s)")
        sweeps = [
            ("radius_m", np.arange(3, 7.25, 0.25), radius),
            ("thickness", np.arange(0.09, 0.215, 0.01), thickness),
            ("camber", np.arange(0.0, 0.0825, 0.005), camber),
            ("twist_root_deg", np.arange(10, 31, 1), twist_root),
        ]
        base = dict(radius_m=radius, thickness=thickness, camber=camber, twist_root_deg=twist_root)
        fig, axes = plt.subplots(1, 4, figsize=(15, 3.6), sharey=True)
        for ax, (name, values, now) in zip(axes, sweeps):
            cps = []
            for v in values:
                p = {**base, name: v}
                cps.append(np.clip(predict_cp(model, scaler, wind_speed, p["radius_m"], p["thickness"],
                                              p["camber"], p["twist_root_deg"]), 0, 0.593))
            ax.plot(values, cps, color=USER_COLOR, linewidth=2.2)
            ax.axvline(now, color=BEST_COLOR, linestyle="--", alpha=0.6)
            ax.set_xlabel(LABELS[name])
        axes[0].set_ylabel("발전 효율 (Cp)")
        fig.tight_layout()
        st.pyplot(fig)
        plt.close(fig)
        st.caption("나머지 변수는 현재 설정에 고정했습니다. 빨간 점선이 현재 설정입니다.")

    # === 5. 최적 형상 탐색 및 결과 비교 ===
    with tab_best:
        st.markdown(f"#### 효율 곡면과 최적점 (풍속 {ws_selected:g} m/s)")
        st.plotly_chart(plot_cp_surface(df, ws_selected), width="stretch", key="cp_surface")
        st.caption("날개 길이와 두께 비율은 최적값에 고정했습니다. 검은 점은 BEM 계산값, "
                   "곡면은 그 사이를 매끄럽게 이은 것입니다. 드래그하면 회전합니다.")

        st.markdown("#### 풍속별 최적 날개 형상")
        optimal = df.loc[df.groupby("wind_speed_ms")["cp"].idxmax()].reset_index(drop=True)
        table = pd.DataFrame({
            "풍속 (m/s)": optimal["wind_speed_ms"],
            "날개 길이 (m)": optimal["radius_m"],
            "두께 비율": optimal["thickness"],
            "곡률": optimal["camber"],
            "비틀림 각도 (deg)": optimal["twist_root_deg"],
            "최적 TSR": optimal["optimal_tsr"].round(1),
            "발전 효율 (Cp)": optimal["cp"].round(3),
            "발전 출력 (kW)": (optimal["power_W"] / 1000).round(1),
        })
        st.dataframe(table, width="stretch", hide_index=True, column_config={
            "풍속 (m/s)": st.column_config.NumberColumn(format="%d"),
            "날개 길이 (m)": st.column_config.NumberColumn(format="%.1f"),
            "두께 비율": st.column_config.NumberColumn(format="%.2f"),
            "곡률": st.column_config.NumberColumn(format="%.2f"),
            "비틀림 각도 (deg)": st.column_config.NumberColumn(format="%d"),
            "최적 TSR": st.column_config.NumberColumn(format="%.1f"),
            "발전 효율 (Cp)": st.column_config.NumberColumn(format="%.3f"),
            "발전 출력 (kW)": st.column_config.NumberColumn(format="%.1f"),
        })

        changing = [c for c in LABELS if optimal[c].nunique() > 1]
        fixed = [c for c in LABELS if optimal[c].nunique() == 1]
        if changing:
            st.markdown("#### 풍속에 따라 달라지는 최적 설계 변수")
            fig, axes = plt.subplots(1, len(changing), figsize=(15, 3.6), squeeze=False)
            for ax, c in zip(axes[0], changing):
                ax.plot(optimal["wind_speed_ms"], optimal[c], "o-", color=USER_COLOR,
                        markersize=7, linewidth=2.2)
                ax.set_xlabel("풍속 (m/s)")
                ax.set_ylabel(LABELS[c])
            fig.tight_layout()
            st.pyplot(fig)
            plt.close(fig)
        if fixed:
            st.caption("모든 풍속에서 같았던 변수: "
                       + ", ".join(f"{LABELS[c]} = {optimal[c].iloc[0]:g}" for c in fixed))

    # === 6. 데이터 탐색 ===
    with tab_data:
        st.markdown(f"#### 시뮬레이션 데이터 ({len(df):,}건)")
        f1, f2 = st.columns(2)
        ws_range = f1.slider("풍속 범위 (m/s)", float(speeds.min()), float(speeds.max()),
                             (float(speeds.min()), float(speeds.max())))
        cp_min = f2.slider("최소 발전 효율 (Cp)", 0.0, 0.6, 0.0, 0.01)

        filtered = df[df["wind_speed_ms"].between(*ws_range) & (df["cp"] >= cp_min)]
        st.caption(f"조건에 맞는 데이터: {len(filtered):,}건")
        st.dataframe(filtered, width="stretch", hide_index=True)
        st.download_button("CSV로 내려받기", filtered.to_csv(index=False).encode("utf-8-sig"),
                           "filtered_results.csv", "text/csv")


if __name__ == "__main__":
    main()
