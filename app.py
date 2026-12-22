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
from flow_maps import plot_flow_maps, WakeField
import blade_config as cfg
import base64
import io
import os
import sys
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from scipy.interpolate import RectBivariateSpline
from sklearn.preprocessing import PolynomialFeatures, StandardScaler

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
CP_TIE = 0.003  # Cp differences below the model's mean error are treated as a tie


@st.cache_data
def load_sweep_data():
    return pd.read_csv(cfg.CSV_PATH)


def radius_range():
    r = load_sweep_data()["radius_m"]
    return float(r.min()), float(r.max())


def _new_model():
    # Polynomial regression: smooth between the simulated grid points (a tree model gives stair-steps there).
    return make_pipeline(StandardScaler(), PolynomialFeatures(4), Ridge(alpha=1e-3))


@st.cache_resource
def train_model():
    """Fit the Cp model on the BEM sweep; accuracy is measured on a 20 % hold-out first."""
    df = load_sweep_data()
    X, y = df[FEATURES].values, df["cp"].values
    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.2, random_state=42)
    pred = _new_model().fit(X_tr, y_tr).predict(X_te)
    metrics = {"r2": float(r2_score(y_te, pred)),
               "mae_pp": float(mean_absolute_error(y_te, pred) * 100),
               "n_train": len(y_tr), "n_test": len(y_te)}
    return _new_model().fit(X, y), metrics


def cp_many(model, X):
    """Predicted Cp for rows of [wind speed, length, thickness, camber, root twist]."""
    return np.clip(model.predict(np.asarray(X, dtype=float)), 0, 0.593)


@st.cache_resource
def candidate_shapes():
    """Every shape the input card can express (same steps as the inputs)."""
    r_min, r_max = radius_range()
    axes = (np.arange(r_min, r_max + 0.01, 0.5), np.arange(9, 22) / 100, np.arange(0, 9) / 100, np.arange(10, 31.0))
    return np.array(np.meshgrid(*axes, indexing="ij")).reshape(4, -1).T


@st.cache_data(show_spinner=False, max_entries=128)
def best_shape(wind_speed):
    """Best shape at exactly this wind speed.

    Highest predicted Cp; shapes within the model's mean error (0.3 %p) of the top count as tied,
    and among those the one with the largest output wins, so the pick never produces less power
    than an equally efficient shape.
    """
    model, _ = train_model()
    shapes = candidate_shapes()
    cp = cp_many(model, np.column_stack([np.full(len(shapes), wind_speed), shapes]))
    tied = np.flatnonzero(cp >= cp.max() - CP_TIE)
    i = int(tied[np.argmax(cp[tied] * shapes[tied, 0] ** 2)])
    r, t, c, tw = shapes[i]
    return {"radius_m": float(r), "thickness": float(t), "camber": float(c),
            "twist_root_deg": float(tw), "cp": float(cp[i]), "cp_max": float(cp.max())}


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
        title=dict(text=f"풍속 {ws:g} m/s · 날개 길이 {best['radius_m']:g} m · 두께 비율 {best['thickness'] * 100:.0f} %"),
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


PLOT_VARS = {
    "radius_m": ("날개 길이 (m)", 1),
    "thickness": ("두께 비율 (%)", 100),
    "camber": ("곡률 정도 (%)", 100),
    "twist_root_deg": ("비틀림 각도 (°)", 1),
    "optimal_tsr": ("최적 TSR", 1),
}
DATA_COLUMNS = {
    "wind_speed_ms": "풍속 (m/s)", "radius_m": "날개 길이 (m)", "thickness": "두께 비율",
    "camber": "곡률", "twist_root_deg": "비틀림 각도 (°)", "optimal_tsr": "최적 TSR",
    "cp": "출력계수 Cp", "power_W": "출력 (W)", "torque_Nm": "토크 (N·m)",
    "thrust_N": "추력 (N)", "rpm": "회전수 (rpm)", "ct": "추력계수 Ct",
}
LABELS = {
    "radius_m": "날개 길이 (m)",
    "thickness": "두께 비율",
    "camber": "곡률",
    "twist_root_deg": "비틀림 각도 (deg)",
    "optimal_tsr": "최적 TSR",
}
USER_COLOR, BEST_COLOR = "#2f7de1", "#f28c28"

PAGE_CSS = """
<style>
  .stApp { background: #f2f5fa; }
  [data-testid="stHeader"] { display: none; }
  .block-container { padding-top: 1.1rem; padding-bottom: 2rem; max-width: 1560px; }
  [data-testid="stWidgetLabel"] p { font-size: 0.98rem; font-weight: 600; color: #1b2a41; }
  [data-testid="stNumberInput"] input { font-size: 1.05rem; font-weight: 600; background: #fff; }
  [data-testid="stNumberInput"] [data-baseweb="input"] { border: 1px solid #c9d6ea; }
  .st-key-card_visual, .st-key-card_compare { min-height: 452px; }
  .st-key-card_result, .st-key-card_best { min-height: 416px; }
  .group-label { font-weight: 700; color: #1f6fd6; font-size: 0.9rem; border-top: 1px solid #e3eaf5;
                 padding-top: 12px; margin: 4px 0 8px; }
  .app-header { background: #1e3557; color: #fff; border-radius: 8px; padding: 14px 24px;
                display: flex; align-items: center; gap: 16px; margin-bottom: 4px; }
  .app-header .t { font-size: 1.6rem; font-weight: 700; letter-spacing: -0.01em; }
  [class*="st-key-card"] { background: #fff; border: 1px solid #d3dff0 !important; border-radius: 8px; }
  .card-title { font-size: 1.2rem; font-weight: 700; color: #1b2a41; border-bottom: 1px solid #e3eaf5;
                padding-bottom: 8px; margin-bottom: 2px; }
  .card-title small { font-size: 0.85rem; font-weight: 400; color: #5b6b85; margin-left: 6px; }
  .sub-title { font-weight: 700; color: #1b2a41; margin: 2px 0 0 4px; }
  [role="tab"] p { font-size: 1.1rem; font-weight: 700; }

  .shape-row { display: flex; gap: 14px; flex-wrap: wrap; }
  .shape-card { flex: 1 1 260px; border: 1px solid #dfe7f3; border-radius: 8px; padding: 10px 12px; }
  .shape-card.best { border: 1.5px solid #6ea5ea; background: #f7faff; }
  .shape-head { font-weight: 700; color: #1b2a41; margin-bottom: 8px; }
  .shape-head span { font-weight: 400; font-size: 0.82rem; color: #5b6b85; }
  .shape-body { display: flex; gap: 12px; align-items: stretch; }
  .shape-body img { width: 78px; border: 1px solid #e3eaf5; border-radius: 6px; background: #fff; object-fit: contain; }
  .shape-right { flex: 1; display: flex; flex-direction: column; gap: 8px; }
  table.spec { width: 100%; border-collapse: collapse; font-size: 0.95rem; }
  table.spec td { border: 1px solid #e3eaf5; padding: 5px 9px; color: #1b2a41; white-space: nowrap; }
  table.spec td:first-child { color: #5b6b85; }
  table.spec td:last-child { text-align: center; font-weight: 700; }
  .eff { background: #f1f6fd; border: 1px solid #dbe6f6; border-radius: 6px; padding: 8px 12px; }
  .eff-k { font-size: 0.85rem; font-weight: 700; color: #1b2a41; }
  .eff-v { font-size: 1.9rem; font-weight: 700; color: #1f6fd6; line-height: 1.25; }
  .eff-s { font-size: 0.8rem; color: #5b6b85; }

  .best-msg { background: #eef4fc; border-radius: 8px; padding: 14px 16px; display: flex; gap: 16px;
              align-items: center; color: #1b2a41; line-height: 1.75; font-size: 1.02rem; }
  .best-msg b { color: #1f6fd6; }
  .cmp-title { font-weight: 700; color: #1b2a41; margin: 12px 0 6px 2px; }
  .cmp-row { display: flex; gap: 8px; }
  .cmp { flex: 1; background: #f4f8fd; border-radius: 6px; padding: 10px 8px; text-align: center; }
  .cmp .k { font-size: 0.86rem; font-weight: 700; color: #1b2a41; }
  .cmp .v { font-size: 1.5rem; font-weight: 700; color: #1b2a41; }
  .cmp.diff .k { color: #1f6fd6; font-weight: 500; }
  .cmp-note { font-size: 0.82rem; color: #5b6b85; margin: 8px 2px 0; }
  .model-box { font-size: 0.9rem; color: #1b2a41; line-height: 1.7; }
  .model-box .k { color: #5b6b85; font-size: 0.82rem; }
  .model-box > div { margin-bottom: 6px; }
  .model-box b { color: #1f6fd6; }
  .cmp.diff .v { color: #1f6fd6; font-size: 1.25rem; padding-top: 3px; }
</style>
"""

TURBINE_ICON = (
    '<svg width="46" height="46" viewBox="0 0 48 48" fill="none" stroke="#fff" stroke-width="2.2" '
    'stroke-linecap="round" stroke-linejoin="round"><circle cx="24" cy="20" r="2.4" fill="#fff"/>'
    '<path d="M24 17.5 22.6 3.5 25.4 3.5Z" fill="#fff"/><path d="M26.2 21.3 38.9 27.4 37.5 29.8Z" fill="#fff"/>'
    '<path d="M21.8 21.3 10.5 29.8 9.1 27.4Z" fill="#fff"/><path d="M24 23v22"/></svg>'
)
HEADER_HTML = (f'<div class="app-header">{TURBINE_ICON}'
               '<div class="t">풍속에 따른 풍력 터빈 날개 형상 최적화 시뮬레이션 프로그램</div></div>')


def html(s):
    """Collapse indentation so Markdown does not treat the HTML as a code block."""
    return "".join(line.strip() for line in s.splitlines())


def card_title(text, note=""):
    st.markdown(f'<div class="card-title">{text}<small>{note}</small></div>', unsafe_allow_html=True)


def blade_outline(radius, thickness, camber, twist_root, n=60):
    """Front-view silhouette of one blade (metres), root at the origin and tip pointing up."""
    frac = np.linspace(0, 1, n)
    r = radius * (0.1 + 0.9 * frac)
    tw = np.radians(twist_root + (2.0 - twist_root) * frac)
    c_root, c_tip = cfg.chords(radius)
    chord = c_root + (c_tip - c_root) * frac
    width = chord * (np.cos(tw) + (thickness + camber) * np.sin(tw))
    width = width * (0.45 + 0.55 * np.clip(frac / 0.14, 0, 1))
    width = width * np.sqrt(np.clip(1 - np.clip((frac - 0.9) / 0.1, 0, 1) ** 2, 0, 1))
    x = np.concatenate([-0.3 * width, (0.7 * width)[::-1]])
    y = np.concatenate([r, r[::-1]])
    return x, y


def draw_blade(ax, radius, thickness, camber, twist_root, x0=0.0, lean_deg=-14):
    x, y = blade_outline(radius, thickness, camber, twist_root)
    y = y - y.min()
    a = np.radians(lean_deg)
    xr, yr = x * np.cos(a) - y * np.sin(a), x * np.sin(a) + y * np.cos(a)
    ax.fill(xr + x0, yr, color="#c9ced6", edgecolor="#8a929e", linewidth=0.9)
    half = len(x) // 2
    mx, my = 0.5 * (x[:half] + x[::-1][:half]) - 0.1 * (x[::-1][:half] - x[:half]), y[:half]
    ax.plot(mx * np.cos(a) - my * np.sin(a) + x0, mx * np.sin(a) + my * np.cos(a),
            color="#f4f5f7", linewidth=1.6, solid_capstyle="round")


@st.cache_data(show_spinner=False, max_entries=128)
def blade_png_b64(radius, thickness, camber, twist_root):
    with plt.rc_context({"axes.grid": False}):
        fig, ax = plt.subplots(figsize=(1.1, 2.3))
        draw_blade(ax, radius, thickness, camber, twist_root, x0=0.3)
        top = radius_range()[1] + 0.1
        ax.set_xlim(-0.5, 0.38 * (top + 0.2) - 0.5)
        ax.set_ylim(-0.2, top)
        ax.set_aspect("equal")
        ax.axis("off")
        buf = io.BytesIO()
        fig.savefig(buf, format="png", dpi=110, transparent=True, bbox_inches="tight", pad_inches=0.03)
        plt.close(fig)
    return base64.b64encode(buf.getvalue()).decode()


@st.cache_data(show_spinner=False, max_entries=256)
def wake_mean_speed(wind_speed, radius, thickness, camber, twist_root, tsr):
    return float(WakeField(wind_speed, radius, thickness, camber, twist_root, tsr).wake_mean)


def shape_card(title, note, radius, thickness, camber, twist, cp, ws, kw, best=False):
    img = blade_png_b64(float(radius), float(thickness), float(camber), float(twist))
    return f"""
    <div class="shape-card{' best' if best else ''}">
      <div class="shape-head">{title} <span>({note})</span></div>
      <div class="shape-body">
        <img src="data:image/png;base64,{img}">
        <div class="shape-right">
          <table class="spec">
            <tr><td>날개 길이</td><td>{radius:.1f} m</td></tr>
            <tr><td>두께 비율</td><td>{thickness * 100:.0f} %</td></tr>
            <tr><td>곡률 정도</td><td>{camber * 100:.0f} %</td></tr>
            <tr><td>비틀림 각도</td><td>{twist:.0f}°</td></tr>
          </table>
          <div class="eff">
            <div class="eff-k">예상 발전 효율 (Cp)</div>
            <div class="eff-v">{cp * 100:.1f} %</div>
            <div class="eff-s">({ws:g} m/s 기준)</div>
          </div>
        </div>
      </div>
    </div>"""


def main():
    st.set_page_config(page_title="풍력 터빈 날개 형상 최적화", layout="wide",
                       initial_sidebar_state="collapsed")
    st.markdown(PAGE_CSS, unsafe_allow_html=True)
    st.markdown(HEADER_HTML, unsafe_allow_html=True)

    model, metrics = train_model()
    df = load_sweep_data()
    speeds = np.sort(df["wind_speed_ms"].unique())
    r_min, r_max = radius_range()

    def cp_of(ws, r, t, c, tw):
        return float(cp_many(model, [[ws, r, t, c, tw]])[0])

    tab_home, tab_analysis, tab_data = st.tabs(["홈", "분석", "데이터"])

    with tab_home:
        left, right = st.columns([1, 4.3])

        # === 1. 입력 설정 ===
        with left, st.container(border=True, key="card_input"):
            card_title("1. 입력 설정")
            with st.form("inputs", border=False):
                wind_speed = st.number_input("풍속 (m/s)", 4.0, 25.0, 8.0, 0.5, format="%.1f")
                st.markdown('<div class="group-label">날개 형상 설계 변수</div>', unsafe_allow_html=True)
                radius = st.number_input("날개 길이 (m)", r_min, r_max, 5.0, 0.5, format="%.1f")
                thickness = st.number_input("두께 비율 (%)", 9, 21, 15, 1,
                                            help="날개 단면의 최대 두께 ÷ 단면 길이") / 100
                camber = st.number_input("곡률 정도 (%)", 0, 8, 4, 1,
                                         help="날개 단면이 휘어진 정도 ÷ 단면 길이") / 100
                twist_root = float(st.number_input("비틀림 각도 (°)", 10, 30, 20, 1,
                                                   help="날개 뿌리 쪽 비틀림 각도 (날개 끝은 2°로 고정)"))
                st.form_submit_button("▶  시뮬레이션 실행", type="primary", width="stretch")

        with left, st.container(border=True, key="card_model"):
            card_title("데이터 · 예측 모델")
            st.markdown(html(f"""
                <div class="model-box">
                  <div><span class="k">데이터</span><br>BEM 시뮬레이션 <b>{len(df):,}건</b></div>
                  <div><span class="k">예측 모델</span><br>4차 다항 회귀</div>
                  <div><span class="k">검증 (학습에 안 쓴 {metrics['n_test']:,}건)</span><br>
                  R² <b>{metrics['r2']:.3f}</b> · 평균 오차 <b>{metrics['mae_pp']:.2f} %p</b></div>
                </div>"""), unsafe_allow_html=True)

        user_cp = cp_of(wind_speed, radius, thickness, camber, twist_root)
        user_power = estimate_power(user_cp, wind_speed, radius)

        ws_selected = speeds[np.argmin(np.abs(speeds - wind_speed))]
        best = best_shape(float(wind_speed))
        if user_cp > best["cp_max"]:
            # A typed-in value between the search steps can beat every searched shape: then it is the best.
            best = {"radius_m": float(radius), "thickness": thickness, "camber": camber,
                    "twist_root_deg": twist_root, "cp": user_cp, "cp_max": user_cp}
        best_power = estimate_power(best["cp"], wind_speed, best["radius_m"])

        dist = (((df["wind_speed_ms"] - wind_speed) / 21) ** 2
                + ((df["radius_m"] - radius) / (r_max - r_min)) ** 2
                + ((df["thickness"] - thickness) / 0.12) ** 2
                + ((df["camber"] - camber) / 0.08) ** 2
                + ((df["twist_root_deg"] - twist_root) / 20) ** 2)
        user_tsr = float(df.loc[dist.idxmin(), "optimal_tsr"])
        wake_mean = wake_mean_speed(wind_speed, radius, thickness, camber, twist_root, user_tsr)

        with right:
            top_l, top_r = st.columns([1.25, 1])

            # === 2. 날개 형상 시각화 ===
            with top_l, st.container(border=True, key="card_visual"):
                card_title("2. 날개 형상 시각화")
                embed_html(
                    turbine_animation_html(naca4_coords, wind_speed, radius, thickness, camber,
                                           twist_root, user_cp, user_power, user_tsr,
                                           induction=(1 - wake_mean / wind_speed) / 2,
                                           height=360, compact=True),
                    height=368,
                )

            # === 4. 형상별 발전 효율 비교 ===
            with top_r, st.container(border=True, key="card_compare"):
                card_title("4. 형상별 발전 효율 비교")
                st.markdown('<div class="sub-title">풍속에 따른 발전 효율 변화</div>', unsafe_allow_html=True)
                fine = np.linspace(speeds.min(), speeds.max(), 64)
                user_curve = cp_many(model, [[v, radius, thickness, camber, twist_root] for v in fine]) * 100
                env_x = np.unique(np.append(speeds, wind_speed))
                env_y = [best_shape(float(v))["cp"] * 100 for v in env_x]

                fig, ax = plt.subplots(figsize=(5.4, 4.0))
                ax.axhline(59.3, color="#9aa5b8", linestyle=":", linewidth=1.4)
                ax.text(speeds.max(), 59.5, "이론 한계 (베츠) 59.3 %", color="#6b778c", fontsize=10.5,
                        ha="right", va="bottom")
                ax.plot(env_x, env_y, "s--", color=BEST_COLOR, linewidth=2.2, markersize=6,
                        label="풍속별 최적 형상")
                ax.plot(fine, user_curve, "-", color=USER_COLOR, linewidth=2.6, label="사용자 입력 형상")
                ax.axvline(wind_speed, color="#7a8699", linestyle="--", linewidth=1.2)
                lo = min(float(user_curve.min()) - 1.5, 45.0)
                ax.set_ylim(lo, 62.5)
                ax.text(wind_speed, lo + 0.03 * (62.5 - lo), f" 현재 풍속 {wind_speed:g} m/s", color="#4b5870",
                        fontsize=11, va="bottom", ha="left" if wind_speed < 16 else "right")
                ax.plot([wind_speed], [user_cp * 100], "o", color=USER_COLOR, markersize=11,
                        markeredgecolor="white", markeredgewidth=2, zorder=5)
                ax.plot([wind_speed], [best["cp"] * 100], "s", color=BEST_COLOR, markersize=10,
                        markeredgecolor="white", markeredgewidth=2, zorder=5)
                ax.set_xlabel("풍속 (m/s)")
                ax.set_ylabel("발전 효율 Cp (%)")
                ax.legend(loc="lower right", framealpha=0.95)
                ax.spines[["top", "right"]].set_visible(False)
                fig.tight_layout()
                st.pyplot(fig)
                plt.close(fig)

            bottom_l, bottom_r = st.columns([1.25, 1])

            # === 3. 시뮬레이션 결과 ===
            with bottom_l, st.container(border=True, key="card_result"):
                card_title("3. 시뮬레이션 결과")
                st.markdown(html(
                    '<div class="shape-row">'
                    + shape_card("사용자 입력 형상", "현재 설정", radius, thickness, camber, twist_root,
                                 user_cp, wind_speed, user_power / 1000)
                    + shape_card("최적 형상", "해당 풍속에서 탐색된 결과", best["radius_m"], best["thickness"],
                                 best["camber"], best["twist_root_deg"], best["cp"], wind_speed,
                                 best_power / 1000, best=True)
                    + "</div>"), unsafe_allow_html=True)

            # === 5. 최적 형상 탐색 결과 ===
            with bottom_r, st.container(border=True, key="card_best"):
                card_title("5. 최적 형상 탐색 결과")
                gain = (best["cp"] - user_cp) * 100
                diff_text = f"↗ {gain:+.1f} %p" if gain >= 0.05 else "최적과 같음"
                length_note = ("출력 차이에는 날개 길이 차이(쓸어내는 면적)가 함께 들어 있습니다. "
                               "형상만의 효과는 효율 차이로 보세요."
                               if abs(best["radius_m"] - radius) > 1e-9 else
                               "날개 길이가 같으므로 출력 차이는 형상 차이만의 효과입니다.")
                st.markdown(html(f"""
                    <div class="best-msg">
                      {TURBINE_ICON.replace('#fff', '#1f6fd6')}
                      <div>입력한 조건(풍속 {wind_speed:g} m/s)에서<br>
                      가장 높은 발전 효율을 보이는 최적 형상은<br>
                      <b>날개 길이 {best['radius_m']:.1f} m, 두께 비율 {best['thickness'] * 100:.0f} %,</b><br>
                      <b>곡률 정도 {best['camber'] * 100:.0f} %, 비틀림 각도 {best['twist_root_deg']:.0f}°</b> 입니다.</div>
                    </div>
                    <div class="cmp-title">성능 비교</div>
                    <div class="cmp-row">
                      <div class="cmp"><div class="k">사용자 입력 형상</div><div class="v">{user_cp * 100:.1f} %</div></div>
                      <div class="cmp"><div class="k">최적 형상</div><div class="v">{best['cp'] * 100:.1f} %</div></div>
                      <div class="cmp diff"><div class="k">효율 차이</div><div class="v">{diff_text}</div></div>
                    </div>
                    <div class="cmp-row" style="margin-top:8px">
                      <div class="cmp"><div class="k">발전 출력</div><div class="v">{user_power / 1000:.1f} kW</div></div>
                      <div class="cmp"><div class="k">발전 출력</div><div class="v">{best_power / 1000:.1f} kW</div></div>
                      <div class="cmp diff"><div class="k">출력 차이</div><div class="v">{(best_power - user_power) / 1000:+.1f} kW</div></div>
                    </div>
                    <div class="cmp-note">{length_note}</div>"""), unsafe_allow_html=True)

        # === 6. 날개 형상별 변화에 따른 성능 비교 ===
        with st.container(border=True, key="card_sweep"):
            card_title("6. 날개 형상별 변화에 따른 성능 비교", "(다른 변수는 현재 설정에 고정 · 동그라미 = 현재 설정)")
            base = dict(radius=radius, thickness=thickness, camber=camber, twist=twist_root)
            panels = [
                ("radius", "날개 길이 변화", "날개 길이 (m)", np.arange(r_min, r_max + 0.01, 0.25), 1, "#2f7de1"),
                ("thickness", "두께 비율 변화", "두께 비율 (%)", np.arange(0.09, 0.2101, 0.01), 100, "#2ca25f"),
                ("camber", "곡률 변화", "곡률 정도 (%)", np.arange(0.0, 0.0801, 0.005), 100, "#f28c28"),
                ("twist", "비틀림 각도 변화", "비틀림 각도 (°)", np.arange(10, 30.1, 1), 1, "#8e5bd0"),
            ]
            order = ["radius", "thickness", "camber", "twist"]
            curves = []
            for name, _, _, values, _, _ in panels:
                rows = [[wind_speed] + [v if k == name else base[k] for k in order] for v in values]
                curves.append(cp_many(model, rows) * 100)
            y_lo = min(c.min() for c in curves)
            y_hi = max(c.max() for c in curves)
            y_pad = max(y_hi - y_lo, 2.0) * 0.08

            fig = plt.figure(figsize=(14, 2.9))
            grid = fig.add_gridspec(1, 8, width_ratios=[3, 1.15] * 4, wspace=0.2)
            for i, (name, title, xlabel, values, scale, color) in enumerate(panels):
                ax = fig.add_subplot(grid[0, 2 * i])
                ax.plot(values * scale, curves[i], "-", color=color, linewidth=2.6)
                ax.plot([base[name] * scale], [user_cp * 100], "o", color=color, markersize=9,
                        markeredgecolor="white", markeredgewidth=1.8, zorder=5)
                ax.spines[["top", "right"]].set_visible(False)
                ax.axvline(base[name] * scale, color="#7a8699", linestyle="--", linewidth=1.1)
                ax.set_ylim(y_lo - y_pad, y_hi + y_pad)
                ax.set_title(title, loc="left", fontsize=13.5, fontweight="bold", color="#1b2a41")
                ax.set_xlabel(xlabel, fontsize=12)
                ax.tick_params(labelsize=11.5)
                if i == 0:
                    ax.set_ylabel("발전 효율 (%)", fontsize=12)
                else:
                    ax.tick_params(labelleft=False)

                thumbs = fig.add_subplot(grid[0, 2 * i + 1])
                picks = [values[0], values[len(values) // 2], values[-1]]
                if name in ("thickness", "camber"):
                    # Cross-sections show these two variables; the front view barely changes.
                    for k, v in enumerate(picks):
                        p = {**base, name: v}
                        xu, yu, xl, yl = naca4_coords(p["camber"], 0.4 if p["camber"] > 0 else 0, p["thickness"])
                        y0 = 0.62 * (2 - k)
                        thumbs.fill(np.concatenate([xu, xl[::-1]]), np.concatenate([yu, yl[::-1]]) + y0,
                                    color="#c9ced6", edgecolor="#8a929e", linewidth=0.9)
                        thumbs.text(0.5, y0 - 0.13, f"{v * scale:.0f} %", ha="center", va="top",
                                    fontsize=9.5, color="#5b6b85")
                    thumbs.set_xlim(-0.08, 1.08)
                    thumbs.set_ylim(-0.42, 1.5)
                else:
                    for k, v in enumerate(picks):
                        p = {**base, name: v}
                        draw_blade(thumbs, p["radius"], p["thickness"], p["camber"], p["twist"],
                                   x0=1.15 * k * r_max / 7, lean_deg=-10)
                    thumbs.set_xlim(-0.5, 4.1 * r_max / 7)
                    thumbs.set_ylim(-0.3, 0.97 * r_max)
                thumbs.set_aspect("equal")
                thumbs.grid(False)
                thumbs.axis("off")
            fig.subplots_adjust(left=0.045, right=0.995, top=0.87, bottom=0.21)
            st.pyplot(fig)
            plt.close(fig)
            st.caption("네 그래프의 세로축 범위를 같게 맞췄습니다. 선이 크게 움직이는 변수일수록 효율에 미치는 영향이 큽니다.")

    # === 분석 ===
    with tab_analysis:
        st.caption(f"홈 탭의 현재 설정(풍속 {wind_speed:g} m/s, 날개 길이 {radius:g} m, 두께 비율 {thickness * 100:.0f} %, "
                   f"곡률 {camber * 100:.0f} %, 비틀림 각도 {twist_root:.0f}°) 기준입니다.")

        with st.container(border=True, key="card_maps"):
            card_title("풍속 분포")
            maps_png, _ = flow_maps_png(wind_speed, radius, thickness, camber, twist_root, user_tsr, user_cp)
            _, mid, _ = st.columns([1, 5, 1])
            mid.image(maps_png)
            st.caption("BEM으로 계산한 날개 위치별 감속률로 그린 풍속 분포입니다. (CFD 해석이 아닌 이론 모델)")

        with st.container(border=True, key="card_surface"):
            card_title(f"효율 곡면과 최적점", f"(시뮬레이션 데이터 · 풍속 {ws_selected:g} m/s)")
            st.plotly_chart(plot_cp_surface(df, ws_selected), width="stretch", key="cp_surface")
            st.caption("날개 길이와 두께 비율은 최적값에 고정했습니다. 검은 점은 BEM 계산값, "
                       "곡면은 그 사이를 매끄럽게 이은 것입니다. 드래그하면 회전합니다.")

        with st.container(border=True, key="card_table"):
            card_title("풍속별 최적 날개 형상", f"(시뮬레이션한 {len(df) // df['wind_speed_ms'].nunique():,}가지 형상 중 1위)")
            optimal = df.loc[df.groupby("wind_speed_ms")["cp"].idxmax()].reset_index(drop=True)
            table = pd.DataFrame({
                "풍속 (m/s)": optimal["wind_speed_ms"],
                "날개 길이 (m)": optimal["radius_m"],
                "두께 비율 (%)": optimal["thickness"] * 100,
                "곡률 정도 (%)": optimal["camber"] * 100,
                "비틀림 각도 (°)": optimal["twist_root_deg"],
                "최적 TSR": optimal["optimal_tsr"],
                "발전 효율 (%)": optimal["cp"] * 100,
                "발전 출력 (kW)": optimal["power_W"] / 1000,
            })
            fmt = {c: st.column_config.NumberColumn(format="%.0f") for c in table.columns}
            for c in ("날개 길이 (m)", "최적 TSR", "발전 효율 (%)", "발전 출력 (kW)"):
                fmt[c] = st.column_config.NumberColumn(format="%.1f")
            st.dataframe(table, width="stretch", hide_index=True, column_config=fmt)

            changing = [c for c in PLOT_VARS if optimal[c].nunique() > 1]
            fixed = [c for c in PLOT_VARS if optimal[c].nunique() == 1]
            if changing:
                st.markdown('<div class="sub-title">풍속에 따라 달라지는 최적 설계 변수</div>',
                            unsafe_allow_html=True)
                fig, axes = plt.subplots(1, len(changing), figsize=(15, 3.4), squeeze=False)
                for ax, c in zip(axes[0], changing):
                    label, scale = PLOT_VARS[c]
                    ax.plot(optimal["wind_speed_ms"], optimal[c] * scale, "o-", color=USER_COLOR,
                            markersize=7, linewidth=2.2)
                    ax.set_xlabel("풍속 (m/s)")
                    ax.set_ylabel(label)
                fig.tight_layout()
                st.pyplot(fig)
                plt.close(fig)
            notes = []
            if fixed:
                notes.append("모든 풍속에서 같았던 변수: "
                             + ", ".join(f"{PLOT_VARS[c][0]} = {optimal[c].iloc[0] * PLOT_VARS[c][1]:g}" for c in fixed))
            notes.append("상위 형상들의 효율 차이는 0.1 %p 안팎이라, 1위가 바뀌는 구간은 사실상 동률입니다.")
            st.caption(" · ".join(notes))

    # === 데이터 ===
    with tab_data:
        with st.container(border=True, key="card_data"):
            card_title(f"시뮬레이션 데이터 ({len(df):,}건)")
            f1, f2 = st.columns(2)
            ws_range = f1.slider("풍속 범위 (m/s)", float(speeds.min()), float(speeds.max()),
                                 (float(speeds.min()), float(speeds.max())))
            cp_min = f2.slider("최소 발전 효율 (Cp)", 0.0, 0.6, 0.0, 0.01)

            filtered = df[df["wind_speed_ms"].between(*ws_range) & (df["cp"] >= cp_min)]
            st.caption(f"조건에 맞는 데이터: {len(filtered):,}건")
            shown = filtered[list(DATA_COLUMNS)].rename(columns=DATA_COLUMNS)
            st.dataframe(shown, width="stretch", hide_index=True, column_config={
                c: st.column_config.NumberColumn(format="%.3f")
                for c in ("최적 TSR", "출력계수 Cp", "추력계수 Ct")} | {
                c: st.column_config.NumberColumn(format="%.1f")
                for c in ("출력 (W)", "토크 (N·m)", "추력 (N)", "회전수 (rpm)")})
            st.caption("BEM(날개 요소 운동량 이론)으로 계산했습니다. 날개 끝·허브 손실은 반영하지 않았습니다. "
                       "NACA 4자리 단면, 공기 밀도 1.225 kg/m³, 날개 끝 비틀림 2° 고정, "
                       + ("날개 폭은 길이와 관계없이 뿌리 0.8 m·끝 0.3 m로 고정. " if cfg.FIXED_CHORD
                          else "날개 폭은 길이에 비례(5 m일 때 뿌리 0.8 m·끝 0.3 m). ")
                       + "각 행은 그 형상·풍속에서 효율이 가장 높은 회전 속도(최적 TSR)의 결과입니다.")
            st.download_button("CSV로 내려받기", shown.to_csv(index=False).encode("utf-8-sig"),
                               "filtered_results.csv", "text/csv")


if __name__ == "__main__":
    main()
