import streamlit as st
import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import time

# ─────────────────────────────────────────────
# Page Config
# ─────────────────────────────────────────────
st.set_page_config(
    page_title="Monte Carlo Trading Simulator",
    page_icon="📈",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown("""
<style>
    .metric-box {
        background: #f7f8fa;
        border: 1px solid #e5e7eb;
        border-radius: 8px;
        padding: 12px 18px;
        margin-bottom: 8px;
    }
    .metric-label { font-size: 12px; color: #57606a; margin-bottom: 2px; }
    .metric-value { font-size: 22px; font-weight: 700; color: #1f2328; }
    .metric-value.red  { color: #d73a49; }
    .metric-value.green { color: #2da44e; }
    .section-title {
        font-size: 16px; font-weight: 600; color: #1f2328;
        border-bottom: 1px solid #e5e7eb; padding-bottom: 6px; margin-bottom: 12px;
    }
</style>
""", unsafe_allow_html=True)

st.title("📈 Monte Carlo Trading Simulation — with Leverage")
st.caption("Simulasi pasar berjalan secara **kontinyu** dengan noise acak. Gunakan sidebar untuk atur semua variabel.")

# ─────────────────────────────────────────────
# Sidebar — Input Variables
# ─────────────────────────────────────────────
with st.sidebar:
    st.header("⚙️ Parameter Simulasi")

    st.subheader("💰 Modal & Leverage")
    initial_capital = st.number_input("Modal Awal ($)", min_value=100.0, max_value=1_000_000.0, value=10_000.0, step=500.0)
    leverage        = st.slider("Leverage (x)", min_value=1, max_value=100, value=10, step=1)
    margin_call_pct = st.slider("Margin Call Level (%)", min_value=10, max_value=90, value=30, step=5,
                                help="Posisi dilikuidasi jika ekuitas turun ke % ini dari margin awal")

    st.subheader("📊 Aset & Market")
    asset_name      = st.text_input("Nama Aset", value="BTC/USD")
    price_start     = st.number_input("Harga Awal ($)", min_value=1.0, value=65_000.0, step=100.0)
    mu_annual       = st.slider("Drift Tahunan μ (%)", min_value=-100, max_value=200, value=30, step=5,
                                help="Expected annual return (%)") / 100.0
    sigma_annual    = st.slider("Volatilitas Tahunan σ (%)", min_value=1, max_value=300, value=80, step=5,
                                help="Annual volatility (%)") / 100.0
    jump_intensity  = st.slider("Intensitas Jump (λ/hari)", min_value=0.0, max_value=1.0, value=0.05, step=0.01,
                                help="Rata-rata berapa kali terjadi lonjakan harga per hari")
    jump_size_mean  = st.slider("Rata-rata Ukuran Jump (%)", min_value=-30, max_value=30, value=0, step=1) / 100.0
    jump_size_std   = st.slider("Std Dev Ukuran Jump (%)", min_value=1, max_value=50, value=10, step=1) / 100.0

    st.subheader("🔄 Strategi Trading")
    trade_size_pct  = st.slider("Ukuran Posisi (% ekuitas)", min_value=1, max_value=100, value=50, step=1,
                                help="Berapa % ekuitas yang digunakan per trade (setelah leverage)")
    take_profit_pct = st.slider("Take Profit (%)", min_value=1, max_value=200, value=20, step=1) / 100.0
    stop_loss_pct   = st.slider("Stop Loss (%)", min_value=1, max_value=100, value=10, step=1) / 100.0
    long_bias       = st.slider("Long Bias (%)", min_value=0, max_value=100, value=60, step=5,
                                help="Probabilitas buka posisi Long (sisanya Short)") / 100.0
    trade_freq      = st.slider("Frekuensi Trade (trades/hari)", min_value=1, max_value=20, value=3, step=1)

    st.subheader("🕰️ Waktu Simulasi")
    sim_days        = st.slider("Durasi Simulasi (hari)", min_value=10, max_value=1825, value=365, step=10)
    n_paths         = st.slider("Jumlah Path Monte Carlo", min_value=10, max_value=500, value=100, step=10)
    steps_per_day   = st.number_input("Steps per Hari", min_value=1, max_value=96, value=24, step=1,
                                      help="Granularitas waktu intraday (misalnya 24 = per jam)")

    run_button = st.button("▶  Jalankan Simulasi", use_container_width=True, type="primary")


# ─────────────────────────────────────────────
# Core Simulation Engine
# ─────────────────────────────────────────────
def simulate_paths(
    S0, mu_annual, sigma_annual, jump_intensity, jump_size_mean, jump_size_std,
    sim_days, steps_per_day, n_paths, seed=None
):
    """Geometric Brownian Motion + Poisson Jump Diffusion per step."""
    rng        = np.random.default_rng(seed)
    n_steps    = sim_days * steps_per_day
    dt         = 1.0 / (252 * steps_per_day)          # fraction of trading year
    mu_step    = (mu_annual - 0.5 * sigma_annual**2) * dt
    sigma_step = sigma_annual * np.sqrt(dt)
    lam_step   = jump_intensity / steps_per_day        # jump rate per step

    paths = np.zeros((n_paths, n_steps + 1))
    paths[:, 0] = S0

    for t in range(1, n_steps + 1):
        z       = rng.standard_normal(n_paths)
        jump_n  = rng.poisson(lam_step, n_paths)
        jump_sz = rng.normal(jump_size_mean, jump_size_std, n_paths) * jump_n
        log_ret = mu_step + sigma_step * z + jump_sz
        paths[:, t] = paths[:, t - 1] * np.exp(log_ret)

    return paths


def simulate_trading(
    price_paths, leverage, initial_capital, trade_size_pct,
    take_profit_pct, stop_loss_pct, long_bias, trade_freq,
    margin_call_pct, steps_per_day
):
    """
    Simulate a leveraged trading account over each price path.
    Returns equity curves shape (n_paths, n_steps+1).
    """
    n_paths, n_steps_plus1 = price_paths.shape
    equity_curves = np.zeros((n_paths, n_steps_plus1))
    equity_curves[:, 0] = initial_capital
    rng = np.random.default_rng(42)

    for p in range(n_paths):
        prices  = price_paths[p]
        equity  = initial_capital
        pos_qty = 0.0        # units held (+ long, - short)
        pos_price = 0.0
        pos_long  = True
        steps_since_trade = 0
        trade_interval    = max(1, steps_per_day // trade_freq)
        margin_call_level = initial_capital * (margin_call_pct / 100.0)

        for t in range(1, n_steps_plus1):
            if equity <= 0:
                equity_curves[p, t:] = 0.0
                break

            # ── Mark-to-market open position ──
            if pos_qty != 0:
                if pos_long:
                    pnl = pos_qty * (prices[t] - pos_price)
                else:
                    pnl = pos_qty * (pos_price - prices[t])
                current_equity = equity + pnl

                # Margin call
                if current_equity <= margin_call_level:
                    equity = max(0.0, current_equity)
                    pos_qty = 0.0
                    equity_curves[p, t] = equity
                    continue

                # Take Profit / Stop Loss check
                ret = (prices[t] / pos_price - 1) * (1 if pos_long else -1)
                if ret >= take_profit_pct or ret <= -stop_loss_pct:
                    equity = current_equity
                    pos_qty = 0.0

            # ── Open new trade ──
            steps_since_trade += 1
            if pos_qty == 0 and steps_since_trade >= trade_interval and equity > 0:
                notional  = equity * (trade_size_pct / 100.0) * leverage
                pos_qty   = notional / prices[t]
                pos_price = prices[t]
                pos_long  = rng.random() < long_bias
                if not pos_long:
                    pos_qty = -abs(pos_qty)
                steps_since_trade = 0

            equity_curves[p, t] = equity

    return equity_curves


# ─────────────────────────────────────────────
# Run Simulation
# ─────────────────────────────────────────────
if run_button or "equity_curves" not in st.session_state:
    with st.spinner("⏳ Menjalankan simulasi Monte Carlo..."):
        seed = np.random.randint(0, 99999)
        price_paths  = simulate_paths(
            price_start, mu_annual, sigma_annual,
            jump_intensity, jump_size_mean, jump_size_std,
            sim_days, steps_per_day, n_paths, seed=seed
        )
        equity_curves = simulate_trading(
            price_paths, leverage, initial_capital, trade_size_pct,
            take_profit_pct, stop_loss_pct, long_bias, trade_freq,
            margin_call_pct, steps_per_day
        )
        st.session_state["price_paths"]   = price_paths
        st.session_state["equity_curves"] = equity_curves
        st.session_state["seed"]          = seed

price_paths   = st.session_state["price_paths"]
equity_curves = st.session_state["equity_curves"]
n_steps_total = price_paths.shape[1]
t_axis        = np.linspace(0, sim_days, n_steps_total)

# ─────────────────────────────────────────────
# Summary Statistics
# ─────────────────────────────────────────────
final_equity    = equity_curves[:, -1]
final_prices    = price_paths[:, -1]
returns         = (final_equity - initial_capital) / initial_capital
profitable_pct  = np.mean(returns > 0) * 100
median_equity   = np.median(final_equity)
mean_equity     = np.mean(final_equity)
p5_equity       = np.percentile(final_equity, 5)
p95_equity      = np.percentile(final_equity, 95)
max_drawdowns   = []
for curve in equity_curves:
    peak = np.maximum.accumulate(curve)
    dd   = np.where(peak > 0, (curve - peak) / peak, 0)
    max_drawdowns.append(dd.min())
avg_max_dd = np.mean(max_drawdowns) * 100
wiped_pct  = np.mean(final_equity <= 0) * 100

# ─────────────────────────────────────────────
# KPI Cards
# ─────────────────────────────────────────────
st.markdown('<div class="section-title">📊 Ringkasan Statistik</div>', unsafe_allow_html=True)
c1, c2, c3, c4, c5, c6 = st.columns(6)

def kpi(col, label, value, color=""):
    col.markdown(f"""
    <div class="metric-box">
        <div class="metric-label">{label}</div>
        <div class="metric-value {color}">{value}</div>
    </div>""", unsafe_allow_html=True)

kpi(c1, "Modal Awal", f"${initial_capital:,.0f}")
kpi(c2, "Ekuitas Median Akhir", f"${median_equity:,.0f}", "green" if median_equity >= initial_capital else "red")
kpi(c3, "Path Profit (%)", f"{profitable_pct:.1f}%", "green" if profitable_pct > 50 else "red")
kpi(c4, "Path Margin Call (%)", f"{wiped_pct:.1f}%", "red" if wiped_pct > 20 else "")
kpi(c5, "Avg Max Drawdown", f"{avg_max_dd:.1f}%", "red" if avg_max_dd < -30 else "")
kpi(c6, "95th Pctl Ekuitas", f"${p95_equity:,.0f}", "green")

# ─────────────────────────────────────────────
# Charts
# ─────────────────────────────────────────────
tab1, tab2, tab3, tab4 = st.tabs(["📉 Price Paths", "💼 Equity Curves", "📊 Distribusi Akhir", "📐 Drawdown"])

# ── Tab 1: Price Paths ──
with tab1:
    fig_p = go.Figure()
    show_n = min(n_paths, 50)
    for i in range(show_n):
        opacity = 0.15 if show_n > 20 else 0.4
        fig_p.add_trace(go.Scatter(
            x=t_axis, y=price_paths[i], mode="lines",
            line=dict(width=0.8, color="#3b82d4"),
            opacity=opacity, showlegend=False
        ))
    median_price = np.median(price_paths, axis=0)
    fig_p.add_trace(go.Scatter(
        x=t_axis, y=median_price, mode="lines",
        line=dict(width=2.5, color="#d73a49"),
        name="Median"
    ))
    fig_p.update_layout(
        title=f"Simulasi Harga {asset_name} ({n_paths} paths)",
        xaxis_title="Hari", yaxis_title="Harga ($)",
        height=420, template="plotly_white",
        legend=dict(orientation="h", yanchor="bottom", y=1.02)
    )
    st.plotly_chart(fig_p, use_container_width=True)

# ── Tab 2: Equity Curves ──
with tab2:
    fig_e = go.Figure()
    show_n = min(n_paths, 50)
    for i in range(show_n):
        opacity = 0.15 if show_n > 20 else 0.4
        color = "#2da44e" if equity_curves[i, -1] >= initial_capital else "#d73a49"
        fig_e.add_trace(go.Scatter(
            x=t_axis, y=equity_curves[i], mode="lines",
            line=dict(width=0.8, color=color),
            opacity=opacity, showlegend=False
        ))
    median_eq = np.median(equity_curves, axis=0)
    p5_eq     = np.percentile(equity_curves, 5, axis=0)
    p95_eq    = np.percentile(equity_curves, 95, axis=0)
    fig_e.add_trace(go.Scatter(
        x=np.concatenate([t_axis, t_axis[::-1]]),
        y=np.concatenate([p95_eq, p5_eq[::-1]]),
        fill="toself", fillcolor="rgba(59,130,212,0.12)",
        line=dict(color="rgba(255,255,255,0)"),
        name="5–95th Pctl"
    ))
    fig_e.add_trace(go.Scatter(
        x=t_axis, y=median_eq, mode="lines",
        line=dict(width=2.5, color="#3b82d4"), name="Median"
    ))
    fig_e.add_hline(y=initial_capital, line_dash="dash", line_color="#57606a", annotation_text="Modal Awal")
    fig_e.update_layout(
        title=f"Equity Curve — Leverage {leverage}x | {n_paths} paths",
        xaxis_title="Hari", yaxis_title="Ekuitas ($)",
        height=420, template="plotly_white",
        legend=dict(orientation="h", yanchor="bottom", y=1.02)
    )
    st.plotly_chart(fig_e, use_container_width=True)

# ── Tab 3: Distribution ──
with tab3:
    fig_d = make_subplots(rows=1, cols=2, subplot_titles=["Distribusi Ekuitas Akhir", "Distribusi Return (%)"])

    fig_d.add_trace(go.Histogram(
        x=final_equity, nbinsx=40,
        marker_color="#3b82d4", opacity=0.75, name="Ekuitas"
    ), row=1, col=1)
    fig_d.add_vline(x=initial_capital, line_dash="dash", line_color="#d73a49",
                    annotation_text="Modal Awal", row=1, col=1)
    fig_d.add_vline(x=median_equity, line_dash="dot", line_color="#2da44e",
                    annotation_text="Median", row=1, col=1)

    ret_pct = returns * 100
    fig_d.add_trace(go.Histogram(
        x=ret_pct, nbinsx=40,
        marker_color="#7c5cd8", opacity=0.75, name="Return %"
    ), row=1, col=2)
    fig_d.add_vline(x=0, line_dash="dash", line_color="#d73a49", row=1, col=2)

    fig_d.update_layout(height=420, template="plotly_white", showlegend=False)
    st.plotly_chart(fig_d, use_container_width=True)

    col_a, col_b = st.columns(2)
    with col_a:
        st.markdown("**Statistik Ekuitas Akhir**")
        st.dataframe(pd.DataFrame({
            "Statistik": ["Min", "P5", "Median", "Mean", "P95", "Max"],
            "Nilai ($)": [
                f"{final_equity.min():,.0f}", f"{p5_equity:,.0f}",
                f"{median_equity:,.0f}", f"{mean_equity:,.0f}",
                f"{p95_equity:,.0f}", f"{final_equity.max():,.0f}"
            ]
        }), hide_index=True, use_container_width=True)
    with col_b:
        st.markdown("**Statistik Return (%)**")
        st.dataframe(pd.DataFrame({
            "Statistik": ["Min", "P5", "Median", "Mean", "P95", "Max"],
            "Return (%)": [
                f"{ret_pct.min():.1f}%", f"{np.percentile(ret_pct,5):.1f}%",
                f"{np.median(ret_pct):.1f}%", f"{ret_pct.mean():.1f}%",
                f"{np.percentile(ret_pct,95):.1f}%", f"{ret_pct.max():.1f}%"
            ]
        }), hide_index=True, use_container_width=True)

# ── Tab 4: Drawdown ──
with tab4:
    all_dd = []
    for curve in equity_curves:
        peak = np.maximum.accumulate(np.where(curve > 0, curve, np.nan))
        dd   = np.where(peak > 0, (curve - peak) / peak * 100, 0)
        all_dd.append(dd)
    all_dd = np.array(all_dd)

    fig_dd = go.Figure()
    median_dd = np.median(all_dd, axis=0)
    p5_dd     = np.percentile(all_dd, 5, axis=0)

    fig_dd.add_trace(go.Scatter(
        x=np.concatenate([t_axis, t_axis[::-1]]),
        y=np.concatenate([np.zeros(len(t_axis)), p5_dd[::-1]]),
        fill="toself", fillcolor="rgba(215,58,73,0.15)",
        line=dict(color="rgba(0,0,0,0)"), name="Worst 5%"
    ))
    fig_dd.add_trace(go.Scatter(
        x=t_axis, y=median_dd, mode="lines",
        line=dict(width=2.5, color="#d73a49"), name="Median Drawdown"
    ))
    fig_dd.update_layout(
        title="Drawdown dari Peak (%)",
        xaxis_title="Hari", yaxis_title="Drawdown (%)",
        height=400, template="plotly_white",
        legend=dict(orientation="h", yanchor="bottom", y=1.02)
    )
    st.plotly_chart(fig_dd, use_container_width=True)

# ─────────────────────────────────────────────
# Continuous Random Market Stream (live animation)
# ─────────────────────────────────────────────
st.markdown("---")
st.markdown('<div class="section-title">🔴 Live Market Stream — Continuous Random Walk</div>', unsafe_allow_html=True)
st.caption("Tekan tombol di bawah untuk memulai simulasi pasar berjalan secara real-time.")

col_live1, col_live2 = st.columns([1, 3])
with col_live1:
    live_speed  = st.slider("Kecepatan (ms/tick)", 50, 500, 100, step=50)
    live_ticks  = st.number_input("Total Ticks", 50, 2000, 300, step=50)
    live_sigma  = st.slider("σ per tick (%)", 0.1, 5.0, 0.5, step=0.1) / 100.0
    live_lev    = st.slider("Leverage Live", 1, 50, leverage)
    live_start  = st.button("▶ Mulai Live Stream", type="primary")

if live_start:
    rng_live  = np.random.default_rng()
    price_live = [price_start]
    equity_live = [initial_capital]
    pos_qty_l, pos_price_l, pos_long_l = 0.0, 0.0, True
    trade_interval_l = max(1, int(live_ticks / (trade_freq * sim_days / 252.0 + 1)))

    chart_ph  = col_live2.empty()
    kpi_ph    = col_live1.empty()

    for tick in range(1, int(live_ticks) + 1):
        # price step
        z    = rng_live.standard_normal()
        jump = rng_live.normal(jump_size_mean, jump_size_std) if rng_live.random() < jump_intensity / steps_per_day else 0
        new_price = price_live[-1] * np.exp(live_sigma * z + jump)
        price_live.append(new_price)

        # trading
        eq = equity_live[-1]
        if pos_qty_l != 0:
            if pos_long_l:
                pnl = pos_qty_l * (new_price - pos_price_l)
            else:
                pnl = pos_qty_l * (pos_price_l - new_price)
            eq = equity_live[-1] + pnl
            ret_l = (new_price / pos_price_l - 1) * (1 if pos_long_l else -1)
            if ret_l >= take_profit_pct or ret_l <= -stop_loss_pct or eq <= initial_capital * margin_call_pct / 100:
                equity_live[-1] = max(0.0, eq)
                pos_qty_l = 0.0

        if pos_qty_l == 0 and eq > 0 and tick % trade_interval_l == 0:
            notional   = eq * (trade_size_pct / 100.0) * live_lev
            pos_qty_l  = notional / new_price
            pos_price_l = new_price
            pos_long_l  = rng_live.random() < long_bias
            if not pos_long_l:
                pos_qty_l = -abs(pos_qty_l)

        equity_live.append(max(0.0, eq))

        # render every 5 ticks to reduce overhead
        if tick % 5 == 0 or tick == int(live_ticks):
            x_ticks = list(range(len(price_live)))
            fig_live = make_subplots(rows=2, cols=1, shared_xaxes=True,
                                     row_heights=[0.6, 0.4], vertical_spacing=0.04,
                                     subplot_titles=[f"{asset_name} Price", "Equity ($)"])
            fig_live.add_trace(go.Scatter(
                x=x_ticks, y=price_live, mode="lines",
                line=dict(color="#3b82d4", width=1.5), name="Price"
            ), row=1, col=1)
            eq_color = [("#2da44e" if v >= initial_capital else "#d73a49") for v in equity_live]
            fig_live.add_trace(go.Scatter(
                x=x_ticks, y=equity_live, mode="lines",
                line=dict(color=eq_color[-1], width=1.5), name="Equity"
            ), row=2, col=1)
            fig_live.add_hline(y=initial_capital, line_dash="dash", line_color="#57606a", row=2, col=1)
            fig_live.update_layout(height=400, template="plotly_white",
                                   showlegend=False, margin=dict(t=40, b=20))
            chart_ph.plotly_chart(fig_live, use_container_width=True)

            ret_now = (equity_live[-1] - initial_capital) / initial_capital * 100
            kpi_ph.markdown(f"""
            **Tick:** {tick}  
            **Harga:** ${price_live[-1]:,.2f}  
            **Ekuitas:** ${equity_live[-1]:,.2f}  
            **Return:** {'🟢' if ret_now >= 0 else '🔴'} {ret_now:+.2f}%
            """)
            time.sleep(live_speed / 1000.0)

    st.success(f"✅ Live stream selesai. Return akhir: {(equity_live[-1]-initial_capital)/initial_capital*100:+.1f}%")
