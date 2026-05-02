import sys
import os

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import streamlit as st
import pandas as pd
import numpy as np
import plotly.graph_objects as go
import plotly.express as px

from engine.data_pipeline import fetch_price_data, compute_factors, fetch_benchmark, STOCK_UNIVERSE, _get_close
from engine.screener import score_and_rank, get_top_n, DEFAULT_WEIGHTS
from engine.backtester import run_backtest
from engine.metrics import sharpe_ratio, max_drawdown, alpha_beta, calmar_ratio, cagr
from engine.ml_model import build_training_data, train_model, predict_current, compute_shap_values, FACTOR_COLUMNS
from engine.rl_agent import train_rl_agent, evaluate_rl_agent
from llm.analyst import generate_stock_analysis, generate_portfolio_summary, chat_with_portfolio

st.set_page_config(page_title="AlphaLens", page_icon="📊", layout="wide")

st.title("AlphaLens — Quantitative Stock Screener")
st.caption("NSE India · Factor Signals · XGBoost ML · PPO Reinforcement Learning · Gemini AI Analyst")

# ── Sidebar ───────────────────────────────────────────────────────────────────
with st.sidebar:
    st.header("Controls")
    top_n  = st.slider("Top N stocks to hold", 5, 20, 10)
    period = st.selectbox(
        "Historical data period",
        ["2y", "3y"],
        index=1,
        help="Minimum 2 years required — the 12-month momentum factor needs 1 full year of history "
             "before any backtest month can be computed. 1y leaves no usable months after burn-in.",
    )

    st.subheader("Factor Weights")
    w_mom12 = st.slider("Momentum 12-1M",       -1.0, 1.0,  0.30, 0.05)
    w_mom1  = st.slider("Momentum 1M",           -1.0, 1.0,  0.20, 0.05)
    w_vol   = st.slider("Volatility (↓ better)", -1.0, 1.0, -0.20, 0.05)
    w_rsi   = st.slider("RSI Signal",            -1.0, 1.0,  0.15, 0.05)
    w_ma    = st.slider("MA Ratio",              -1.0, 1.0,  0.15, 0.05)

    weights = {
        "momentum_12_1":  w_mom12,
        "momentum_1m":    w_mom1,
        "volatility_60d": w_vol,
        "rsi_14":         w_rsi,
        "ma_ratio":       w_ma,
    }

    st.caption("Adjust weights to change how factors influence the composite score.")

    if st.button("Clear data cache & reload"):
        import glob, pathlib
        for f in glob.glob(str(pathlib.Path(__file__).parent.parent / "data" / "*.pkl")):
            os.remove(f)
        st.cache_data.clear()
        st.rerun()

# ── Data loading (no st.cache_data — disk cache in fetch_price_data handles it) ──
with st.spinner("Loading NSE market data (downloads once, cached locally after)..."):
    try:
        price_data = fetch_price_data(STOCK_UNIVERSE, period=period)
        bench_data = fetch_benchmark(period=period)
        factor_df  = compute_factors(price_data)
    except Exception as e:
        st.error(
            f"Could not load market data. Check your internet connection and try again.\n\n"
            f"If the problem persists, click **Clear data cache & reload** in the sidebar.\n\n"
            f"Details: {e}"
        )
        st.stop()

if factor_df.empty:
    st.error(
        "No stock data could be loaded. This usually means yfinance could not reach NSE servers. "
        "Check your internet connection and try again, or click **Clear data cache & reload** in the sidebar."
    )
    st.stop()

ranked_df  = score_and_rank(factor_df.copy(), weights)
top_stocks = get_top_n(ranked_df, top_n)

# ── Backtest (cached in session_state to survive sidebar interactions) ─────────
backtest_key = f"bt_{top_n}_{period}_{tuple(sorted(weights.items()))}"
if backtest_key not in st.session_state:
    with st.spinner("Running backtest..."):
        try:
            st.session_state[backtest_key] = run_backtest(price_data, top_n=top_n, weights=weights)
        except Exception as e:
            st.session_state[backtest_key] = pd.DataFrame()
            st.warning(f"Backtest could not complete: {e}")
backtest_df = st.session_state[backtest_key]

# ── Benchmark series aligned to backtest dates ────────────────────────────────
bench_close   = _get_close(bench_data)
bench_daily   = bench_close.pct_change().dropna()
bench_cum     = (1 + bench_daily).cumprod()
bench_monthly = bench_cum.resample("ME").last()

if not backtest_df.empty:
    bench_aligned = bench_monthly.reindex(backtest_df.index, method="nearest")
    bench_norm    = bench_aligned / bench_aligned.iloc[0]
else:
    bench_aligned = pd.Series(dtype=float)
    bench_norm    = pd.Series(dtype=float)

# ── Tabs ──────────────────────────────────────────────────────────────────────
tab1, tab2, tab3, tab4 = st.tabs([
    "📈 Screener & Backtest",
    "🤖 ML Model (XGBoost)",
    "🎮 RL Agent (PPO)",
    "💬 LLM Analyst (Gemini)",
])

# ═══════════════════════════════════════════════════════════════════════════════
# TAB 1 — SCREENER & BACKTEST
# ═══════════════════════════════════════════════════════════════════════════════
with tab1:
    col_l, col_r = st.columns([2, 1])

    with col_l:
        st.subheader("Factor Rankings")
        display_cols = ["rank", "momentum_12_1", "momentum_1m", "volatility_60d",
                        "rsi_14", "ma_ratio", "composite_score"]
        display_df = ranked_df[[c for c in display_cols if c in ranked_df.columns]].head(15)
        try:
            st.dataframe(
                display_df.style.background_gradient(subset=["composite_score"], cmap="RdYlGn"),
                width="stretch",
            )
        except Exception:
            st.dataframe(display_df, width="stretch")

    with col_r:
        st.subheader(f"Top {top_n} Picks")
        for i, (ticker, row) in enumerate(top_stocks.iterrows()):
            price_val = factor_df.loc[ticker, "price"] if "price" in factor_df.columns else 0
            st.metric(
                f"#{i+1}  {ticker.replace('.NS', '')}",
                f"₹{price_val:,.0f}",
                f"Score: {row['composite_score']:.3f}",
            )

    # Bar chart — top 15 by composite score
    bar_df = ranked_df.head(15).reset_index()
    bar_df["label"] = bar_df["ticker"].str.replace(".NS", "", regex=False)
    fig_rank = px.bar(
        bar_df, x="composite_score", y="label", orientation="h",
        color="composite_score", color_continuous_scale="RdYlGn",
        title="Top 15 Stocks — Composite Factor Score",
        labels={"label": "Stock", "composite_score": "Score"},
    )
    fig_rank.update_layout(yaxis={"categoryorder": "total ascending"}, coloraxis_showscale=False)
    st.plotly_chart(fig_rank, width="stretch")

    # Factor heatmap
    st.subheader("Factor Heatmap")
    hm_df = factor_df[FACTOR_COLUMNS].head(20)
    fig_heat = go.Figure(go.Heatmap(
        z=hm_df.values,
        x=FACTOR_COLUMNS,
        y=[t.replace(".NS", "") for t in hm_df.index],
        colorscale="RdYlGn",
        text=[[f"{v:.2f}" for v in row] for row in hm_df.values],
        texttemplate="%{text}",
    ))
    fig_heat.update_layout(title="Raw Factor Values Across All Stocks", height=520)
    st.plotly_chart(fig_heat, width="stretch")

    # Backtest results
    st.subheader("Backtest Results")
    if backtest_df.empty:
        st.warning(
            "The backtest could not produce results. "
            "This usually happens when the data period is too short. "
            "Switch to **3y** in the sidebar and wait for data to reload."
        )
    else:
        port_ret = backtest_df["portfolio_return"]

        m1, m2, m3, m4 = st.columns(4)
        with m1:
            st.metric("Total Return", f"{(backtest_df['portfolio_value'].iloc[-1]-1):.1%}")
            st.metric("CAGR",         f"{cagr(port_ret):.1%}")
        with m2:
            st.metric("Sharpe Ratio", f"{sharpe_ratio(port_ret):.2f}")
            st.metric("Calmar Ratio", f"{calmar_ratio(port_ret):.2f}")
        with m3:
            st.metric("Max Drawdown", f"{max_drawdown(port_ret):.1%}")
        with m4:
            try:
                bench_ret_m = bench_norm.pct_change().dropna()
                aligned     = pd.concat([port_ret, bench_ret_m], axis=1).dropna()
                if len(aligned) > 1:
                    al, be = alpha_beta(aligned.iloc[:, 0], aligned.iloc[:, 1])
                    st.metric("Alpha (ann.)", f"{al:.1%}")
                    st.metric("Beta",         f"{be:.2f}")
            except Exception:
                st.metric("Alpha (ann.)", "N/A")
                st.metric("Beta",         "N/A")

        # Equity curve
        fig_eq = go.Figure()
        fig_eq.add_trace(go.Scatter(
            x=backtest_df.index, y=backtest_df["portfolio_value"],
            name="AlphaLens Portfolio", line=dict(color="#00CC96", width=2),
        ))
        if not bench_norm.empty:
            fig_eq.add_trace(go.Scatter(
                x=bench_norm.index, y=bench_norm.values,
                name="Nifty 50", line=dict(color="#EF553B", width=2, dash="dash"),
            ))
        fig_eq.update_layout(
            title="Portfolio vs Nifty 50 — Equity Curve",
            yaxis_title="Portfolio Value (start = 1.0)", xaxis_title="Date",
        )
        st.plotly_chart(fig_eq, width="stretch")

        # Drawdown chart
        cum = (1 + port_ret).cumprod()
        dd  = (cum - cum.cummax()) / cum.cummax()
        fig_dd = go.Figure(go.Scatter(
            x=dd.index, y=dd.values, fill="tozeroy",
            line=dict(color="#EF553B"), fillcolor="rgba(239,85,59,0.25)", name="Drawdown",
        ))
        fig_dd.update_layout(
            title="Portfolio Drawdown Over Time",
            yaxis_title="Drawdown", yaxis_tickformat=".1%",
        )
        st.plotly_chart(fig_dd, width="stretch")

        # Rolling 6-month Sharpe
        rolling_sharpe = port_ret.rolling(6).apply(
            lambda x: sharpe_ratio(x) if len(x) == 6 else np.nan
        )
        fig_rs = go.Figure(go.Scatter(
            x=rolling_sharpe.index, y=rolling_sharpe.values,
            name="6M Rolling Sharpe", line=dict(color="#636EFA"),
        ))
        fig_rs.add_hline(y=1.0, line_dash="dash", line_color="green",
                         annotation_text="Sharpe = 1.0 (target)")
        fig_rs.update_layout(title="6-Month Rolling Sharpe Ratio", yaxis_title="Sharpe")
        st.plotly_chart(fig_rs, width="stretch")


# ═══════════════════════════════════════════════════════════════════════════════
# TAB 2 — ML MODEL
# ═══════════════════════════════════════════════════════════════════════════════
with tab2:
    st.subheader("XGBoost Signal Model")
    st.caption(
        "Supervised ML trained on historical factor data with walk-forward validation (no lookahead). "
        "Predicts which stocks will outperform Nifty 50 next month."
    )

    if st.button("Train ML Model", type="primary", key="train_ml"):
        try:
            with st.spinner("Building walk-forward training dataset (1–2 minutes)..."):
                X_train, y_train = build_training_data(price_data, bench_data)

            if X_train.empty:
                st.warning(
                    "Not enough historical data to train the model. "
                    "Set the data period to **3y** in the sidebar and click Train again."
                )
            else:
                with st.spinner(f"Training XGBoost on {len(X_train):,} stock-month samples..."):
                    ml_model = train_model(X_train, y_train)
                st.session_state["ml_model"] = ml_model
                st.session_state["ml_X"]     = X_train
                st.session_state["ml_y"]     = y_train
                st.success(f"Model trained on {len(X_train):,} samples.")
        except Exception as e:
            st.error(
                f"Model training failed. Set the data period to **3y** in the sidebar and try again.\n\nDetails: {e}"
            )

    if "ml_model" in st.session_state:
        ml_model = st.session_state["ml_model"]
        X_train  = st.session_state["ml_X"]
        y_train  = st.session_state["ml_y"]

        try:
            ml_ranked = predict_current(ml_model, factor_df)
        except Exception as e:
            st.error(f"Could not score stocks with ML model. Retrain the model.\n\nDetails: {e}")
            st.stop()

        c1, c2 = st.columns(2)
        with c1:
            st.subheader("ML-Ranked Stocks")
            ml_display = ml_ranked[["ml_score", "ml_rank"]].head(15).copy()
            ml_display["ml_score"] = ml_display["ml_score"].map("{:.1%}".format)
            st.dataframe(ml_display, width="stretch")

        with c2:
            st.subheader("Model Diagnostics")
            try:
                from sklearn.model_selection import cross_val_score
                with st.spinner("Running 5-fold cross-validation..."):
                    cv_scores = cross_val_score(ml_model, X_train, y_train, cv=5, scoring="accuracy")
                st.metric("CV Accuracy (mean)", f"{cv_scores.mean():.1%}", f"±{cv_scores.std():.1%}")
                base_rate = y_train.value_counts(normalize=True).get(1, 0)
                st.metric("Outperform base rate", f"{base_rate:.1%}")
            except Exception as e:
                st.warning(f"Cross-validation skipped: {e}")

            imp = pd.Series(ml_model.feature_importances_, index=FACTOR_COLUMNS).sort_values()
            fig_imp = px.bar(
                imp.reset_index(), x=0, y="index", orientation="h",
                title="XGBoost Feature Importance",
                labels={"index": "Factor", 0: "Importance"},
                color=0, color_continuous_scale="Blues",
            )
            fig_imp.update_layout(coloraxis_showscale=False)
            st.plotly_chart(fig_imp, width="stretch")

        # SHAP values
        st.subheader("SHAP — Factor Impact Explanation")
        st.caption("SHAP shows which factors drive the model's predictions on average.")
        try:
            sample_size = min(300, len(X_train))
            with st.spinner("Computing SHAP values..."):
                _, shap_vals = compute_shap_values(
                    ml_model, X_train.sample(sample_size, random_state=42)
                )
            mean_shap = pd.Series(np.abs(shap_vals).mean(axis=0), index=FACTOR_COLUMNS).sort_values()
            fig_shap = px.bar(
                mean_shap.reset_index(), x=0, y="index", orientation="h",
                title="Mean |SHAP| — Average Factor Contribution to Predictions",
                labels={"index": "Factor", 0: "Mean |SHAP|"},
                color=0, color_continuous_scale="Purples",
            )
            fig_shap.update_layout(coloraxis_showscale=False)
            st.plotly_chart(fig_shap, width="stretch")
        except Exception as e:
            st.warning(f"SHAP computation failed: {e}")

        # Factor rank vs ML rank comparison
        st.subheader("Factor Rank vs ML Rank")
        try:
            compare = pd.DataFrame({
                "Factor Rank": ranked_df["rank"],
                "ML Rank":     ml_ranked["ml_rank"],
            }).dropna()
            labels = [t.replace(".NS", "") for t in compare.index]
            fig_cmp = go.Figure()
            fig_cmp.add_trace(go.Bar(name="Factor Rank", x=labels, y=compare["Factor Rank"]))
            fig_cmp.add_trace(go.Bar(name="ML Rank",     x=labels, y=compare["ML Rank"]))
            fig_cmp.update_layout(
                barmode="group",
                title="Factor Rank vs ML Rank (lower = better)",
                yaxis_title="Rank",
            )
            st.plotly_chart(fig_cmp, width="stretch")
        except Exception as e:
            st.warning(f"Could not render rank comparison chart: {e}")


# ═══════════════════════════════════════════════════════════════════════════════
# TAB 3 — RL AGENT
# ═══════════════════════════════════════════════════════════════════════════════
with tab3:
    st.subheader("PPO Reinforcement Learning Trading Agent")
    st.caption(
        "A PPO agent learns monthly portfolio allocation by maximizing alpha (excess return vs Nifty 50). "
        "**State** = 5 factors × 25 stocks + portfolio value. "
        "**Action** = binary hold/no-hold per stock. "
        "**Reward** = monthly portfolio return − Nifty 50 return (alpha)."
    )

    ts_options = {"Fast — 5k steps": 5000, "Standard — 10k steps": 10000, "Deep — 20k steps": 20000}
    ts_label   = st.selectbox("Training budget", list(ts_options.keys()), index=1)
    timesteps  = ts_options[ts_label]

    if st.button("Train RL Agent", type="primary", key="train_rl"):
        try:
            with st.spinner(f"Training PPO agent — {timesteps:,} timesteps (may take a few minutes)..."):
                rl_model = train_rl_agent(price_data, bench_data, timesteps=timesteps)
                st.session_state["rl_model"] = rl_model
            st.success("RL agent trained successfully.")
        except Exception as e:
            st.error(
                f"RL agent training failed. Try **Fast — 5k steps** to reduce memory usage.\n\nDetails: {e}"
            )

    if "rl_model" in st.session_state:
        rl_model = st.session_state["rl_model"]

        try:
            with st.spinner("Evaluating RL agent on historical data..."):
                rl_df = evaluate_rl_agent(rl_model, price_data, bench_data)
        except Exception as e:
            st.error(f"Could not evaluate the RL agent. Try retraining it.\n\nDetails: {e}")
            rl_df = pd.DataFrame()

        if rl_df.empty:
            st.warning(
                "The RL agent did not produce enough data to display. "
                "Try retraining with more timesteps."
            )
        else:
            rl_ret = rl_df["rl_return"] if "rl_return" in rl_df.columns \
                else rl_df["rl_portfolio_value"].pct_change().dropna()

            rc1, rc2, rc3 = st.columns(3)
            with rc1:
                st.metric("RL Total Return", f"{(rl_df['rl_portfolio_value'].iloc[-1]-1):.1%}")
            with rc2:
                try:
                    st.metric("RL Sharpe Ratio", f"{sharpe_ratio(rl_ret):.2f}")
                except Exception:
                    st.metric("RL Sharpe Ratio", "N/A")
            with rc3:
                try:
                    st.metric("RL Max Drawdown", f"{max_drawdown(rl_ret):.1%}")
                except Exception:
                    st.metric("RL Max Drawdown", "N/A")

            fig_cmp = go.Figure()
            if not backtest_df.empty:
                fig_cmp.add_trace(go.Scatter(
                    x=backtest_df.index, y=backtest_df["portfolio_value"],
                    name="Factor Strategy", line=dict(color="#00CC96", width=2),
                ))
            fig_cmp.add_trace(go.Scatter(
                x=rl_df.index, y=rl_df["rl_portfolio_value"],
                name="RL Agent (PPO)", line=dict(color="#AB63FA", width=2),
            ))
            if not bench_norm.empty:
                fig_cmp.add_trace(go.Scatter(
                    x=bench_norm.index, y=bench_norm.values,
                    name="Nifty 50 Benchmark", line=dict(color="#EF553B", width=2, dash="dash"),
                ))
            fig_cmp.update_layout(
                title="Strategy Comparison — Factor vs RL Agent vs Nifty 50",
                yaxis_title="Portfolio Value (start = 1.0)",
            )
            st.plotly_chart(fig_cmp, width="stretch")


# ═══════════════════════════════════════════════════════════════════════════════
# TAB 4 — LLM ANALYST
# ═══════════════════════════════════════════════════════════════════════════════
with tab4:
    st.subheader("AI Analyst — Powered by Google Gemini")

    if os.environ.get("GEMINI_API_KEY"):
        st.success("Gemini API connected.")
    else:
        st.warning(
            "GEMINI_API_KEY is not set. The app will use rule-based analysis instead of AI. "
            "Set the key in your terminal: `$env:GEMINI_API_KEY = 'your_key'` and restart."
        )

    # Portfolio summary
    st.subheader("Portfolio Summary")
    if st.button("Generate AI Portfolio Analysis", type="primary", key="port_summary"):
        metrics_ctx = {}
        if not backtest_df.empty:
            pr = backtest_df["portfolio_return"]
            metrics_ctx = {
                "total_return":  f"{(backtest_df['portfolio_value'].iloc[-1]-1):.1%}",
                "cagr":          f"{cagr(pr):.1%}",
                "sharpe_ratio":  f"{sharpe_ratio(pr):.2f}",
                "max_drawdown":  f"{max_drawdown(pr):.1%}",
            }
        with st.spinner("Generating portfolio analysis..."):
            try:
                summary = generate_portfolio_summary(top_stocks.index.tolist(), metrics_ctx)
                st.info(summary)
            except Exception as e:
                st.error(f"Could not generate portfolio analysis: {e}")

    # Per-stock analyst note
    st.subheader("Individual Stock Analysis")
    selected = st.selectbox("Select stock", top_stocks.index.tolist())

    if st.button("Generate Analyst Note", key="stock_note"):
        row = ranked_df.loc[selected]
        factors_ctx = {
            "momentum_12_1":  float(row.get("momentum_12_1", 0)),
            "momentum_1m":    float(row.get("momentum_1m", 0)),
            "volatility_60d": float(row.get("volatility_60d", 0)),
            "rsi_14":         float(row.get("rsi_14", 50)),
            "ma_ratio":       float(row.get("ma_ratio", 1)),
        }
        ml_score = None
        if "ml_model" in st.session_state:
            try:
                ml_r = predict_current(st.session_state["ml_model"], factor_df)
                if selected in ml_r.index:
                    ml_score = float(ml_r.loc[selected, "ml_score"])
            except Exception:
                pass

        with st.spinner("Generating analyst note..."):
            try:
                note = generate_stock_analysis(
                    selected, factors_ctx, rank=int(row["rank"]), ml_score=ml_score
                )
                st.success(note)
            except Exception as e:
                st.error(f"Could not generate analyst note: {e}")

    # Chat interface
    st.subheader("Ask the AI Analyst")
    st.caption("Ask anything about the portfolio, factor signals, or specific stocks.")

    if "chat_history" not in st.session_state:
        st.session_state.chat_history = []

    for msg in st.session_state.chat_history:
        with st.chat_message(msg["role"]):
            st.write(msg["content"])

    if user_q := st.chat_input("e.g. Why is RELIANCE ranked #1? What does the Sharpe ratio mean?"):
        st.session_state.chat_history.append({"role": "user", "content": user_q})

        ctx = {
            "top_stocks":       top_stocks.index.tolist(),
            "composite_scores": top_stocks["composite_score"].to_dict()
                                if "composite_score" in top_stocks.columns else {},
            "backtest_metrics": {
                "sharpe": f"{sharpe_ratio(backtest_df['portfolio_return']):.2f}"
                          if not backtest_df.empty else "N/A",
                "cagr":   f"{cagr(backtest_df['portfolio_return']):.1%}"
                          if not backtest_df.empty else "N/A",
            },
        }

        with st.chat_message("assistant"):
            with st.spinner("Thinking..."):
                try:
                    reply = chat_with_portfolio(user_q, ctx)
                except Exception as e:
                    reply = f"Could not generate a response right now. Details: {e}"
            st.write(reply)

        st.session_state.chat_history.append({"role": "assistant", "content": reply})
