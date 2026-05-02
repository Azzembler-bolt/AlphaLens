import os
import json
import google.generativeai as genai

_model_instance = None


def _get_model():
    """Initialize Gemini model lazily."""
    global _model_instance
    if _model_instance is not None:
        return _model_instance
    api_key = os.environ.get("GEMINI_API_KEY")
    if not api_key:
        return None
    genai.configure(api_key=api_key)
    _model_instance = genai.GenerativeModel("gemini-1.5-flash")
    return _model_instance


def _fallback_analysis(ticker: str, factors: dict, rank: int) -> str:
    """Rule-based fallback when API is unavailable."""
    name = ticker.replace(".NS", "")
    mom = factors.get("momentum_12_1", 0)
    vol = factors.get("volatility_60d", 0)
    rsi = factors.get("rsi_14", 50)
    signal = "strong upward momentum" if mom > 0 else "weak momentum"
    rsi_note = "overbought (RSI>70)" if rsi > 70 else "oversold (RSI<30)" if rsi < 30 else "neutral RSI"
    return (
        f"{name} ranks #{rank} due to {signal} ({mom:.1%} over 12 months). "
        f"Annualized volatility is {vol:.1%} and RSI stands at {rsi:.0f} ({rsi_note}). "
        f"{'Caution: RSI suggests limited upside short-term.' if rsi > 65 else 'Factor profile supports inclusion in the portfolio.'}"
    )


def generate_stock_analysis(ticker: str, factors: dict, rank: int, ml_score: float = None) -> str:
    """Generate a 3-sentence analyst note for a stock using Gemini."""
    model = _get_model()
    if model is None:
        return _fallback_analysis(ticker, factors, rank)

    ml_line = f"\n- ML outperformance probability: {ml_score:.1%}" if ml_score is not None else ""
    factor_text = "\n".join(f"- {k}: {v:.4f}" for k, v in factors.items())

    prompt = f"""You are a quantitative analyst at an Indian equity investment firm.
Write a concise 3-sentence analyst note for this NSE-listed stock.

Stock: {ticker.replace('.NS', '')} (NSE: {ticker})
Current factor rank: #{rank} out of 25 Nifty 50 stocks
Factor data:
{factor_text}{ml_line}

Your note must cover:
1. Why this stock ranks where it does (reference specific numbers)
2. The strongest buy or risk signal in the data
3. One key risk to watch

Keep it under 90 words. Be quantitative and professional."""

    try:
        response = model.generate_content(prompt)
        return response.text.strip()
    except Exception as e:
        return _fallback_analysis(ticker, factors, rank)


def generate_portfolio_summary(top_stocks: list, metrics: dict) -> str:
    """Generate a portfolio-level summary using Gemini."""
    model = _get_model()
    if model is None:
        return "Set GEMINI_API_KEY to enable AI portfolio analysis. Using factor-based signals only."

    stocks_text = ", ".join(t.replace(".NS", "") for t in top_stocks)
    metrics_text = "\n".join(f"- {k}: {v}" for k, v in metrics.items())

    prompt = f"""You are a quantitative portfolio manager analyzing an Indian equity factor portfolio.

Current top holdings: {stocks_text}
Portfolio performance metrics:
{metrics_text}

In 3-4 sentences, provide a professional assessment covering:
- The portfolio's factor exposure (momentum, volatility, trend)
- Risk profile vs passive Nifty 50 investment
- One actionable observation for the investor

Be specific, data-driven, and concise."""

    try:
        response = model.generate_content(prompt)
        return response.text.strip()
    except Exception as e:
        return f"Analysis unavailable: {e}"


def chat_with_portfolio(question: str, context: dict) -> str:
    """Answer user questions about the portfolio using Gemini."""
    model = _get_model()
    if model is None:
        return "Set GEMINI_API_KEY environment variable to enable AI chat."

    prompt = f"""You are an expert quantitative analyst for an Indian equity factor portfolio (AlphaLens).
Answer the user's question using the portfolio context provided.

Portfolio context:
{json.dumps(context, indent=2, default=str)}

User question: {question}

Answer in 2-3 sentences. Be specific and quantitative. Reference actual stock names or numbers when relevant."""

    try:
        response = model.generate_content(prompt)
        return response.text.strip()
    except Exception as e:
        return f"Could not generate response: {e}"
