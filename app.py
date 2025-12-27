import streamlit as st
import yfinance as yf
from prophet import Prophet
import pandas as pd
import numpy as np
import plotly.graph_objects as go
from sklearn.linear_model import LinearRegression

# --- 1. スマホ・LINE最適化設定 ---
st.set_page_config(
    page_title="Nikkei 225 AI Simulator", 
    layout="wide",
    initial_sidebar_state="collapsed" # LINEで開いた時にサイドバーを自動で閉じる
)

# CSSの修正: unsafe_allow_html=True に修正しました
st.markdown("""
    <style>
    /* メトリクスの文字サイズ調整 */
    [data-testid="stMetricValue"] { font-size: 1.6rem !important; }
    /* 全体の余白を詰めてスマホで見やすく */
    .main .block-container { padding: 1rem 1rem !important; }
    /* タイトルの装飾 */
    h1 { font-size: 1.8rem !important; color: #1E3A8A; }
    </style>
    """, unsafe_allow_html=True)

st.title("🚀 Nikkei 225 AI Predictor")

# --- 2. サイドバーの設定 ---
with st.sidebar:
    st.header("🎛 シミュレーション設定")
    prediction_days = st.slider("予測期間（日）", 30, 730, 365)
    mode = st.radio("シナリオを選択", ["通常（AI予測）", "バブル加速🚀", "バブル崩壊📉"])
    volatility = st.slider("ゆらぎ強度", 0.1, 2.0, 0.7)
    st.info("左上の「×」で閉じてグラフを全画面で確認できます。")

# --- 3. データの読み込み ---
@st.cache_data
def load_data():
    data = yf.download("^N225", start="2014-01-01")
    df = data['Close'].reset_index()
    return df

df_raw = load_data()
df_p = pd.DataFrame()
df_p['ds'] = pd.to_datetime(df_raw.iloc[:, 0]).dt.tz_localize(None)
df_p['y'] = pd.to_numeric(df_raw.iloc[:, 1].squeeze())

# --- 4. AI予測モデル ---
model = Prophet(daily_seasonality=True, interval_width=0.8, changepoint_prior_scale=0.15)
model.fit(df_p)
future = model.make_future_dataframe(periods=prediction_days)
forecast = model.predict(future)

# --- 5. 接続・ゆらぎロジック ---
last_date, last_price = df_p['ds'].iloc[-1], df_p['y'].iloc[-1]
X_recent = np.array(range(14)).reshape(-1, 1)
y_recent = df_p['y'].tail(14).values
lr_model = LinearRegression().fit(X_recent, y_recent)
current_slope = lr_model.coef_[0]

is_future = forecast['ds'] > last_date
pred_idx = forecast.index[is_future]
np.random.seed(42)
noise = np.cumsum(np.random.normal(18, 125 * volatility, len(pred_idx)))

if mode == "通常（AI予測）":
    line_color = "#008000"
    status = "トレンド継続"
elif mode == "バブル加速🚀":
    line_color = "#0000FF"
    for i, idx in enumerate(pred_idx):
        day = i + 1
        forecast.loc[idx, 'yhat'] *= (1 + (0.00012 * day) - abs(0.025 * np.sin(day / 25)))
    status = "上昇加速"
else:
    line_color = "#FF0000"
    crash_peak = prediction_days // 4
    for i, idx in enumerate(pred_idx):
        day = i + 1
        if day < crash_peak:
            factor = 1 - (0.30 * (np.sin((day / crash_peak) * (np.pi / 2))**2))
        else:
            rec_days = day - crash_peak
            factor = 0.70 + (0.15 * (1 - np.exp(-rec_days / 120)))
        forecast.loc[idx, 'yhat'] *= factor
    status = "調整と回復"

# 接続スムージング (30日間ブレンド)
blend_period = 30
for i, idx in enumerate(pred_idx[:blend_period]):
    w = (i + 1) / blend_period
    forecast.loc[idx, 'yhat'] = ((last_price + current_slope * (i + 1)) * (1 - w)) + (forecast.loc[idx, 'yhat'] * w)

for i, idx in enumerate(pred_idx):
    forecast.loc[idx, 'yhat'] += noise[i]

# --- 6. チャート描画 ---
fig = go.Figure()
# 想定変動範囲
fig.add_trace(go.Scatter(x=forecast['ds'], y=forecast['yhat_upper'], mode='lines', line=dict(width=0), showlegend=False))
fig.add_trace(go.Scatter(x=forecast['ds'], y=forecast['yhat_lower'], mode='lines', line=dict(width=0), fill='tonexty', fillcolor='rgba(0, 100, 255, 0.15)', name='想定変動範囲'))
# 実績値
fig.add_trace(go.Scatter(x=df_p['ds'], y=df_p['y'], mode='lines', line=dict(color='#333333', width=1.5), name='実績値'))
# 予測値
future_dates = pd.concat([pd.Series([last_date]), forecast.loc[is_future, 'ds']])
future_prices = pd.concat([pd.Series([last_price]), forecast.loc[is_future, 'yhat']])
fig.add_trace(go.Scatter(x=future_dates, y=future_prices, mode='lines', line=dict(color=line_color, width=3.5), name='AI予測'))

fig.update_layout(
    template='plotly_white',
    height=450, # LINE画面で見やすい高さ
    margin=dict(l=10, r=10, t=10, b=10),
    legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
    hovermode="x unified",
    xaxis=dict(showgrid=False),
    yaxis=dict(tickformat=',d')
)
fig.update_xaxes(range=[last_date - pd.Timedelta(days=500), forecast['ds'].iloc[-1]])

st.plotly_chart(fig, use_container_width=True, config={'displayModeBar': False})

# --- 7. メトリクス (LINE向けにコンパクト化) ---
st.markdown(f"#### 診断結果: **{status}**")
m1, m2 = st.columns(2)
m1.metric("現在価格", f"{last_price:,.0f}円")
m2.metric(f"{prediction_days}日後", f"{future_prices.iloc[-1]:,.0f}円", f"{((future_prices.iloc[-1]-last_price)/last_price)*100:+.1f}%")

st.caption("※過去データから算出したシミュレーションです。投資判断は自己責任でお願いします。")
