import streamlit as st
import yfinance as yf
from prophet import Prophet
import pandas as pd
import numpy as np
import plotly.graph_objects as go
from sklearn.linear_model import LinearRegression

# --- 1. 画面構成と概要説明 ---
st.set_page_config(page_title="Nikkei 225 AI Simulator", layout="wide")
st.title("🚀 Next-Gen Nikkei 225 Predictor")

st.markdown("""
### **このアプリについて**
最新の機械学習ロジックにより、実績からの滑らかな連続性と「相場の勢い」を再現しました。
* **実績値（黒線）**: 現在までの実際の価格推移。
* **AIシミュレーション（カラー太線）**: 直近の勢いを引き継ぎ、自然なゆらぎを伴う未来予測。
* **想定変動範囲**: ブルーの帯で、過去の傾向から算出した「通常のゆらぎ」の範囲を可視化。
""")

# --- 2. サイドバーの設定 ---
with st.sidebar:
    st.header("🎛 シナリオ・パラメータ")
    prediction_days = st.slider("予測期間（日）", 30, 730, 365)
    mode = st.radio(
        "予測シナリオを選択", 
        ["通常（AI予測）", "AIバブル加速（押し目あり）🚀", "AIバブル崩壊（調整と回復）📉"]
    )
    volatility = st.slider("市場のゆらぎ強度", 0.1, 2.0, 0.7)
    st.markdown("---")
    st.caption("※データ提供: Yahoo Finance / モデル: Prophet + Scikit-learn")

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

# --- 4. AI予測モデルの学習 ---
# 最近の上昇トレンドを重視するため、変化点感度（prior_scale）をやや高めに設定
model = Prophet(
    daily_seasonality=True, 
    interval_width=0.8,
    changepoint_prior_scale=0.15 
)
model.fit(df_p)
future = model.make_future_dataframe(periods=prediction_days)
forecast = model.predict(future)

# --- 5. プロフェッショナルな接続・ゆらぎロジック ---
last_date = df_p['ds'].iloc[-1]
last_price = df_p['y'].iloc[-1]

# 直近14日間のデータで「今の勢い」を線形回帰で計算
X_recent = np.array(range(14)).reshape(-1, 1)
y_recent = df_p['y'].tail(14).values
lr_model = LinearRegression().fit(X_recent, y_recent)
current_slope = lr_model.coef_[0]

is_future = forecast['ds'] > last_date
pred_idx = forecast.index[is_future]

# 株価らしい「累積的なゆらぎ」の生成（強気バイアス付き）
np.random.seed(42)
noise = np.cumsum(np.random.normal(18, 125 * volatility, len(pred_idx)))

# シナリオ別の計算
if mode == "通常（AI予測）":
    line_color = "#008000" # 濃い緑
    status_msg = "AI標準予測（強気トレンド維持）"
elif mode == "AIバブル加速（押し目あり）🚀":
    line_color = "#0000FF" # 青
    for i, idx in enumerate(pred_idx):
        day = i + 1
        accel = 1 + (0.00012 * day)
        dip = 0.025 * np.sin(day / 25)
        forecast.loc[idx, 'yhat'] *= (accel - abs(dip))
    status_msg = "強気相場（上昇加速シナリオ）"
else: # AIバブル崩壊
    line_color = "#FF0000" # 赤
    crash_peak = prediction_days // 4
    for i, idx in enumerate(pred_idx):
        day = i + 1
        if day < crash_peak:
            factor = 1 - (0.30 * (np.sin((day / crash_peak) * (np.pi / 2))**2))
        else:
            rec_days = day - crash_peak
            factor = 0.70 + (0.15 * (1 - np.exp(-rec_days / 120)))
        forecast.loc[idx, 'yhat'] *= factor
    status_msg = "市場調整と底打ち後の回復"

# 接続部のスムージング（30日間かけて実績の勢いからAI予測へ移行）
blend_period = 30
for i, idx in enumerate(pred_idx[:blend_period]):
    weight = (i + 1) / blend_period
    momentum_price = last_price + (current_slope * (i + 1))
    forecast.loc[idx, 'yhat'] = (momentum_price * (1 - weight)) + (forecast.loc[idx, 'yhat'] * weight)

# 全体に「ゆらぎ」を加算
for i, idx in enumerate(pred_idx):
    forecast.loc[idx, 'yhat'] += noise[i]

# --- 6. チャートの作成（Plotly） ---
fig = go.Figure()

# A. 想定変動範囲（塗りつぶし）
fig.add_trace(go.Scatter(
    x=forecast['ds'], y=forecast['yhat_upper'],
    mode='lines', line=dict(width=0), showlegend=False
))
fig.add_trace(go.Scatter(
    x=forecast['ds'], y=forecast['yhat_lower'], 
    mode='lines', line=dict(width=0), 
    fill='tonexty', fillcolor='rgba(0, 100, 255, 0.2)', # 視認性向上のための濃度設定
    name='想定変動範囲'
))

# B. 実績値（濃い黒）
fig.add_trace(go.Scatter(
    x=df_p['ds'], y=df_p['y'],
    mode='lines', 
    line=dict(color='#000000', width=1.5),
    name='実績値'
))

# C. AI予測値（連結処理）
future_dates = pd.concat([pd.Series([last_date]), forecast.loc[is_future, 'ds']])
future_prices = pd.concat([pd.Series([last_price]), forecast.loc[is_future, 'yhat']])

fig.add_trace(go.Scatter(
    x=future_dates, 
    y=future_prices,
    mode='lines', 
    line=dict(color=line_color, width=4),
    name='AIシミュレーション'
))

# レイアウト調整
fig.update_layout(
    template='plotly_white',
    height=600,
    margin=dict(l=10, r=10, t=20, b=20),
    legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
    hovermode="x unified",
    yaxis=dict(tickformat=',d')
)

# ズーム設定（直近1年半を表示）
fig.update_xaxes(range=[last_date - pd.Timedelta(days=550), forecast['ds'].iloc[-1]])

st.plotly_chart(fig, use_container_width=True)

# --- 7. メトリクス ---
col1, col2, col3 = st.columns(3)
final_p = future_prices.iloc[-1]
with col1: st.metric("現在価格", f"{last_price:,.0f}円")
with col2: st.metric(f"{prediction_days}日後の予測", f"{final_p:,.0f}円", f"{((final_p-last_price)/last_price)*100:+.2f}%")
with col3: st.metric("市場診断", status_msg)