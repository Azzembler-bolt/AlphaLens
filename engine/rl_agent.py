import numpy as np
import pandas as pd
import gymnasium as gym
from gymnasium import spaces
from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import DummyVecEnv
from engine.data_pipeline import compute_factors_at_date, _get_close

FACTOR_COLUMNS = ["momentum_12_1", "momentum_1m", "volatility_60d", "rsi_14", "ma_ratio"]


class PortfolioEnv(gym.Env):
    """
    Custom gymnasium environment for monthly portfolio rebalancing.

    State:  factor scores for all stocks (5 × N) + normalized portfolio value
    Action: binary hold/no-hold for each stock (MultiBinary)
    Reward: monthly portfolio return minus Nifty 50 return (alpha)
    """

    metadata = {"render_modes": []}

    def __init__(self, price_data: dict, benchmark_data: pd.DataFrame, top_n: int = 10):
        super().__init__()
        self.price_data = price_data
        self.benchmark_data = benchmark_data
        self.top_n = top_n
        self.tickers = list(price_data.keys())
        self.n_stocks = len(self.tickers)

        sample = next(iter(price_data.values()))
        all_dates = _get_close(sample).index[252:]
        monthly = all_dates.to_series().groupby([all_dates.year, all_dates.month]).first()
        self.rebal_dates = pd.DatetimeIndex(monthly.values)

        obs_size = len(FACTOR_COLUMNS) * self.n_stocks + 1
        self.observation_space = spaces.Box(low=-10.0, high=10.0, shape=(obs_size,), dtype=np.float32)
        self.action_space = spaces.MultiBinary(self.n_stocks)

        self._factor_cache: dict = {}
        self.reset()

    def _get_factor_vec(self, date: pd.Timestamp) -> np.ndarray:
        """Factor vector for all stocks at date, cached per date."""
        if date in self._factor_cache:
            return self._factor_cache[date]

        factor_df = compute_factors_at_date(self.price_data, date)
        vec = []
        for ticker in self.tickers:
            if ticker in factor_df.index:
                row = factor_df.loc[ticker]
                vec.extend([row.get(f, 0.0) for f in FACTOR_COLUMNS])
            else:
                vec.extend([0.0] * len(FACTOR_COLUMNS))

        arr = np.nan_to_num(np.array(vec, dtype=np.float32), nan=0.0)
        self._factor_cache[date] = arr
        return arr

    def _obs(self) -> np.ndarray:
        factor_vec = self._get_factor_vec(self.rebal_dates[self.step_idx])
        port_norm = np.array([self.portfolio_value / self.initial_value], dtype=np.float32)
        return np.append(factor_vec, port_norm)

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        self.step_idx = 0
        self.portfolio_value = 1.0
        self.initial_value = 1.0
        return self._obs(), {}

    def step(self, action: np.ndarray):
        if self.step_idx >= len(self.rebal_dates) - 1:
            return self._obs(), 0.0, True, False, {"port_return": 0.0}

        current_date = self.rebal_dates[self.step_idx]
        next_date = self.rebal_dates[self.step_idx + 1]

        selected = [self.tickers[i] for i in range(self.n_stocks) if action[i] == 1]
        if not selected:
            selected = self.tickers[: self.top_n]

        returns = []
        for ticker in selected:
            try:
                close = _get_close(self.price_data[ticker])
                period = close[(close.index >= current_date) & (close.index <= next_date)]
                if len(period) >= 2:
                    returns.append(float((period.iloc[-1] / period.iloc[0]) - 1))
            except Exception:
                continue

        port_return = float(np.mean(returns)) if returns else 0.0

        bench_close = _get_close(self.benchmark_data)
        bench_period = bench_close[(bench_close.index >= current_date) & (bench_close.index <= next_date)]
        bench_return = float((bench_period.iloc[-1] / bench_period.iloc[0]) - 1) if len(bench_period) >= 2 else 0.0

        reward = port_return - bench_return  # alpha as reward
        self.portfolio_value *= 1 + port_return
        self.step_idx += 1

        done = self.step_idx >= len(self.rebal_dates) - 1
        return self._obs(), reward, done, False, {"port_return": port_return}


def train_rl_agent(price_data: dict, benchmark_data: pd.DataFrame, timesteps: int = 10000) -> PPO:
    """Train PPO agent on the portfolio environment."""
    env = DummyVecEnv([lambda: PortfolioEnv(price_data, benchmark_data)])
    model = PPO(
        "MlpPolicy",
        env,
        learning_rate=3e-4,
        n_steps=64,
        batch_size=32,
        n_epochs=5,
        verbose=0,
    )
    model.learn(total_timesteps=timesteps)
    return model


def evaluate_rl_agent(model: PPO, price_data: dict, benchmark_data: pd.DataFrame) -> pd.DataFrame:
    """Run trained RL agent on full historical data, return equity curve."""
    env = PortfolioEnv(price_data, benchmark_data)
    obs, _ = env.reset()

    results = []
    portfolio_value = 1.0

    while True:
        action, _ = model.predict(obs, deterministic=True)
        obs, reward, done, _, info = env.step(action)

        port_return = info.get("port_return", 0.0)
        portfolio_value *= 1 + port_return

        if env.step_idx > 0 and env.step_idx <= len(env.rebal_dates):
            results.append({
                "date": env.rebal_dates[env.step_idx - 1],
                "rl_portfolio_value": portfolio_value,
                "rl_return": port_return,
            })

        if done:
            break

    return pd.DataFrame(results).set_index("date") if results else pd.DataFrame()
