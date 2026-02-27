import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from datetime import datetime, timedelta
from collections import defaultdict
import warnings
from typing import Dict, Optional, Tuple, List
import pytz
from scipy import stats

warnings.filterwarnings("ignore")


# ─────────────────────────────────────────────
#  SILVER BULLET ANALYZER
# ─────────────────────────────────────────────

class SilverBulletAnalyzer:
    def __init__(self, asset_name="NQ", timeframe="15M", tick_size=0.25, min_fvg_size=2.0):
        self.asset_name = asset_name.upper()
        self.timeframe = timeframe
        self.tick_size = tick_size
        self.min_fvg_size = min_fvg_size
        self.data = None
        self.sb_results = defaultdict(lambda: defaultdict(dict))
        self.asset_config = self._get_asset_config()

        self.silver_bullet_windows = {
            'London_Kill_Zone': {'start_hour': 3,  'end_hour': 4,  'name': 'London Kill Zone'},
            'New_York_AM':      {'start_hour': 10, 'end_hour': 11, 'name': 'New York AM'},
            'New_York_Lunch':   {'start_hour': 14, 'end_hour': 15, 'name': 'New York Lunch'},
        }

    def _get_asset_config(self):
        configs = {
            'GC':      {'name': 'Gold Futures',    'precision': 2, 'currency': '$', 'point_value': 0.10},
            'NQ':      {'name': 'NASDAQ Futures',  'precision': 2, 'currency': '$', 'point_value': 0.25},
            'ES':      {'name': 'S&P 500 Futures', 'precision': 2, 'currency': '$', 'point_value': 0.25},
            'DEFAULT': {'name': 'Generic Asset',   'precision': 2, 'currency': '$', 'point_value': 0.01},
        }
        return configs.get(self.asset_name, configs['DEFAULT'])

    def load_csv_data(self, csv_path):
        df = pd.read_csv(csv_path)
        df.columns = df.columns.str.strip()
        time_col = None
        for col in df.columns:
            if col.lower() in ['time', 'date', 'datetime', 'timestamp']:
                time_col = col
                break
        if time_col is None:
            time_col = df.columns[0]

        formats = [
            '%m/%d/%Y %H:%M', '%m/%d/%y %H:%M',
            '%Y-%m-%d %H:%M:%S', '%Y-%m-%d %H:%M',
            '%m/%d/%Y %H:%M:%S',
        ]
        parsed = False
        for fmt in formats:
            try:
                df['Time'] = pd.to_datetime(df[time_col], format=fmt)
                parsed = True
                break
            except ValueError:
                continue
        if not parsed:
            df['Time'] = pd.to_datetime(df[time_col], infer_datetime_format=True)

        if df['Time'].dt.tz is None:
            df['Time'] = df['Time'].dt.tz_localize('UTC')
        df['Time'] = df['Time'].dt.tz_convert(pytz.timezone('US/Eastern'))
        df = df.set_index('Time')

        for col in ['Open', 'High', 'Low', 'Close', 'Volume']:
            if col in df.columns:
                df[col] = pd.to_numeric(df[col], errors='coerce')
        df = df.dropna(subset=['Open', 'High', 'Low', 'Close'])
        return df

    def identify_fair_value_gaps(self, df):
        df = df.copy()
        df['bullish_fvg'] = False
        df['bearish_fvg'] = False
        df['fvg_high'] = np.nan
        df['fvg_low']  = np.nan
        df['fvg_size'] = np.nan
        for i in range(1, len(df) - 1):
            prev_high = df.iloc[i-1]['High']
            prev_low  = df.iloc[i-1]['Low']
            next_low  = df.iloc[i+1]['Low']
            next_high = df.iloc[i+1]['High']
            # Bullish FVG: gap between prev candle high and next candle low (price moved up fast)
            if prev_high < next_low:
                gap = next_low - prev_high
                if gap >= self.min_fvg_size:
                    df.iloc[i, df.columns.get_loc('bullish_fvg')] = True
                    df.iloc[i, df.columns.get_loc('fvg_low')]  = prev_high
                    df.iloc[i, df.columns.get_loc('fvg_high')] = next_low
                    df.iloc[i, df.columns.get_loc('fvg_size')] = gap
            # Bearish FVG: gap between prev candle low and next candle high (price moved down fast)
            if prev_low > next_high:
                gap = prev_low - next_high
                if gap >= self.min_fvg_size:
                    df.iloc[i, df.columns.get_loc('bearish_fvg')] = True
                    df.iloc[i, df.columns.get_loc('fvg_high')] = prev_low
                    df.iloc[i, df.columns.get_loc('fvg_low')]  = next_high
                    df.iloc[i, df.columns.get_loc('fvg_size')] = gap
        return df

    def identify_liquidity_levels(self, df, lookback=16):
        df = df.copy()
        df['recent_high'] = df['High'].rolling(lookback, min_periods=5).max()
        df['recent_low']  = df['Low'].rolling(lookback, min_periods=5).min()
        df['short_high']  = df['High'].rolling(12, min_periods=3).max()
        df['short_low']   = df['Low'].rolling(12, min_periods=3).min()
        df['prev_high']   = df['High'].shift(1)
        df['prev_low']    = df['Low'].shift(1)
        df['swing_high']  = False
        df['swing_low']   = False
        window = 5
        for i in range(window, len(df) - window):
            if df.iloc[i]['High'] == df.iloc[i-window:i+window+1]['High'].max():
                df.iloc[i, df.columns.get_loc('swing_high')] = True
            if df.iloc[i]['Low'] == df.iloc[i-window:i+window+1]['Low'].min():
                df.iloc[i, df.columns.get_loc('swing_low')] = True
        return df

    def identify_silver_bullet_setups(self, df):
        """
        TRUE ICT Silver Bullet Logic:
        - BULLISH: Price sweeps SELL-SIDE liquidity (takes out lows) → then forms bullish FVG → go LONG
        - BEARISH: Price sweeps BUY-SIDE liquidity (takes out highs) → then forms bearish FVG → go SHORT

        Sell-side liquidity = stops resting below recent lows (sweep = price dips below those lows)
        Buy-side  liquidity = stops resting above recent highs (sweep = price pops above those highs)
        """
        df = df.copy()
        df['hour'] = df.index.hour
        df['sb_window'] = 'None'

        # Track sweeps separately by direction
        df['sweep_sellside'] = False   # low was taken out  → fuel for rally (bullish)
        df['sweep_buyside']  = False   # high was taken out → fuel for decline (bearish)

        df.loc[df['hour'] == 3,  'sb_window'] = 'London_Kill_Zone'
        df.loc[df['hour'] == 10, 'sb_window'] = 'New_York_AM'
        df.loc[df['hour'] == 14, 'sb_window'] = 'New_York_Lunch'

        for i in range(1, len(df)):
            if df.iloc[i]['sb_window'] == 'None':
                continue
            row = df.iloc[i]

            # ── Sell-side liquidity swept (lows taken out) ──────────────
            # Signals potential BULLISH reversal
            if not pd.isna(row['prev_low']) and row['Low'] < row['prev_low']:
                df.iloc[i, df.columns.get_loc('sweep_sellside')] = True
            if not pd.isna(row['short_low']) and row['Low'] < row['short_low']:
                df.iloc[i, df.columns.get_loc('sweep_sellside')] = True
            if not pd.isna(row['recent_low']) and row['Low'] < row['recent_low']:
                df.iloc[i, df.columns.get_loc('sweep_sellside')] = True

            # ── Buy-side liquidity swept (highs taken out) ──────────────
            # Signals potential BEARISH reversal
            if not pd.isna(row['prev_high']) and row['High'] > row['prev_high']:
                df.iloc[i, df.columns.get_loc('sweep_buyside')] = True
            if not pd.isna(row['short_high']) and row['High'] > row['short_high']:
                df.iloc[i, df.columns.get_loc('sweep_buyside')] = True
            if not pd.isna(row['recent_high']) and row['High'] > row['recent_high']:
                df.iloc[i, df.columns.get_loc('sweep_buyside')] = True

        return df

    def create_trading_signals(self, df):
        """
        Signal logic follows TRUE ICT Silver Bullet:

        LONG  (BUY):
          - Sell-side liquidity swept (lows taken out)  ← the trigger / inducement
          - THEN a bullish FVG forms                    ← the entry model
          → Entry at FVG high, stop below FVG low

        SHORT (SELL):
          - Buy-side liquidity swept (highs taken out)  ← the trigger / inducement
          - THEN a bearish FVG forms                    ← the entry model
          → Entry at FVG low, stop above FVG high

        Pure FVG fallback (no confirmed sweep) and pure sweep fallback
        are kept as lower-priority setups but labelled accordingly.
        """
        df = df.copy()
        df['sb_signal']  = 'NONE'
        df['sb_entry']   = np.nan
        df['sb_stop']    = np.nan
        df['sb_target']  = np.nan
        df['sb_rr']      = np.nan
        df['setup_type'] = 'NONE'

        for idx, row in df[df['sb_window'] != 'None'].iterrows():
            sig = False

            # ── Priority 1: Full Silver Bullet ──────────────────────────
            # BULLISH: sell-side swept + bullish FVG → LONG
            if row['bullish_fvg'] and row['sweep_sellside']:
                df.loc[idx, 'sb_signal']  = 'BUY'
                df.loc[idx, 'sb_entry']   = row['fvg_high']
                df.loc[idx, 'sb_stop']    = row['fvg_low'] - self.tick_size
                df.loc[idx, 'sb_target']  = row['fvg_high'] + max(row['fvg_size'] * 2, 10 * self.tick_size)
                df.loc[idx, 'setup_type'] = 'SB_BULL_FULL'
                sig = True

            # BEARISH: buy-side swept + bearish FVG → SHORT
            elif row['bearish_fvg'] and row['sweep_buyside']:
                df.loc[idx, 'sb_signal']  = 'SELL'
                df.loc[idx, 'sb_entry']   = row['fvg_low']
                df.loc[idx, 'sb_stop']    = row['fvg_high'] + self.tick_size
                df.loc[idx, 'sb_target']  = row['fvg_low'] - max(row['fvg_size'] * 2, 10 * self.tick_size)
                df.loc[idx, 'setup_type'] = 'SB_BEAR_FULL'
                sig = True

            # ── Priority 2: FVG only (no confirmed sweep) ───────────────
            elif row['bullish_fvg']:
                df.loc[idx, 'sb_signal']  = 'BUY'
                df.loc[idx, 'sb_entry']   = row['fvg_high']
                df.loc[idx, 'sb_stop']    = row['fvg_low'] - self.tick_size
                df.loc[idx, 'sb_target']  = row['fvg_high'] + max(row['fvg_size'] * 1.5, 8 * self.tick_size)
                df.loc[idx, 'setup_type'] = 'FVG_ONLY_BULL'
                sig = True

            elif row['bearish_fvg']:
                df.loc[idx, 'sb_signal']  = 'SELL'
                df.loc[idx, 'sb_entry']   = row['fvg_low']
                df.loc[idx, 'sb_stop']    = row['fvg_high'] + self.tick_size
                df.loc[idx, 'sb_target']  = row['fvg_low'] - max(row['fvg_size'] * 1.5, 8 * self.tick_size)
                df.loc[idx, 'setup_type'] = 'FVG_ONLY_BEAR'
                sig = True

            # ── Priority 3: Sweep only (no FVG formed) ──────────────────
            elif row['sweep_sellside']:
                # Sell-side swept → anticipate long
                df.loc[idx, 'sb_signal']  = 'BUY'
                df.loc[idx, 'sb_entry']   = row['High']
                df.loc[idx, 'sb_stop']    = row['Low'] - self.tick_size
                df.loc[idx, 'sb_target']  = row['High'] + max(row['High'] - row['Low'], 15 * self.tick_size)
                df.loc[idx, 'setup_type'] = 'SWEEP_ONLY_BULL'
                sig = True

            elif row['sweep_buyside']:
                # Buy-side swept → anticipate short
                df.loc[idx, 'sb_signal']  = 'SELL'
                df.loc[idx, 'sb_entry']   = row['Low']
                df.loc[idx, 'sb_stop']    = row['High'] + self.tick_size
                df.loc[idx, 'sb_target']  = row['Low'] - max(row['High'] - row['Low'], 15 * self.tick_size)
                df.loc[idx, 'setup_type'] = 'SWEEP_ONLY_BEAR'
                sig = True

            if sig:
                risk   = abs(df.loc[idx, 'sb_entry'] - df.loc[idx, 'sb_stop'])
                reward = abs(df.loc[idx, 'sb_target'] - df.loc[idx, 'sb_entry'])
                if risk > 0:
                    df.loc[idx, 'sb_rr'] = reward / risk

        return df

    def build_trade_log(self, df):
        signals = df[df['sb_signal'] != 'NONE'].copy()
        records = []
        for i, (idx, row) in enumerate(signals.iterrows()):
            direction = row['sb_signal']
            entry  = row['sb_entry']
            stop   = row['sb_stop']
            target = row['sb_target']
            risk   = abs(entry - stop)
            reward = abs(target - entry)
            loc    = df.index.get_loc(idx)
            future = df.iloc[loc+1:loc+20]
            outcome = None
            pnl_pts = 0.0
            for _, f in future.iterrows():
                if direction == 'BUY':
                    if f['Low'] <= stop:    outcome = 'LOSS'; pnl_pts = -risk;  break
                    if f['High'] >= target: outcome = 'WIN';  pnl_pts = reward; break
                else:
                    if f['High'] >= stop:   outcome = 'LOSS'; pnl_pts = -risk;  break
                    if f['Low'] <= target:  outcome = 'WIN';  pnl_pts = reward; break
            if outcome is None:
                outcome = 'SCRATCH'
            records.append({
                'datetime':   idx,
                'window':     row['sb_window'],
                'setup_type': row['setup_type'],
                'direction':  direction,
                'entry':      entry,
                'stop':       stop,
                'target':     target,
                'risk_pts':   risk,
                'reward_pts': reward,
                'rr':         row['sb_rr'],
                'outcome':    outcome,
                'pnl_pts':    pnl_pts,
            })
        return pd.DataFrame(records)


# ─────────────────────────────────────────────
#  MONTE CARLO ENGINE
# ─────────────────────────────────────────────

class MonteCarloDB:

    def __init__(
        self,
        trade_log: pd.DataFrame,
        initial_capital: float = 100_000.0,
        risk_per_trade_pct: float = 1.0,
        n_simulations: int = 1_000,
        n_forward_trades: int = 252,
        noise_sigma: float = 0.10,
        random_seed: int = 42,
    ):
        self.trade_log       = trade_log.copy()
        self.initial_capital = initial_capital
        self.risk_pct        = risk_per_trade_pct / 100.0
        self.n_sims          = n_simulations
        self.n_trades        = n_forward_trades
        self.noise_sigma     = noise_sigma
        self.rng             = np.random.default_rng(random_seed)
        self._prepare_distributions()

    def _prepare_distributions(self):
        log    = self.trade_log[self.trade_log['outcome'] != 'SCRATCH'].copy()
        if len(log) == 0:
            raise ValueError("No resolved trades (WIN/LOSS) in trade log.")
        wins   = log[log['outcome'] == 'WIN']
        losses = log[log['outcome'] == 'LOSS']
        self.win_rate            = len(wins) / len(log)
        self.loss_rate           = 1 - self.win_rate
        self.n_trades_historical = len(log)
        win_r  = (wins['reward_pts']   / wins['risk_pts']).clip(0.1, 20).values
        loss_r = (losses['reward_pts'] / losses['risk_pts']).clip(0.1, 20).values
        self.win_r_pool  = win_r  if len(win_r)  > 0 else np.array([1.5])
        self.loss_r_pool = loss_r if len(loss_r) > 0 else np.array([1.0])

        self.setup_stats = {}
        for stype, grp in log.groupby('setup_type'):
            w = (grp['outcome'] == 'WIN').sum()
            self.setup_stats[stype] = {
                'win_rate': w / len(grp), 'count': len(grp), 'avg_rr': grp['rr'].mean()
            }
        self.window_stats = {}
        for win, grp in log.groupby('window'):
            w = (grp['outcome'] == 'WIN').sum()
            self.window_stats[win] = {
                'win_rate': w / len(grp), 'count': len(grp), 'avg_rr': grp['rr'].mean()
            }

    def _simulate_one_path(self):
        equity = self.initial_capital
        curve  = [equity]
        peak   = equity
        mdd    = 0.0
        for _ in range(self.n_trades):
            risk_dollars = equity * self.risk_pct
            is_win = self.rng.random() < self.win_rate
            if is_win:
                r = max(0.1, self.rng.choice(self.win_r_pool) + self.rng.normal(0, self.noise_sigma))
                equity += risk_dollars * r
            else:
                r = max(0.1, self.rng.choice(self.loss_r_pool) + self.rng.normal(0, self.noise_sigma))
                equity -= risk_dollars * 1.0
            equity = max(equity, 0.0)
            curve.append(equity)
            if equity > peak: peak = equity
            dd = (peak - equity) / peak if peak > 0 else 0
            mdd = max(mdd, dd)
        return np.array(curve), mdd

    def run(self) -> Dict:
        print(f"\n🎲 MONTE CARLO SIMULATION")
        print(f"   Simulations   : {self.n_sims:,}")
        print(f"   Forward trades: {self.n_trades:,}")
        print(f"   Initial capital: ${self.initial_capital:,.0f}")
        print(f"   Risk per trade : {self.risk_pct*100:.1f}%")
        print(f"   Win-rate: {self.win_rate*100:.1f}%  ({self.n_trades_historical} trades)")
        print(f"   Avg win R: {self.win_r_pool.mean():.2f}R  |  Avg loss R: {self.loss_r_pool.mean():.2f}R\n")

        all_curves, all_mdd = [], []
        for _ in range(self.n_sims):
            curve, mdd = self._simulate_one_path()
            all_curves.append(curve)
            all_mdd.append(mdd)

        curves   = np.array(all_curves)
        mdds     = np.array(all_mdd)
        terminal = curves[:, -1]
        returns  = (terminal - self.initial_capital) / self.initial_capital * 100

        summary = {
            'curves':          curves,
            'terminal':        terminal,
            'returns':         returns,
            'mdds':            mdds,
            'p5':   np.percentile(curves,  5, axis=0),
            'p25':  np.percentile(curves, 25, axis=0),
            'p50':  np.percentile(curves, 50, axis=0),
            'p75':  np.percentile(curves, 75, axis=0),
            'p95':  np.percentile(curves, 95, axis=0),
            'median_terminal': np.median(terminal),
            'mean_terminal':   np.mean(terminal),
            'median_return':   np.median(returns),
            'mean_return':     np.mean(returns),
            'ruin_prob':       (terminal < self.initial_capital * 0.20).mean() * 100,
            'double_prob':     (terminal >= self.initial_capital * 2).mean() * 100,
            'median_mdd':      np.median(mdds) * 100,
            'worst_mdd':       np.max(mdds) * 100,
            'p95_mdd':         np.percentile(mdds, 95) * 100,
            'sharpe_approx':   returns.mean() / (returns.std() + 1e-9),
            'win_rate':        self.win_rate,
            'setup_stats':     self.setup_stats,
            'window_stats':    self.window_stats,
        }
        self._print_summary(summary)
        return summary

    def _print_summary(self, s):
        print("=" * 60)
        print("📊  MONTE CARLO RESULTS SUMMARY")
        print("=" * 60)
        print(f"  Median terminal : ${s['median_terminal']:>12,.0f}  ({s['median_return']:+.1f}%)")
        print(f"  5th pct         : ${np.percentile(s['terminal'],5):>12,.0f}")
        print(f"  95th pct        : ${np.percentile(s['terminal'],95):>12,.0f}")
        print(f"  Ruin prob       : {s['ruin_prob']:.1f}%")
        print(f"  Double prob     : {s['double_prob']:.1f}%")
        print(f"  Median MDD      : {s['median_mdd']:.1f}%")
        print(f"  95th pct MDD    : {s['p95_mdd']:.1f}%")
        print(f"  Sharpe (approx) : {s['sharpe_approx']:.2f}")
        print("=" * 60)


# ─────────────────────────────────────────────
#  VISUALISER — TWO SEPARATE FIGURES
# ─────────────────────────────────────────────

class MonteCarloVisualizer:

    def __init__(self, mc_summary: Dict, mc_engine: MonteCarloDB, asset_name: str = 'NQ'):
        self.s     = mc_summary
        self.mc    = mc_engine
        self.asset = asset_name
        plt.style.use('dark_background')

    def plot_simulation(self, save_path='montecarlo_simulation.png'):
        s  = self.s
        mc = self.mc
        x  = np.arange(mc.n_trades + 1)

        fig, ax = plt.subplots(figsize=(14, 7))
        fig.patch.set_facecolor('#0D1117')
        ax.set_facecolor('#0D1117')

        for i in range(mc.n_sims):
            ax.plot(x, s['curves'][i],
                    linewidth=0.4, alpha=0.08,
                    color='#58A6FF', rasterized=True)

        ax.plot(x, s['p95'], linewidth=1.5, linestyle='--',
                color='#E3B341', label='95th percentile')
        ax.plot(x, s['p50'], linewidth=2.5,
                color='#3FB950', label='Median (50th)')
        ax.plot(x, s['p5'],  linewidth=1.5, linestyle='--',
                color='#F85149', label='5th percentile')
        ax.axhline(mc.initial_capital, linewidth=1.0, linestyle=':',
                   color='white', alpha=0.4, label=f'Initial ${mc.initial_capital:,.0f}')

        var_level = np.percentile(s['terminal'], 5)
        ax.axhline(var_level, linewidth=1.0, linestyle='-.',
                   color='#F85149', alpha=0.6,
                   label=f'VaR 95%  ${var_level:,.0f}')

        ax.set_title(f'MC Simulation of Silver Bullet Portfolio  |  {self.asset}  '
                     f'|  {mc.n_sims} simulations',
                     fontsize=13, color='white', pad=12)
        ax.set_ylabel('Portfolio Value ($)', fontsize=11, color='#8B949E')
        ax.set_xlabel('Trade Number',        fontsize=11, color='#8B949E')
        ax.tick_params(colors='#8B949E')
        ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f'${v:,.0f}'))
        for sp in ax.spines.values(): sp.set_edgecolor('#30363D')
        ax.grid(True, color='#21262D', linewidth=0.5, alpha=0.7)
        ax.set_xlim(0, mc.n_trades)

        ax.legend(fontsize=9, facecolor='#161B22',
                  edgecolor='#30363D', labelcolor='white',
                  loc='upper left')

        stats_text = (
            f"Win Rate:      {mc.win_rate*100:.1f}%\n"
            f"Avg Win R:     {mc.win_r_pool.mean():.2f}R\n"
            f"Median Return: {s['median_return']:+.1f}%\n"
            f"Ruin Prob:     {s['ruin_prob']:.1f}%\n"
            f"Median MDD:    {s['median_mdd']:.1f}%"
        )
        ax.text(0.98, 0.97, stats_text,
                transform=ax.transAxes, fontsize=8.5,
                verticalalignment='top', horizontalalignment='right',
                color='#C9D1D9', fontfamily='monospace',
                bbox=dict(boxstyle='round,pad=0.5', facecolor='#161B22',
                          edgecolor='#30363D', alpha=0.9))

        plt.tight_layout()
        plt.savefig(save_path, dpi=150, bbox_inches='tight',
                    facecolor='#0D1117', edgecolor='none')
        print(f"📊 Simulation chart saved → {save_path}")
        plt.close()

    def plot_distributions(self, save_path='montecarlo_distributions.png'):
        s  = self.s
        mc = self.mc

        terminal   = s['terminal']
        var_95     = np.percentile(terminal, 5)
        cvar_95    = terminal[terminal <= var_95].mean()
        loss_95    = mc.initial_capital - var_95
        closs_95   = mc.initial_capital - cvar_95

        fig, ax = plt.subplots(figsize=(14, 7))
        fig.patch.set_facecolor('#0D1117')
        ax.set_facecolor('#0D1117')

        n, bins, patches = ax.hist(terminal, bins=80,
                                   edgecolor='#0D1117', linewidth=0.3,
                                   color='#58A6FF', alpha=0.75)

        for patch, left in zip(patches, bins[:-1]):
            if left < var_95:
                patch.set_facecolor('#F85149')
                patch.set_alpha(0.85)

        kde_x = np.linspace(terminal.min(), terminal.max(), 500)
        kde_y = stats.gaussian_kde(terminal)(kde_x)
        kde_y_scaled = kde_y * len(terminal) * (bins[1] - bins[0])
        ax.plot(kde_x, kde_y_scaled, color='white', linewidth=2.0,
                alpha=0.9, label='KDE')

        ax.axvline(mc.initial_capital, color='white', linewidth=1.5,
                   linestyle=':', alpha=0.6,
                   label=f'Initial  ${mc.initial_capital:,.0f}')
        ax.axvline(np.median(terminal), color='#3FB950', linewidth=2.0,
                   label=f'Median  ${np.median(terminal):,.0f}')
        ax.axvline(var_95, color='#F85149', linewidth=2.0, linestyle='--',
                   label=f'VaR 95%  ${var_95:,.0f}')
        ax.axvline(cvar_95, color='#E3B341', linewidth=1.5, linestyle='-.',
                   label=f'CVaR 95%  ${cvar_95:,.0f}')

        ax.fill_betweenx([0, n.max() * 1.05],
                         terminal.min(), var_95,
                         color='#F85149', alpha=0.08)

        ax.set_title(f'Terminal Portfolio Value Distribution  |  {self.asset}  '
                     f'|  {mc.n_sims} simulations  |  {mc.n_trades} trades',
                     fontsize=13, color='white', pad=12)
        ax.set_xlabel('Portfolio Value ($)', fontsize=11, color='#8B949E')
        ax.set_ylabel('Frequency',           fontsize=11, color='#8B949E')
        ax.tick_params(colors='#8B949E')
        ax.xaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f'${v:,.0f}'))
        for sp in ax.spines.values(): sp.set_edgecolor('#30363D')
        ax.grid(True, color='#21262D', linewidth=0.5, alpha=0.7, axis='y')
        ax.set_xlim(terminal.min() * 0.98, terminal.max() * 1.02)
        ax.set_ylim(0, n.max() * 1.12)

        ax.legend(fontsize=9, facecolor='#161B22', edgecolor='#30363D',
                  labelcolor='white', loc='upper right')

        stats_text = (
            f"VaR  95% CI:   ${loss_95:>10,.2f}\n"
            f"CVaR 95% CI:   ${closs_95:>10,.2f}\n"
            f"Median Return: {s['median_return']:>+9.1f}%\n"
            f"Ruin Prob:     {s['ruin_prob']:>9.1f}%\n"
            f"Double Prob:   {s['double_prob']:>9.1f}%\n"
            f"Median MDD:    {s['median_mdd']:>9.1f}%"
        )
        ax.text(0.02, 0.97, stats_text,
                transform=ax.transAxes, fontsize=8.5,
                verticalalignment='top', horizontalalignment='left',
                color='#C9D1D9', fontfamily='monospace',
                bbox=dict(boxstyle='round,pad=0.5', facecolor='#161B22',
                          edgecolor='#30363D', alpha=0.9))

        plt.tight_layout()
        plt.savefig(save_path, dpi=150, bbox_inches='tight',
                    facecolor='#0D1117', edgecolor='none')
        print(f"📊 Distribution chart saved → {save_path}")
        plt.close()

    def plot_both(self,
                  sim_path='montecarlo_simulation.png',
                  dist_path='montecarlo_distributions.png'):
        self.plot_simulation(sim_path)
        self.plot_distributions(dist_path)


# ─────────────────────────────────────────────
#  MAIN RUNNER
# ─────────────────────────────────────────────

def run_monte_carlo_simulation(
    csv_path: str,
    asset_name: str = 'NQ',
    initial_capital: float = 100_000.0,
    risk_per_trade_pct: float = 1.0,
    n_simulations: int = 1_000,
    n_forward_trades: int = 252,
    noise_sigma: float = 0.10,
    min_fvg_size: float = 2.0,
    sim_chart:  str = 'montecarlo_simulation.png',
    dist_chart: str = 'montecarlo_distributions.png',
    random_seed: int = 42,
):
    tick = 0.1 if asset_name == 'GC' else 0.25

    analyser = SilverBulletAnalyzer(
        asset_name=asset_name, timeframe='15M',
        tick_size=tick, min_fvg_size=min_fvg_size,
    )

    print(f"📂 Loading data from: {csv_path}")
    df = analyser.load_csv_data(csv_path)
    if df is None or len(df) == 0:
        print("❌ Failed to load data. Aborting.")
        return None

    print("🔍 Running Silver Bullet analysis...")
    df = analyser.identify_fair_value_gaps(df)
    df = analyser.identify_liquidity_levels(df)
    df = analyser.identify_silver_bullet_setups(df)
    df = analyser.create_trading_signals(df)

    print("📋 Building trade log...")
    trade_log = analyser.build_trade_log(df)

    if len(trade_log) == 0:
        print("❌ No trades generated.")
        return None

    resolved = trade_log[trade_log['outcome'] != 'SCRATCH']
    print(f"   Total signals  : {len(trade_log)}")
    print(f"   Resolved trades: {len(resolved)}")
    print(f"   Wins / Losses  : {(resolved['outcome']=='WIN').sum()} / {(resolved['outcome']=='LOSS').sum()}")

    mc = MonteCarloDB(
        trade_log=trade_log,
        initial_capital=initial_capital,
        risk_per_trade_pct=risk_per_trade_pct,
        n_simulations=n_simulations,
        n_forward_trades=n_forward_trades,
        noise_sigma=noise_sigma,
        random_seed=random_seed,
    )
    summary = mc.run()

    print("🎨 Generating charts...")
    viz = MonteCarloVisualizer(summary, mc, asset_name=asset_name)
    viz.plot_both(sim_path=sim_chart, dist_path=dist_chart)

    return {
        'analyser':  analyser,
        'df':        df,
        'trade_log': trade_log,
        'mc_engine': mc,
        'summary':   summary,
    }


# ─────────────────────────────────────────────
#  ENTRY POINT
# ─────────────────────────────────────────────

if __name__ == "__main__":

    results = run_monte_carlo_simulation(
        csv_path           = "nq15.csv",
        asset_name         = "NQ",
        initial_capital    = 100_000,
        risk_per_trade_pct = 1.0,
        n_simulations      = 1_000,
        n_forward_trades   = 252,
        noise_sigma        = 0.10,
        min_fvg_size       = 2.0,
        sim_chart          = "montecarlo_simulation.png",
        dist_chart         = "montecarlo_distributions.png",
        random_seed        = 42,
    )
