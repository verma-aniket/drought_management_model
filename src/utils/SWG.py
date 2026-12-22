# Import base libraries
import sys
from pathlib import Path
import numpy as np
import pandas as pd
from tqdm import tqdm
from statsmodels.tsa.ar_model import AutoReg
import matplotlib.pyplot as plt
import seaborn as sns

try:
    from src.utils import config
except (ImportError, ModuleNotFoundError):
    import config  # Fallback for when running the file directly from inside /src

class SWG:
    """
    Single-site / Lumped-basin Stochastic Weather Generator (SWG)
    based on Steinschneider & Brown (2013), WRR.
    
    Components:
    1. Wavelet Autoregressive Model (WARM) for annual low-frequency variability.
    2. Monthly 3-State Markov Chain for daily precipitation occurrence.
    3. K-Nearest Neighbor (KNN) lag-1 resampling for daily multivariate (P, Tmin, Tmax).
    """

    def __init__(self, dry_threshold: float = 0.3, extremely_wet_quantile: float = 0.80, p_max: int = 3, seed: int = 271124):
        self.dry_threshold = dry_threshold
        self.extremely_wet_quantile = extremely_wet_quantile
        self.p_max = p_max
        self.is_fitted = False
        self.seed = seed

        # Initialize modern NumPy Random Generator
        self.rng = np.random.default_rng(seed) # meant to be used as a seed for just the model fitting process
        
        # WARM model attributes
        self.warm_mean_precip = None
        self.warm_ar_model = None
        self.warm_std_resid = None
        self.hist_annual_daily_period = None  # Historical annual totals for the daily period (e.g., 1981-2025)
        self.hist_daily_years = None          # Unique years corresponding to the daily dataset
        self.daily_df = None                  # Processed daily dataframe

        # Standardization params for KNN feature distance
        self.var_stds = None

    def _prepare_dataframe(self, df: pd.DataFrame) -> pd.DataFrame:
        """Constructs a standard datetime index and checks required columns."""
        req_cols = ['year', 'month', 'day', 'precip_mm', 'tmin_degC', 'tmax_degC']
        missing = [c for c in req_cols if c not in df.columns]
        if missing:
            raise ValueError(f"Missing required columns in input DataFrame: {missing}")

        df = df.copy()
        df['date'] = pd.to_datetime(df[['year', 'month', 'day']])
        df['dayofyear'] = df['date'].dt.dayofyear
        df = df.sort_values('date').reset_index(drop=True)
        return df

    def _fit_ar_aic(self, series: np.ndarray) -> tuple[AutoReg, float]:
        """Fits AR model selecting order p via BIC."""
        best_score = np.inf
        best_model = None
        best_p = 1   # default if nothing works
        
        max_lags = max(1, min(self.p_max, len(series) // 4))
        
        for p in range(1, max_lags + 1):
            try:
                res = AutoReg(series, lags=p, trend='c').fit()
                if res.bic < best_score:
                    best_score = res.bic
                    best_model = res
                    best_p = p
            except Exception:
                continue
                
        if best_model is not None:
            selected_p = best_p
        else:
            selected_p = 1
            best_model = AutoReg(series, lags=selected_p, trend='c').fit()
            
        std_resid = np.std(best_model.resid, ddof=best_model.df_model + 1)

        return best_model, float(std_resid)

    def _fit_warm(self, annual_precip_long: np.ndarray):
        """
        Fits the annual WARM model to the annual precipitation time series.
        Since no wavelet scale passed 95% red-noise testing, WARM simplifies 
        to an AR(p) model fit directly to the annual series.
        """
        self.warm_mean_precip = np.mean(annual_precip_long)
        precip_centered = annual_precip_long - self.warm_mean_precip
        
        # Fit AR model using AIC
        self.warm_ar_model, self.warm_std_resid = self._fit_ar_aic(precip_centered)

    def _simulate_warm_annual(self, num_years: int) -> np.ndarray:
        """
        Simulates a synthetic time series of annual precipitation totals using WARM.
        """
        p = len(self.warm_ar_model.params) - 1
        const = self.warm_ar_model.params[0]
        ar_params = self.warm_ar_model.params[1:]
        
        sim_centered = np.zeros(num_years)
        noise = self.rng.normal(0, self.warm_std_resid, num_years)
        
        for t in range(num_years):
            ar_term = sum(ar_params[i] * sim_centered[t - 1 - i] for i in range(min(t, p)))
            sim_centered[t] = const + ar_term + noise[t]
            
        return sim_centered + self.warm_mean_precip

    def _get_conditional_daily_pools(self, sim_annual_precip: np.ndarray) -> list[pd.DataFrame]:
        """
        For each simulated year, selects daily data pools conditioned on the WARM 
        annual precipitation using a KNN kernel (Steinschneider & Brown 2013, Steps 1-4).
        """
        # Step 1: Determine kernal weights using Lall heuristic
        # Kernel weights: K[j] = (1/j) / sum(1/j) for j = 1...k
        k_neighbors = int(np.round(np.sqrt(len(self.hist_annual_daily_period))))
        j_ranks = np.arange(1, k_neighbors + 1)
        kernel_weights = (1.0 / j_ranks) / np.sum(1.0 / j_ranks)
        
        conditional_pools = []
        
        for sim_precip in sim_annual_precip:
            # Step 2: Euclidean distance between simulated annual value and daily-period historical annual vector
            distances = np.abs(sim_precip - self.hist_annual_daily_period)
            
            # Step 3: Find indices of the k smallest distances
            nearest_indices = np.argsort(distances)[:k_neighbors]
            
            # Step 4: Sample 100 historical years with replacement using kernel weights
            sampled_indices = self.rng.choice(nearest_indices, size=100, replace=True, p=kernel_weights)
            sampled_years = self.hist_daily_years[sampled_indices]
            
            # Gather daily data for the 100 selected years into a conditional pool
            pool_df = self.daily_df[self.daily_df['year'].isin(sampled_years)].copy()
            conditional_pools.append(pool_df)
            
        return conditional_pools

    def _fit_markov_chain(self, df: pd.DataFrame):
        """
        Fits monthly 3-State Markov Chain transition probability matrices.
        States: 0 = Dry (< dry_threshold)
                1 = Wet (dry_threshold <= P < p80)
                2 = Extremely Wet (P >= p80)
        """
        df = df.copy()

        # 1. Compute monthly 80th percentile wet-day thresholds
        self.monthly_p80 = {}
        for m in range(1, 13):
            m_data = df[df['month'] == m]
            wet_days = m_data.loc[m_data['precip_mm'] >= self.dry_threshold, 'precip_mm']
            if len(wet_days) > 0:
                p80 = float(np.quantile(wet_days, self.extremely_wet_quantile))
            else:
                p80 = self.dry_threshold + 10.0
            self.monthly_p80[m] = p80

        # 2. Vectorized state assignment across the whole record
        df['state'] = 0
        for m in range(1, 13):
            m_mask = df['month'] == m
            p80 = self.monthly_p80[m]
            p_vals = df.loc[m_mask, 'precip_mm'].values
            
            states = np.zeros(len(p_vals), dtype=int)
            states[(p_vals >= self.dry_threshold) & (p_vals < p80)] = 1
            states[p_vals >= p80] = 2
            df.loc[m_mask, 'state'] = states

        # 3. Compute continuous lag-1 previous state (Chronologically pure)
        df['prev_state'] = df['state'].shift(1)
        
        # 4. Compute 3x3 transition probability matrices for each month m
        # Matrix entry P[i, j] = P(State_t = j | State_{t-1} = i) for target day t in month m
        self.transition_matrices = {}
        for m in range(1, 13):
            trans = np.zeros((3, 3))
            
            # Slicing by month m for day t
            m_df = df[df['month'] == m].dropna(subset=['prev_state'])
            
            for i in range(3):
                # Find all days where previous day was state i
                i_subset = m_df[m_df['prev_state'] == i]
                total = len(i_subset)
                
                if total > 0:
                    for j in range(3):
                        trans[i, j] = np.sum(i_subset['state'] == j) / total
                else:
                    trans[i, :] = 1.0 / 3.0
                    
                # Normalization safeguard
                row_sum = np.sum(trans[i, :])
                if row_sum > 0:
                    trans[i, :] /= row_sum
                else:
                    trans[i, :] = 1.0 / 3.0
                    
            self.transition_matrices[m] = trans

        self.hist_df = df

    def _simulate_markov_chain_states(self, target_dates: pd.DatetimeIndex) -> np.ndarray:
        """
        Simulates daily precipitation occurrence states (0, 1, 2) 
        for a given sequence of calendar dates using fitted monthly matrices.
        """
        n_days = len(target_dates)
        sim_states = np.zeros(n_days, dtype=int)
        
        # Initialize first day state randomly based on first month's stationary distribution
        first_month = target_dates[0].month
        initial_p = np.mean(self.transition_matrices[first_month], axis=0)
        sim_states[0] = self.rng.choice([0, 1, 2], p=initial_p)
        
        # Transition step by step across target calendar dates
        for t in range(1, n_days):
            current_month = target_dates[t].month
            prev_state = sim_states[t - 1]
            p_trans = self.transition_matrices[current_month][prev_state, :]
            
            sim_states[t] = self.rng.choice([0, 1, 2], p=p_trans)
            
        return sim_states

    def _resample_knn_daily(self, pool_df: pd.DataFrame, target_dates: pd.DatetimeIndex, sim_states: np.ndarray) -> pd.DataFrame:
        """
        Resamples multivariate daily weather (P, Tmin, Tmax) using KNN lag-1 state-conditioned resampling.
        """
        n_days = len(target_dates)
        sim_data = np.zeros((n_days, 3))  # [precip_mm, tmin, tmax]

        pool = pool_df.reset_index(drop=True).copy()
        
        # Initialize Day 0 matching DOY_0 and State_0
        doy_0 = target_dates[0].dayofyear
        state_0 = sim_states[0]
        
        init_candidates = pool[(np.abs(pool['dayofyear'] - doy_0) <= 7) & (pool['state'] == state_0)]
        if len(init_candidates) == 0:
            init_candidates = pool[pool['state'] == state_0]
            
        sampled_idx = self.rng.choice(init_candidates.index)
        sim_data[0] = pool.loc[sampled_idx, ['precip_mm', 'tmin_degC', 'tmax_degC']].values

        # Sequential KNN lag-1 Resampling
        for t in range(1, n_days):
            doy_t = target_dates[t].dayofyear
            state_t = sim_states[t]
            prev_vec = sim_data[t - 1]

            doy_diff = np.abs(pool['dayofyear'] - doy_t)
            window_mask = (doy_diff <= 7) | (doy_diff >= 358)  # Circular wrap for year boundaries
            
            candidates = pool[window_mask & (pool['state'] == state_t) & (pool.index > 0)]
            if len(candidates) == 0:
                candidates = pool[(pool['state'] == state_t) & (pool.index > 0)]

            # Extract predecessor vectors (lag-1)
            prev_indices = candidates.index - 1
            cand_prev_vecs = pool.loc[prev_indices, ['precip_mm', 'tmin_degC', 'tmax_degC']].values

            # Calculate standardized Euclidean distances to sim_data[t-1]
            diffs = (cand_prev_vecs - prev_vec) / self.var_stds
            distances = np.sqrt(np.sum(diffs ** 2, axis=1))

            # Select K nearest neighbors
            n_cand = len(candidates)
            k = max(1, int(np.round(np.sqrt(n_cand))))
            
            nearest_local_indices = np.argsort(distances)[:k]
            
            # Discrete kernel weights W[j] = (1/j) / sum(1/j)
            j_ranks = np.arange(1, k + 1)
            weights = (1.0 / j_ranks) / np.sum(1.0 / j_ranks)

            chosen_local_idx = self.rng.choice(nearest_local_indices, p=weights)
            chosen_global_idx = candidates.index[chosen_local_idx]

            sim_data[t] = pool.loc[chosen_global_idx, ['precip_mm', 'tmin_degC', 'tmax_degC']].values

        res_df = pd.DataFrame(sim_data, columns=['precip_mm', 'tmin_degC', 'tmax_degC'])
        res_df['year'] = target_dates.year
        res_df['month'] = target_dates.month
        res_df['day'] = target_dates.day

        return res_df[['year', 'month', 'day', 'precip_mm', 'tmin_degC', 'tmax_degC']]

    def fit(self, daily_df: pd.DataFrame, annual_precip_long: np.ndarray = None):
        """Fits all SWG components on historical datasets."""
        # 1. Prepare base dataframe
        prepared_df = self._prepare_dataframe(daily_df)

        # 2. Fit Markov chain and keep processed dataframe with 'state' assigned
        self._fit_markov_chain(prepared_df)
        self.daily_df = self.hist_df.copy()

        # 3. Standard deviations for KNN distance normalization
        self.var_stds = self.daily_df[['precip_mm', 'tmin_degC', 'tmax_degC']].std().values
        self.var_stds[self.var_stds == 0] = 1.0

        # 4. WARM annual fitting
        if annual_precip_long is None:
            annual_series = self.daily_df.groupby('year')['precip_mm'].sum().values
        else:
            annual_series = annual_precip_long

        self._fit_warm(annual_series)

        # Cache annual totals for daily record window (e.g., 1981-2025)
        hist_annual_daily = self.daily_df.groupby('year')['precip_mm'].sum()
        self.hist_daily_years = hist_annual_daily.index.values
        self.hist_annual_daily_period = hist_annual_daily.values

        self.is_fitted = True
        return self

    def simulate(self, start_year: int, end_year: int, seed: int = None, show_progress: bool = False) -> pd.DataFrame:
        """
        Simulates daily weather realizations for calendar years [start_year, end_year].
        
        Parameters
        ----------
        start_year : int
        end_year : int
        seed : int, optional
            Seed to re-initialize the RNG for this specific realization.
        show_progress : bool, default=False
            Whether to render inner annual progress bar.
        """
        if not self.is_fitted:
            raise ValueError("SWG instance is not fitted yet. Call .fit() first.")

        # Re-initialize RNG state for this realization if seed is provided
        if seed is not None:
            self.rng = np.random.default_rng(seed)
        
        # 1. Generate WARM annual precipitation time series
        num_years = end_year - start_year + 1
        sim_annual_precip = self._simulate_warm_annual(num_years)

        # 2. Extract conditional daily sampling pools per year
        conditional_pools = self._get_conditional_daily_pools(sim_annual_precip)

        # 3. Simulate day-by-day sequence year by year
        sim_df_list = []
        year_range = range(start_year, end_year + 1)
        if show_progress:
            year_range = tqdm(year_range, desc="Year", ncols=100)

        for i, year in enumerate(year_range):
            target_dates = pd.date_range(f"{year}-01-01", f"{year}-12-31", freq='D', unit='s')
            
            # Markov chain precipitation occurrence simulation
            sim_states = self._simulate_markov_chain_states(target_dates)
            
            # Multivariate KNN resampling from conditional pool
            year_pool = conditional_pools[i]
            sim_year_df = self._resample_knn_daily(year_pool, target_dates, sim_states)
            
            sim_df_list.append(sim_year_df)

        return pd.concat(sim_df_list, ignore_index=True)

    def plot_markov_diagnostics(self, df_synth: pd.DataFrame = None):
        """
        Visualizes Markov Chain fitting and dry/wet spell performance.
        1. Monthly State Self-Transition Probabilities (Heatmap).
        2. Simulated vs. Historical Dry and Wet Spell Length distributions (CDF).
        """
        if not self.is_fitted:
            raise ValueError("SWG must be fitted before running diagnostics.")

        fig, axes = plt.subplots(1, 2, figsize=(14, 5))

        # --- Plot 1: Monthly Transition Probability Heatmap ---
        ax1 = axes[0]
        p00 = [self.transition_matrices[m][0, 0] for m in range(1, 13)]
        p11 = [self.transition_matrices[m][1, 1] for m in range(1, 13)]
        p22 = [self.transition_matrices[m][2, 2] for m in range(1, 13)]

        months = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]
        trans_df = pd.DataFrame(
            {"Dry->Dry (P00)": p00, "Wet->Wet (P11)": p11, "ExWet->ExWet (P22)": p22}, 
            index=months
        )
        # print(trans_df)

        sns.heatmap(trans_df.T, annot=True, fmt=".2f", cmap="YlGnBu", cbar=True, ax=ax1)
        ax1.set_title("Monthly Markov Self-Transition Probabilities", fontsize=12, fontweight="bold")
        ax1.set_xlabel("Month")

        # --- Plot 2: Wet / Dry Spell Length Validation ---
        ax2 = axes[1]

        def get_spell_lengths(df_in: pd.DataFrame):
            df_temp = df_in.copy()
            is_dry = df_temp['precip_mm'] < self.dry_threshold
            
            # Group by year and spell changes to avoid cross-year boundary bleeding
            spell_id = (is_dry != is_dry.shift()).cumsum()
            spells = is_dry.groupby([df_temp['year'], spell_id]).agg(["first", "size"])
            
            dry_spells = spells[spells["first"]]["size"].values
            wet_spells = spells[~spells["first"]]["size"].values
            return dry_spells, wet_spells

        hist_dry, hist_wet = get_spell_lengths(self.hist_df)

        # Plot Historical CDFs
        sns.ecdfplot(hist_dry, ax=ax2, color="navy", label="Observed Dry Spells", linewidth=2)
        sns.ecdfplot(hist_wet, ax=ax2, color="darkgreen", label="Observed Wet Spells", linewidth=2)

        if df_synth is not None:
            synth_dry, synth_wet = get_spell_lengths(df_synth)

            sns.ecdfplot(
                synth_dry,
                ax=ax2,
                color="dodgerblue",
                linestyle="--",
                label="Synthetic Dry Spells",
                linewidth=2,
            )
            sns.ecdfplot(
                synth_wet,
                ax=ax2,
                color="limegreen",
                linestyle="--",
                label="Synthetic Wet Spells",
                linewidth=2,
            )

        ax2.set_xlim(1, 20)
        ax2.set_title("Empirical CDF of Dry/Wet Spell Lengths", fontsize=12, fontweight="bold")
        ax2.set_xlabel("Spell Duration (Days)")
        ax2.set_ylabel("Cumulative Probability")
        ax2.legend()
        ax2.grid(True, linestyle=":", alpha=0.6)

        plt.tight_layout()

        # # Quick PMF comparison snippet for discrete spell counts
        # dry_counts_hist = pd.Series(hist_dry).value_counts(normalize=True).sort_index()
        # dry_counts_synth = pd.Series(synth_dry).value_counts(normalize=True).sort_index()

        # pmf_df = pd.DataFrame({'Observed': dry_counts_hist, 'Synthetic': dry_counts_synth}).loc[1:15]
        # pmf_df.plot(kind='bar', width=0.8, figsize=(8, 4), color=['navy', 'dodgerblue'])
        # plt.title("Dry Spell Length PMF Comparison")
        # plt.xlabel("Spell Duration (Days)")
        # plt.ylabel("Probability")
        # plt.grid(axis='y', linestyle=':', alpha=0.6)

def plot_monthly_boxplots(df_hist: pd.DataFrame, df_synth: pd.DataFrame, precip_log_scale: bool = True):
    """
    Plots monthly boxplot comparisons between historical and synthetic datasets
    for Tmin, Tmax, and Precipitation (monthly total or daily wet-day precip).
    
    Parameters
    ----------
    df_hist : pd.DataFrame
        Historical daily dataframe containing ['month', 'year', 'precip_mm', 'tmin_degC', 'tmax_degC'].
    df_synth : pd.DataFrame
        Synthetic daily dataframe containing ['month', 'year', 'precip_mm', 'tmin_degC', 'tmax_degC'].
    precip_log_scale : bool, default=True
        If True, plots precipitation on a log scale (or daily totals) to better resolve 
        seasonal monthly distribution comparisons.
    """
    # 1. Prepare combined DataFrames with dataset labels
    df_h = df_hist[['year', 'month', 'precip_mm', 'tmin_degC', 'tmax_degC']].copy()
    df_h['Dataset'] = 'Historical'
    
    df_s = df_synth[['year', 'month', 'precip_mm', 'tmin_degC', 'tmax_degC']].copy()
    df_s['Dataset'] = 'Synthetic'
    
    # 2. Compute Monthly Precipitation Totals per Year
    monthly_precip_h = df_h.groupby(['year', 'month', 'Dataset'])['precip_mm'].sum().reset_index()
    monthly_precip_s = df_s.groupby(['year', 'month', 'Dataset'])['precip_mm'].sum().reset_index()
    monthly_precip = pd.concat([monthly_precip_h, monthly_precip_s], ignore_index=True)
    
    # Combined daily dataframe for temperature
    daily_combined = pd.concat([df_h, df_s], ignore_index=True)
    
    month_labels = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", 
                    "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]

    # 3. Create Figure
    fig, axes = plt.subplots(3, 1, figsize=(14, 12), sharex=True)
    palette = {'Historical': 'navy', 'Synthetic': 'dodgerblue'}

    # --- Subplot 1: Tmax Comparison ---
    sns.boxplot(
        data=daily_combined, x='month', y='tmax_degC', hue='Dataset',
        ax=axes[0], palette=palette, showfliers=False, boxprops=dict(alpha=0.8)
    )
    axes[0].set_title("Monthly Tmax Distribution (°C)", fontsize=12, fontweight="bold")
    axes[0].set_ylabel("Tmax (°C)")
    axes[0].grid(True, linestyle=":", alpha=0.6)

    # --- Subplot 2: Tmin Comparison ---
    sns.boxplot(
        data=daily_combined, x='month', y='tmin_degC', hue='Dataset',
        ax=axes[1], palette=palette, showfliers=False, boxprops=dict(alpha=0.8)
    )
    axes[1].set_title("Monthly Tmin Distribution (°C)", fontsize=12, fontweight="bold")
    axes[1].set_ylabel("Tmin (°C)")
    axes[1].grid(True, linestyle=":", alpha=0.6)

    # --- Subplot 3: Monthly Total Precipitation Comparison ---
    sns.boxplot(
        data=monthly_precip, x='month', y='precip_mm', hue='Dataset',
        ax=axes[2], palette=palette, showfliers=True, boxprops=dict(alpha=0.8)
    )
    axes[2].set_title("Total Monthly Precipitation Distribution (mm)", fontsize=12, fontweight="bold")
    axes[2].set_ylabel("Monthly Precip (mm)")
    axes[2].set_xlabel("Month")
    axes[2].set_xticklabels(month_labels)
    axes[2].grid(True, linestyle=":", alpha=0.6)
    
    if precip_log_scale:
        axes[2].set_yscale('symlog', linthresh=1.0)
        axes[2].set_ylabel("Monthly Precip (mm, log scale)")

    # Formatting legends
    for ax in axes:
        ax.legend(title="", loc='upper right')
    
    plt.tight_layout()

def plot_annual_precip_ensembles(hist_annual, sim_annual):

    # get individual annual precip vectors from synthetic data
    num_hist_years = len(hist_annual)
    n_realizations = len(sim_annual) // num_hist_years
    sim_matrix = sim_annual.reshape(n_realizations, num_hist_years) 

    # Create Time Series Plot
    plt.figure(figsize=(12, 6))

    # Plot individual synthetic ensemble realizations
    for r in range(n_realizations):
        label_ensemble = "Synthetic Realizations" if r == 0 else ""
        plt.plot(
            range(1, num_hist_years+1),
            sim_matrix[r],
            alpha=0.35,
            linewidth=1.2,
            label=label_ensemble,
        )

    # Plot Ensemble Mean
    ensemble_mean = np.mean(sim_matrix, axis=0)
    plt.plot(
        range(1, num_hist_years+1),
        ensemble_mean,
        color="blue",
        linewidth=2.5,
        linestyle="--",
        label="Synthetic Ensemble Mean",
    )

    # Plot Historical Series
    plt.plot(
        range(1, num_hist_years+1),
        hist_annual,
        color="black",
        linewidth=2.5,
        marker="o",
        markersize=4,
        label="Observed Historical",
    )

    # Format Axes and Grid
    plt.title(
        f"Annual Precipitation: Historical vs. {n_realizations} Synthetic {num_hist_years}-Year Realizations",
        fontsize=13,
        fontweight="bold",
    )
    plt.xlabel("Year Index (1 to 45)", fontsize=11)
    plt.ylabel("Annual Precipitation (mm)", fontsize=11)
    plt.grid(True, linestyle=":", alpha=0.6)
    plt.legend(loc="upper right", framealpha=0.9)
    plt.tight_layout()

