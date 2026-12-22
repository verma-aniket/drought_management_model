import sys
from pathlib import Path
import numpy as np
import pandas as pd
import scipy.stats as stats
from scipy.stats import chi2
import statsmodels.api as sm
from statsmodels.tsa.ar_model import AutoReg
import pywt
import matplotlib.pyplot as plt

# define root directory
REPO_ROOT = Path(__name__).resolve().parent
if str(REPO_ROOT) not in sys.path:
    sys.path.append(str(REPO_ROOT))

class WARMModel:
    """
    Wavelet Autoregressive Model (WARM) for annual climate simulation.
    Based on Steinschneider & Brown (2013) and Kwon et al. (2007).
    """
    def __init__(self, p_max: int = 5, significance_level: float = 0.05):
        self.p_max = p_max
        self.alpha = significance_level
        self.mean_x = None
        self.sig_components = []
        self.ar_models_components = []
        self.ar_model_noise = None
        self.noise_std_components = []
        self.noise_std_residual = None
        self.scales = None
        self.periods = None

    def _fit_ar_aic(self, series: np.ndarray) -> tuple[AutoReg, float]:
        """Fits AR model selecting order p via BIC."""
        best_score = np.inf
        best_model = None
        best_p = 1
        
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
        print(self.p_max)
        
        return best_model, float(std_resid)

    def fit(self, annual_precip: np.ndarray):
        """Fits WARM model to an annual precipitation series."""
        n = len(annual_precip)
        self.mean_x = np.mean(annual_precip)
        x_centered = annual_precip - self.mean_x

        # 1. Wavelet Transform using Morlet wavelet
        dt = 1.0  # Annual time step
        dj = 0.125
        s0 = 2 * dt
        max_scale = n // 2
        scales = 2 ** (np.arange(0, np.log2(max_scale / s0), dj)) * s0
        
        # PyWavelets continuous wavelet transform with Morlet
        wavelet = 'cmor1.5-1.0'
        coefs, frequencies = pywt.cwt(x_centered, scales, wavelet, sampling_period=dt)
        periods = 1.0 / frequencies
        
        self.scales = scales
        self.periods = periods

        # 2. Global Wavelet Power (GWP) & Red-Noise Test
        gwp = np.mean(np.abs(coefs) ** 2, axis=1)
        
        # AR(1) red-noise background spectrum
        ar1_res = AutoReg(x_centered, lags=1, trend='n').fit()
        r1 = ar1_res.params[0]
        
        # Theoretical red-noise spectrum
        freqs = 1.0 / periods
        p_red = (1 - r1**2) / (1 + r1**2 - 2 * r1 * np.cos(2 * np.pi * freqs))
        p_red *= np.var(x_centered)
        
        # 95% Significance threshold (Chi-square with 2 degrees of freedom)
        signif = p_red * (chi2.ppf(1 - self.alpha, df=2) / 2.0)
        sig_indices = np.where(gwp > signif)[0]

        # 3. Group significant scale bands into continuous components
        self.sig_components = []
        if len(sig_indices) > 0:
            groups = np.split(sig_indices, np.where(np.diff(sig_indices) != 1)[0] + 1)
            
            # Reconstruction factors for Morlet (Torrence & Compo 1998)
            C_delta = 0.776
            psi_0 =0.75112554
            
            for group in groups:
                if len(group) == 0:
                    continue
                # Reconstruct component from scale group
                sub_coefs = np.real(coefs[group, :])
                sub_scales = scales[group, np.newaxis]
                rec = (dj * np.sqrt(dt) / (C_delta * psi_0)) * np.sum(sub_coefs / np.sqrt(sub_scales), axis=0)
                self.sig_components.append(rec)
        else:
            print("No Global Wavelet Power spectrum are greater than 95% Significance threshold of red-noise spectrum")

        # 4. Fit AR models to low-frequency components & residual noise
        sum_components = np.sum(self.sig_components, axis=0) if len(self.sig_components) > 0 else np.zeros(n)
        residual = x_centered - sum_components

        self.ar_models_components = []
        self.noise_std_components = []
        for comp in self.sig_components:
            model, std_e = self._fit_ar_aic(comp)
            self.ar_models_components.append(model)
            self.noise_std_components.append(std_e)

        self.ar_model_noise, self.noise_std_residual = self._fit_ar_aic(residual)
        return self

    def simulate(self, num_years: int) -> np.ndarray:
        """Simulates a synthetic time series of annual precipitation."""
        sim_series = np.zeros(num_years) + self.mean_x

        # Simulate low-frequency components
        for model, std_e in zip(self.ar_models_components, self.noise_std_components):
            p = len(model.params) - 1
            const = model.params[0]
            ar_params = model.params[1:]
            
            comp_sim = np.zeros(num_years)
            innovations = np.random.normal(0, std_e, num_years)
            
            for t in range(num_years):
                ar_term = sum(ar_params[i] * comp_sim[t - 1 - i] for i in range(min(t, p)))
                comp_sim[t] = const + ar_term + innovations[t]
                
            sim_series += comp_sim

        # Simulate residual noise component
        p_res = len(self.ar_model_noise.params) - 1
        const_res = self.ar_model_noise.params[0]
        ar_params_res = self.ar_model_noise.params[1:]
        
        res_sim = np.zeros(num_years)
        innovations_res = np.random.normal(0, self.noise_std_residual, num_years)
        
        for t in range(num_years):
            ar_term = sum(ar_params_res[i] * res_sim[t - 1 - i] for i in range(min(t, p_res)))
            res_sim[t] = const_res + ar_term + innovations_res[t]

        sim_series += res_sim
        return sim_series

def validate_warm_spectral(df_daily: pd.DataFrame, num_simulations: int = 50):
    """
    Validates WARM by comparing observed annual power spectrum with 
    simulated ensemble spectra (Replicating Figure 9 in Steinschneider & Brown 2013).
    """
    # 1. Aggregate daily precipitation to annual totals
    df_daily['year'] = pd.to_datetime(df_daily['date']).dt.year
    annual_df = df_daily.groupby('year')["precip_mm"].sum()
    obs_annual = annual_df.values
    n_years = len(obs_annual)
    print(n_years)

    # 2. Fit WARM Model
    warm = WARMModel(p_max=3)
    warm.fit(obs_annual)

    # 3. Compute Observed Fourier Power Spectrum
    freqs = np.fft.rfftfreq(n_years, d=1.0)
    periods = np.zeros_like(freqs)
    non_zero = freqs > 0
    periods[non_zero] = 1.0 / freqs[non_zero]
    periods[~non_zero] = np.nan
    obs_fft = np.abs(np.fft.rfft(obs_annual - np.mean(obs_annual))) ** 2 / n_years

    # 4. Generate Ensemble Simulations and Power Spectra
    sim_spectra = []
    for _ in range(num_simulations):
        sim_annual = warm.simulate(n_years)
        sim_fft = np.abs(np.fft.rfft(sim_annual - np.mean(sim_annual))) ** 2 / n_years
        sim_spectra.append(sim_fft)

    sim_spectra = np.array(sim_spectra)
    mean_sim_spectrum = np.mean(sim_spectra, axis=0)
    p2_5 = np.percentile(sim_spectra, 2.5, axis=0)
    p97_5 = np.percentile(sim_spectra, 97.5, axis=0)

    # 5. Plot Power Spectrum Validation (Figure 9 Replication)
    valid_mask = (periods >= 2) & (periods <= n_years / 2)
    plt.figure(figsize=(8, 5))
    plt.plot(periods[valid_mask], obs_fft[valid_mask], 'k-', label='Observed', linewidth=2)
    plt.plot(periods[valid_mask], mean_sim_spectrum[valid_mask], 'b--', label='Average Modeled', linewidth=1.5)
    plt.fill_between(periods[valid_mask], p2_5[valid_mask], p97_5[valid_mask], color='gray', alpha=0.4, label='95% Uncertainty Interval')
    
    plt.xscale('log')
    plt.yscale('log')
    plt.xlabel('Period (years)')
    plt.ylabel(r'Power ($\text{mm}^2$)')
    plt.title('WARM Spectral Validation: Annual Precipitation Power Spectrum')
    plt.legend()
    plt.grid(True, which="both", ls="--", alpha=0.5)
    plt.tight_layout()
    plt.show()

if __name__ == "__main__":

    # Read historic daily weather data
    df_hist = pd.read_csv(REPO_ROOT / "data/external_climate_data/swg_input/SWG_Input_Data.csv")
    df_hist['date'] = pd.to_datetime(df_hist[["year","month","day"]])
    validate_warm_spectral(df_daily=df_hist, num_simulations=1000)
    
    # # Try monthly precipitation record: 
    # # Read historic monthly weather data
    # df_hist = pd.read_csv(REPO_ROOT / "data/external_climate_data/basin_average_weather/prism_regional_monthly_1900_2025.csv", usecols=["year","month","ppt_watershed"])
    # # rename columns, and add date colume
    # df_hist.rename(columns={"ppt_watershed":"precip_mm"}, inplace=True)
    # df_hist['date'] = pd.to_datetime(df_hist[["year","month"]].assign(day=1))
    # validate_warm_spectral(df_daily=df_hist, num_simulations=50)
