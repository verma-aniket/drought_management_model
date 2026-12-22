from typing import Union
import numpy as np
import pandas as pd
from tqdm import tqdm

class WaterBalanceModel:
    def __init__(self,
                 params_dict, profiles_dict, bathymetry_df, env_flows_dict,
                 hydro_types_dict, tait_bf3_dict, lid_bf3_dict, lag_bf3_dict, maj_bf3_dict,
                 date_df, flow_df, weather_df, drought_indicator,
                 demand: Union[float, pd.DataFrame, None] = None):

        # Store all parameters and data matrices
        self.params = params_dict
        self.profiles = profiles_dict
        self.bathymetry = bathymetry_df
        self.env_flows = env_flows_dict

        # Store hydrologic year type and BF3/Tier 3 Habitat Conservation Plan Minimum Flows (in CFS)
        self.hydro_types = hydro_types_dict
        self.tait_bf3 = tait_bf3_dict
        self.lid_bf3 = lid_bf3_dict
        self.lag_bf3 = lag_bf3_dict
        self.maj_bf3 = maj_bf3_dict

        # store all dates as well as flow and weather time series data
        self.date = date_df                                                     # Input daily dates for efficient time keeping
        self.flow = flow_df                                                     # Input daily flow time series of all catchments, in MGD
        self.weather = weather_df                                               # Input daily weather time series of entire system

        # Unit conversion constants
        self.CFS_to_MGD = 0.646317                                              # cubic feet per second to million-gallons per day
        self.ft_to_mm = 304.8                                                   # feet to millimeter
        self.AF_to_MG = 0.325851                                                # acre-foot to million-gallons
        self.in_to_mm = 25.4                                                    # inches to mm
        self.MG_to_CCF = 1336.8056                                              # mega-gallons to centum cubic feet

        # Centralized look-up lists and arrays
        # Days in month for non-leap year, Index 1 = Jan, Index 2 = Feb, etc. Dummy 0 used for clean calendar month matching
        self.days_in_months_base = [0, 31, 28, 31, 30, 31, 30, 31, 31, 30, 31, 30, 31]
        # Discrete Felton pump flow rates in MGD
        self.felton_pump_rates = np.array([4.4, 5.9, 7.3, 8.4, 9.6, 10.2, 10.8, 11.7, 12.5, 13.7]) * self.CFS_to_MGD
        # Pre-existing (PX) legal bypass at Big Trees by calendar month, in CFS (index 1=Jan,..., 12=Dec) - section 3.7 of hydro model
        self.px_bypass_cfs = np.array([0, 20, 20, 20, 20, 20, 0, 0, 0, 10, 25, 20, 20], dtype=float) # note zero added so that index and month map exactly

        # Map static parameters
        self.c_lid = float(params_dict.get('c_lid', 0.0))                       # Liddel Creek maximium diversion capacity, MGD
        self.c_lag = float(params_dict.get('c_lag', 0.0))                       # Laguna Creek maximium diversion capacity, MGD
        self.c_maj = float(params_dict.get('c_maj', 0.0))                       # Majors Creek maximium diversion capacity, MGD
        self.c_NC  = float(params_dict.get('c_NC', 0.0))                        # North Coast Pipe maximium diversion capacity, MGD
        self.d_NC_Farm = float(params_dict.get('D_NC_farm', 0.0))               # annual North Coast farmers demand, MG
        self.c_tait = float(params_dict.get('c_tait', 0.0))                     # Tait Street maximum diversion capacity, MGD
        self.c_tait_total = float(params_dict.get('c_tait_total', 0.0))         # Combined maximum diversion capacity of Tait Street and NC, MGD
        self.c_LL_release = float(params_dict.get('c_LL_release', 0.0))         # LL Reservoir to GHWTP pipe maximum capacity, MGD
        self.slr_env_buffer = float(params_dict.get('slr_env_buffer', 0.323))   # SLR minimum environmental flow buffer at Felton Diversion
        self.d_slv = float(params_dict.get('D_SLV', 0.0))                       # San Lorenzo Valley daily demand from LL reservoir, MGD

        # Map monthly profiles
        self.p_NC_farm = profiles_dict['p_NC_farm']                             # North Coast farmer demand monthly distribution, %
        self.p_demand = profiles_dict['p_demand']                               # City of Santa Cruz urban demand monthly distribution, %
        self.c_tait_well = profiles_dict['c_tait_well']                         # Tait well maximum extraction, MGD
        self.c_b12 = profiles_dict['c_b12']                                     # Beltz 12 well maximum extraction, MGD
        self.c_oakwell = profiles_dict['c_oakwell']                             # Live Oak wells maximum extraction, MGD
        self.c_felton = profiles_dict['c_felton']                               # Felton Diversion pipeline to LL reservoir maximum capacity, MGD
        
        # Map water rights license limits
        self.WR_b12_limit = float(params_dict.get('WR_b12', 40.0))              # Beltz 12 Well Water Right (critically dry years only, resets Oct. 1st), MG
        self.WR_oakwell_limit = float(params_dict.get('WR_oakwell', 170.0))     # Live Oak Wells Water Right (resets Oct 1st), MG
        self.WR_felton_limit = float(params_dict.get('WR_felton', 977.0))       # SLR Felton Diversion Water Right (resets Sep 1st), MG
        self.WR_store_limit = float(params_dict.get('WR_store', 1825.0))        # Newell Creek Collection Water Right (resets Sep 1st), MG
        self.WR_release_limit = float(params_dict.get('WR_release', 1042.0))    # Newell Creek Diversion Water Right (resets Sep 1st), MG

        # Initialize rolling cumulative water rights ledgers and cumulative flow tracker (reset annually)
        self.WR_b12_accum = 0.0                       
        self.WR_oakwell_accum = 0.0                   
        self.WR_felton_accum = 0.0                    
        self.WR_store_accum = 0.0                     
        self.WR_release_accum = 0.0
        self.bt_nat_accum = 0.0

        # Map reservoir properties
        self.LL_min = float(params_dict.get('LL_min', 944.969))                 # LL reservoir minimum strorage volume, MG
        self.LL_max = float(params_dict.get('LL_max', 2859.737))                # LL reservoir maximum strorage volume, MG
        self.LL_reserve = float(params_dict.get('LL_reserve', 1070.0))          # LL reservoir drought reserve volume, MG
        self.LL_threshold = float(params_dict.get('LL_threshold', 2092.642))    # LL reservoir January 1st threshold volume, MG
        self.LL_initial = float(params_dict.get('LL_initial', 2670.0))          # LL reservoir storage on first day of simulation in dates.csv

        # Initialize permanent state variables (carried over day-to-day)
        self.V_newell = self.LL_initial                                         # Newell Creek water in LL reservoir, MG (initilized to start of simulation storage)
        self.V_felton = 0.0                                                     # Felton Diversion water in LL reservoir, MG
        self.V_precip = 0.0                                                     # direct precipitation water in LL reservoir, MG

        # Hydrologic climate and condition status variables
        self.crit_dry_threshold = 29000 * self.AF_to_MG                         # constant to check annual inflow against, in MG
        self.is_critically_dry_year = False                                     # critically dry if annual inflow from Big Trees is < 29000 AF
        self.hydro_block = 2                                                    # refers to condition of previous month as it depends on end-of-month cumulative flow (0=driest, 1=dry, 2=normal, 3=wet, 4=wettest)
        self.hydro_month_type = 'normal'                                        # assume that month prior to first simulation month is normal

        # Felton Pump status/conditions
        self.is_felton_pump_on = True                                           # checks if the Felton pump can be operated this year
        self.first_flush = True                                                 # checks if "first flush" has happened yet, resets every September, assume it has happened for initialization
        self.first_flush_counter = 0                                            # counter use to track first flush status
        self.first_flush_flow = float(params_dict.get('first_flush', 100.0))    # minimum first flush flow threshold, in CFS

        # Turbidity Flag parameters
        self.turb_flag = float(params_dict.get('turb_flag', 0.67))*self.in_to_mm# rainfall above which turbidity flag is raised, inches converted to mm
        self.slr_turb = np.zeros(len(self.weather), dtype=np.uint8)             # Turbidity flag for Felton and Tait Diversion
        self.nc_turb = np.zeros_like(self.slr_turb)                             # Turbidity flag for Liddel and Laguna Creek diversion
        self.maj_turb = np.zeros_like(self.slr_turb)                            # Turbidity flag for Majors Creek diversion

        # ENDOGENIZED DEMAND SETUP

        # constant demand class disagregation fraction assuming following order:
        #   class: single-family residential, multi-family residential, business, UCSC, industrial, municipal, irrigation, golf irrigation, other/water losses
        self.demand_class_frac = np.array([float(params_dict.get('f_sf',    0.360372)),
                                           float(params_dict.get('f_mf',    0.219821)),
                                           float(params_dict.get('f_bus',   0.180360)),
                                           float(params_dict.get('f_ucsc',  0.058839)),
                                           float(params_dict.get('f_ind',   0.013802)),
                                           float(params_dict.get('f_mun',   0.026605)),
                                           float(params_dict.get('f_irr',   0.028009)),
                                           float(params_dict.get('f_golf',  0.024083)),
                                           float(params_dict.get('f_loss',  0.088109))])
        
        # curtailment rates by demand class
        # index structure: level, class, year
        #   level: 0 to 5 (level 0 is do nothing)
        #   class: single-family residential, multi-family residential, business, UCSC, industrial, municipal, irrigation, golf irrigation, other/water losses
        #   year: 2010-2019, 2020-onwards
        self.curt_matrix = np.array([[[1.00,1.00],[1.00,1.00],[1.00,1.00],[1.00,1.00],[1.00,1.00],[1.00,1.00],[1.00,1.00],[1.00,1.00],[1.00,1.00]],
                                     [[0.95,0.89],[0.95,0.92],[0.95,0.95],[0.95,0.91],[0.95,0.95],[0.95,0.79],[0.95,0.75],[0.95,0.82],[1.00,1.00]],
                                     [[0.84,0.79],[0.87,0.84],[0.95,0.90],[0.85,0.81],[0.95,0.90],[0.76,0.58],[0.64,0.50],[0.73,0.64],[1.00,1.00]],
                                     [[0.73,0.68],[0.78,0.76],[0.92,0.85],[0.76,0.72],[0.90,0.85],[0.57,0.38],[0.34,0.25],[0.51,0.45],[1.00,1.00]],
                                     [[0.62,0.58],[0.69,0.68],[0.87,0.79],[0.66,0.62],[0.85,0.79],[0.41,0.17],[0.12,0.00],[0.34,0.26],[1.00,1.00]],
                                     [[0.48,0.51],[0.55,0.59],[0.70,0.60],[0.52,0.55],[0.67,0.60],[0.28,0.15],[0.00,0.00],[0.20,0.10],[1.00,1.00]]])

        # curtailment rates for north coast agriculture water use
        #   level: 0 to 5 (level 0 is do nothing)
        #   year: 2010-2019, 2020-onwards
        self.nc_ag_curt = np.array([[1.00,1.00],
                                    [0.95,0.95],
                                    [0.95,0.90],
                                    [0.90,0.85],
                                    [0.85,0.75],
                                    [0.67,0.30]])

        # Water rates data
        self.res_bounds = [float(params_dict.get('res_t1_lb', 0.0)),float(params_dict.get('res_t2_lb', 5.0)),float(params_dict.get('res_t3_lb', 9.0))]
        self.res_rates = [float(params_dict.get('res_t1_rate', 0.0)),float(params_dict.get('res_t2_rate', 5.0)),float(params_dict.get('res_t3_rate', 9.0))]
        self.com_rate = float(params_dict.get('com_rate', 17.45))
        self.ucsc_rate = float(params_dict.get('ucsc_rate', 18.46))
        self.irr_rate = float(params_dict.get('irr_rate', 30.68))
        self.nc_ag_rate = float(params_dict.get('nc_agg_rate', 10.35))

        # demand hardening factors
        self.lambda_h = 0.832798                                                # Calibrated to observed demand hardening
        # self.gamma = gamma                                                      # Sensitivity analysis - vary demand hardening strength [0, 100]
        # self.dh_ant = H_0                                                       # antecedent demand hardening [0, 100)
        self.dh_ant = 0                                                         # antecedent demand hardening [0, 100)
        self.event_stress_accum = 0.0                                           # Tracks stress accumluated during summer/non-peak months of curtailment event
        
        # Create a unique sequential key for every single month in the simulation timeline
        # This maps calendar (year, month) to a simple sequential integer index (0, 1, 2...)
        unique_months = self.date[['year', 'month']].drop_duplicates().sort_values(['year', 'month']).reset_index(drop=True)

        # Map (year, month) -> sequential month index for instant internal lookups
        self.month_to_idx = {tuple(x): i for i, x in enumerate(unique_months.values)}

        # Store and define demand varaibles
        self.GPCD_floor = float(params_dict.get('GPCD_floor', 0.0))             # Lower limit on demand (gallons per capita-day)

        # store demand based on input type
        if (demand is None) or (isinstance(demand, (float, int))):
            if demand is None:
                annual_demand=float(params_dict.get('annual_demand', 0.0))      # initial total annual demand (based on 2025 UWMP), MG
            elif isinstance(demand, (float, int)):
                annual_demand = float(demand)
            
            # Apply pre-hardening (no change if H_0 = 0)
            annual_demand_ini = annual_demand / (1 - self.dh_ant)

            # store raw value
            self.demand_input = annual_demand

            # build baseline demand vector (known a priori given demand inputs)
            self.demand_base = np.zeros(len(unique_months))
            self.population = float(params_dict.get('service_pop', 94992.0)) * np.ones(len(unique_months))
            self.sf_units = float(params_dict.get('sf_units', 19034.0)) * np.ones(len(unique_months))
            self.mf_units = float(params_dict.get('mf_units', 17450.0)) * np.ones(len(unique_months))
            for (yr, mn), idx in self.month_to_idx.items():
                # determine monthly demand, look up the monthly allocation fraction from profiles and multiply by annual demand
                self.demand_base[idx] = (float(self.p_demand.get(mn, 0.0)) / 100) * annual_demand_ini
        
        elif isinstance(demand, pd.DataFrame):
            # build baseline demand vector (known a priori given demand inputs)
            self.demand_base = np.zeros(len(unique_months))
            self.population = np.zeros(len(unique_months))
            self.sf_units = np.zeros(len(unique_months))
            self.mf_units = np.zeros(len(unique_months))
            for (yr, mn), idx in self.month_to_idx.items():
                # Grab original baseline projection and population
                self.demand_base[idx] = demand.loc[(demand['year'] == yr) & (demand['month'] == mn), ['demand_MG']].values[0][0]
                self.population[idx] = demand.loc[(demand['year'] == yr) & (demand['month'] == mn), ['population']].values[0][0]
                self.sf_units[idx] = demand.loc[(demand['year'] == yr) & (demand['month'] == mn), ['sf_hh']].values[0][0]
                self.mf_units[idx] = demand.loc[(demand['year'] == yr) & (demand['month'] == mn), ['mf_hh']].values[0][0]

            # store raw value
            self.demand_input = demand
            
        else:
            raise TypeError("Input must be a float/int, pd.DataFrame, or None")

        # Map curtailment policy persistence and recovery filters
        self.min_hold = int(params_dict.get('min_hold_months', 6))              # minimum number of months curtailment policy action is in place
        self.min_recovery = int(params_dict.get('min_recovery_months', 6))      # minimum number of months indicator should remain above "do nothing" threshold

        # create drought status variables
        self.deficit_status = False                                             # Booean variable that tracks if urban demand deficit is projected for the summer (May to Sep)
        self.drought_state = False                                              # Booean variable that tracks if curtailment can be actived (upon start of dry season)
        self.drought_indicator = drought_indicator                              # exogenous drought indicator vector (i.e., SRI) should be monthly (same length as demand vector)
        self.indicator_gate = float(params_dict.get('indicator_gate', 0.0))     # value above which drought indicator suggests normal conditions 
        self.indicator_hold = float(params_dict.get('indicator_hold', -1.0))    # value below curtailment order cannot be relaxed (can only maintain order or be increased) 

        # define curtailment action tracking variables
        self.eff_base_factor = 1.0 - self.dh_ant                                # Multiplier representing cumulative baseline reductions due to hardening 
        self.event_max_curtail = 0.0                                            # Tracks deepest curtailment order during event
        self.current_action = 0                                                 # Tracks current curtailment action index
        self.current_curtailment = 0                                            # Tracks current curtailment rate value
        self.months_in_curtailment = 0                                          # For implementing persistance filter, to be checked against min_hold
        self.consecutive_recovery_months = 0                                    # For reducing action flickering, to be checked against min_recovery
        self.min_hold_condition = False                                         # Tracks minimum hold requirement
        self.min_recovery_condition = False                                     # Tracks minimum recovery period requirement

        # create effective demand and active demand copies
        self.demand_eff_base = self.eff_base_factor * self.demand_base.copy()
        self.demand_active = self.demand_eff_base.copy()

    # STATE INITIALIZATION FUNCTIONS
    def initialize_state_values(self):
        """
        Initialize all state vectors to their original values at time t = 0.
        """

        # Initialize rolling cumulative water rights ledgers
        self.WR_b12_accum = 0.0                       
        self.WR_oakwell_accum = 0.0                   
        self.WR_felton_accum = 0.0                    
        self.WR_store_accum = 0.0                     
        self.WR_release_accum = 0.0
        self.bt_nat_accum = 0.0

        # Initialize permanent state variables 
        self.V_newell = self.LL_initial
        self.V_felton = 0.0
        self.V_precip = 0.0

        # Initialize Hydrologic climate and condition status variables
        self.is_critically_dry_year = False
        self.hydro_block = 2
        self.hydro_month_type = 'normal'

        # Initialize Felton Pump status/conditions
        self.is_felton_pump_on = True
        self.first_flush = True
        self.first_flush_counter = 0

        # Initialize Turbidity Flag parameters
        self.slr_turb = np.zeros(len(self.weather), dtype=np.uint8)             # Turbidity flag for Felton and Tait Diversion
        self.nc_turb = np.zeros_like(self.slr_turb)                             # Turbidity flag for Liddel and Laguna Creek diversion
        self.maj_turb = np.zeros_like(self.slr_turb)                            # Turbidity flag for Majors Creek diversion

        # Initialize define curtailment action tracking variables
        self.deficit_status = False                                             # Tracks if urban demand deficit is projected for the summer (May to Sep) 
        self.drought_state = False                                              # Tracks if drought declaration is active
        self.eff_base_factor = 1.0 - self.dh_ant                                # Multiplier representing cumulative baseline reductions due to hardening 
        self.event_max_curtail = 0.0                                            # Tracks deepest curtailment order during active event
        self.current_action = 0                                                 # Tracks current curtailment action index
        self.current_curtailment = 0                                            # Tracks current curtailment rate value
        self.months_in_curtailment = 0                                          # For implementing persistance filter, to be checked against min_hold
        self.consecutive_recovery_months = 0                                    # For reducing action flickering, to be checked against min_recovery
        self.min_hold_condition = False                                         # Tracks minimum hold requirement
        self.min_recovery_condition = False                                     # Tracks minimum recovery period requirement
        self.event_stress_accum = 0.0                                           # Tracks stress accumluated during curtailment event

        # Initialize effective demand and active demand
        self.demand_eff_base = self.eff_base_factor * self.demand_base.copy()
        self.demand_active = self.demand_eff_base.copy()

    def get_days_in_month(self, year: int, month: int) -> int:
        """
        Natively determines the number of days in a specific month,
        accounting for leap years via inline modulo math.
        """
        # Native inline leap year evaluation
        is_leap = (year % 4 == 0 and year % 100 != 0) or (year % 400 == 0)
        
        # Override February to 29 days during a leap year
        if month == 2 and is_leap:
            return 29

        return self.days_in_months_base[month]
      
    def check_and_reset_water_rights(self, month: int, day: int):
        """
        Executes at the start of every single simulated day to clear 
        the cumulative counters on their exact calendar permit anniversaries.
        """
        # September 1st Reset Trigger
        if month == 9 and day == 1:
            self.WR_felton_accum = 0.0
            self.WR_store_accum = 0.0
            self.WR_release_accum = 0.0
            
        # October 1st Reset Trigger
        if month == 10 and day == 1:
            self.WR_b12_accum = 0.0
            self.WR_oakwell_accum = 0.0
            self.bt_nat_accum = 0.0     # reset at the start of the water year
            self.deficit_status = False # reset at the start of the water year

    def update_felton_pump_status(self, month: int, day: int):
        """
        Evaluates operational season rules for the Felton Diversion pump.
        Turns off the pump on Jan 1st if Loch Lomond reservoir storage exceeds the safety threshold.
        Automatically enables the pump on Sept 1st for the upcoming water year.
        """
        
        # 1. Compute total current reservoir storage volume across all water accounts
        total_storage = self.V_newell + self.V_felton + self.V_precip
        
        # 2. January 1st Rule Evaluation
        if month == 1 and day == 1: 
            if total_storage > self.LL_threshold: # If reservoir storage exceeds threshold on Jan 1st, Felton pump deactivated for the season
                self.is_felton_pump_on = False
            else: # Otherwise, pump remains active
                self.is_felton_pump_on = True
                
        # 3. September 1st Reactivation Rule
        if month == 9 and day == 1:
            self.is_felton_pump_on = True
    
    def check_critically_dry(self, year: int, month: int, day: int, lookup_dict: dict):
        """
        Checks if year will be critically dry based on total inflow at bigtrees.
        Updates the critically dry status parameters.
        Only checks once per year because status is fixed for the year.
        """

        # Check if start of new water year
        if month == 10 and day == 1:
            if lookup_dict[year+1] == 1: # year+1 because water year, not calendar year
                self.is_critically_dry_year = True
            else:
                self.is_critically_dry_year = False

    def get_critically_dry(self):
        """
        Returns dictionary mapping water year to 1 if water year is critically dry, 0 otherwise.
        """
        # grab relevant data from flows dataframe
        bt_day = self.flow[['bigtrees_nat']].copy()
        bt_day['year'] = self.date[['year']].values.copy()
        bt_day['month'] = self.date[['month']].values.copy()

        # add water year column
        bt_day['wy_toggle'] = 0
        bt_day.loc[bt_day['month'] >= 10, 'wy_toggle'] = 1
        bt_day['wy'] = bt_day['year'] + bt_day['wy_toggle']

        # drop unwanted columns
        bt_day.drop(columns=['year', 'month', 'wy_toggle'], inplace=True)

        # determine annual inflow based on water year
        bt_ann = bt_day.groupby(by=['wy']).sum().reset_index(drop=False)

        # check if this water year will be critically dry
        bt_ann['crit_dry'] = 0
        bt_ann.loc[bt_ann['bigtrees_nat'] < self.crit_dry_threshold, 'crit_dry'] = 1

        # convert to dictionary for easy look-up
        bt_ann.drop(columns=['bigtrees_nat'], inplace=True)
        key_col = 'wy'
        val_col = 'crit_dry'
        
        return dict(zip(bt_ann[key_col], bt_ann[val_col]))

    def check_first_flush(self, month: int, day: int, bt_flow: float):
        """
        From UMass Model report:
        - Felton water cannot be diverted if the "first flush has not occurred yet
        - first flush represents conditions required to inflate the Felton Dam and enable pumping at Felton Diversion
        - condition: SLR flow at big trees must exceed first flush flow (100 CFS) for ANY 2 days following Sept. 1st
        - assume that the first flush conditions lasts until Sept. 1st of the next year 
        """
        # reset first flush status
        if (month == 9) and (day == 1):
            self.first_flush = False
            self.first_flush_counter = 0

        if not self.first_flush:
            if bt_flow >= (self.first_flush_flow * self.CFS_to_MGD):
                self.first_flush_counter += 1
            if self.first_flush_counter > 1:
                self.first_flush = True
    
    def get_turbidity(self):
        """
        Stores daily turbidity flag vectors for multiple water supply streams. 
        Based on these rules from the UMass Model Report: 
        - Tait and Felton diversions are shut down on the current day plus 2 additional days 
          if current day rainfall exceeds 0.67 inches
        - Laguna and Liddell diversions are shut down on the current day plus 1 additional day
          if current day rainfall exceeds 0.67 inches
        - Majors diversion is shut down on the current day plus the truncated integer value of 
          3 times the current day rainfall additional days if current day rainfall exceeds 0.67 inches
            - For instance, if the daily rainfall is 3.4 inches, the truncated value of 3x3.4=10.2 is 10. 
            - Then, the diversion will be shut down for 11 days.
        
        Assumptions
        - can use average precipitaion for all turbidity flags (instead of watershed specific precipitation)
        """
        # get precipitation data
        precip = np.array(self.weather['precip_mm'].values)
        event = (precip > (self.turb_flag * self.in_to_mm)).astype(np.uint8)

        # SLR turbidity flag
        SLR_flag = event.copy()
        SLR_flag[1:] += event[:-1]
        SLR_flag[2:] += event[:-2]
        self.slr_turb = 1 - SLR_flag
        
        # Liddel and Laguna turbidity flag
        NC_flag = event.copy()
        NC_flag[1:] += event[:-1]
        self.nc_turb = 1 - NC_flag

        # Majors turbidity flag
        MAJ_flag = np.zeros(len(precip), dtype=bool)
        event_days = np.flatnonzero(precip > (self.turb_flag * self.in_to_mm))
        durations = (3 * precip[event_days]).astype(np.int32)
        for i, d in zip(event_days, durations):
            MAJ_flag[i:min(i + d + 1, len(MAJ_flag))] = True
        MAJ_flag = MAJ_flag.astype(np.uint8)
        self.maj_turb = 1 - MAJ_flag

    # CURTAILMENT POLICY FUNCTIONS
    def curtailment_policy(self, policy_params: list, month: int, drought_indicator: float, reservoir_storage: float):
        """
        Two-Tiered April Gate Policy:
        1. Projected May to September demand deficit condition acts as a gate. 
           If deficit is projected, Drought State is ACTIVE and curtailment can occur.
           Otherwise, Drought State is INACTIVE and curtailment option is locked until next year.
        2. If Drought State is ACTIVE, monthly reservoir storage triggers Action Levels 1-5.
        3. Curtailment actions begin in May and last until at least max(min_hold, min_recovery) months have passed.
        i.e., if max(min_hold, min_recovery) = max(6, 6) = 6, then curtailment mandate will be in effect from at least May to October.
        """
        # --- Step 1: Extract policy parameters ---
        K1, K2, K3, K4, K5 = policy_params

        # --- Step 2: April End/May Start Annual Gate Check ---
        if not self.drought_state:
            # We are currently in Normal Mode (Level 0).
            # Only check the drought gate when entering the dry season (start of May)
            if month == 5:  # End of April/Beginning of May Evaluation
                if self.deficit_status:
                    self.drought_state = True   # Drought Active for upcoming dry season
                else:
                    return 0  # Normal Operations
            else:
                return 0 # Normal Operations outside May check
        else:
            # Drought state is ALREADY ACTIVE from a previous time step.
            # Bypass the May calendar check and remain in active mode until exit conditions trigger.
            pass
                
        # --- Step 3: Determine Active Curtailment Action ---
        if not self.drought_state:
            # Safety lock - System is in Normal Mode (Level 0)
            return 0
        else:
            # System is in Active Drought Mode -> Check Reservoir Thresholds
            if reservoir_storage >= K1:       # V >= K1
                return 0
            elif reservoir_storage >= K2:     # K2 <= V < K1
                return 1
            elif reservoir_storage >= K3:     # K3 <= V < K2
                return 2
            elif reservoir_storage >= K4:     # K4 <= V < K3
                return 3
            elif reservoir_storage >= K5:     # K5 <= V < K4
                return 4
            else:                             # V < K5
                return 5

    def check_curtailment_exit_conditions(self) -> bool:
        """
        Strategy Checking Function: Evaluates if both persistence filter/minimum hold time
        and minimum recovery time conditions are satisfied to declare curtailment event over.
        """
        hold_period_satisfied = (self.months_in_curtailment >= self.min_hold)
        recovery_period_satisfied = (self.consecutive_recovery_months >= self.min_recovery)
        
        return hold_period_satisfied and recovery_period_satisfied

    def apply_demand_hardening(self):
            """
            Curtailment Order Function: Permanently ratchets down the baseline demand ceiling
            and resets event tracking variables upon drought exit.
            """
            
            if self.event_stress_accum > 0.0: # and self.gamma > 0.0
                empirical_fraction = self.event_max_curtail * (
                    1.0 - np.exp(-self.lambda_h * self.event_stress_accum)
                    )
                # hardened_loss_fraction = (self.gamma / 100.0) * empirical_fraction
                # self.eff_base_factor *= (1.0 - hardened_loss_fraction)
                self.eff_base_factor *= (1.0 - empirical_fraction)
            
            # Reset event state counters
            self.drought_state = False
            self.event_max_curtail = 0.0
            self.current_action = 0
            self.current_curtailment = 0
            self.months_in_curtailment = 0
            self.consecutive_recovery_months = 0
            self.event_stress_accum = 0.0

    def update_monthly_curtailment_policy(self, policy_params: list, month: int, year: int, 
                                          drought_indicator: float, reservoir_storage: float,
                                          demand_frac: np.ndarray):
        """
        Orchestrator Function: Executes indicator lookup, strategy evaluation, 
        and state updates on the 1st day of every month.

        Inputs:
            policy params: list which contains thresholds in the form [K1, K2, K3, K4, K5]
            month: month integer
            year: year integer
            drought_indicator: previous month's SRI or SPI
            reservoir_storage: current reservoir storage in MG
            demand_frac: fraction of total city demand in the form:
                [single-family residential, multi-family residential, business, UCSC, industrial, municipal, irrigation, golf irrigation, other/water losses]
        """
        # Lookup raw policy action tier from reservoir thresholds
        raw_action = self.curtailment_policy(policy_params, month, drought_indicator, reservoir_storage)
        
        # Case A: Normal Operations (Outside Drought State)
        if not self.drought_state:
            # explicitly make sure all actions and counters are set to 0
            self.event_max_curtail = 0.0
            self.current_action = 0
            self.current_curtailment = 0.0
            self.months_in_curtailment = 0
            self.consecutive_recovery_months = 0
            self.event_stress_accum = 0.0
            return

        # Case B: Drought Declaration & Curtailment Event Initiation (May 1st Gate Triggered)
        if self.drought_state and self.current_action == 0 and raw_action > 0:
            self.current_action = raw_action
            self.months_in_curtailment = 1
            # drought could be declared but reservoir might be full
            self.consecutive_recovery_months = 1 if (drought_indicator > self.indicator_gate) or (reservoir_storage >= self.LL_threshold) else 0
            self.current_curtailment = 1 - sum(demand_frac * self.curt_matrix[self.current_action,:,1 if year > 2019 else 0])
            self.event_max_curtail = self.current_curtailment
            return

        # Case C: Manage On-going Curtailment Event

        # Track recovery status based on two conditions:
        #   1. SRI-12 > indicator_gate suggests return to normal conditions
        #   2. reservoir storage is above reservoir threshold, suggests reservoir returning to normal conditions
        in_recovery = (drought_indicator > self.indicator_gate) or (reservoir_storage >= self.LL_threshold)

        # 1. Check if self.min_recovery (i.e., 6 months) full recovery months have already elapsed prior to today (Day 1 of current month)
        if in_recovery and self.check_curtailment_exit_conditions():
            # FULL DROUGHT EXIT: Applies demand hardening & resets self.drought_state = False
            self.apply_demand_hardening()
            return  # Exits update_monthly_curtailment_policy function immediately (returns None)

        # 2. Update recovery clock for the current month being entered
        if in_recovery:
            self.consecutive_recovery_months += 1
        else:
            # reset recovery clock if conditions get worse, must be a full consecutive recovery
            self.consecutive_recovery_months = 0
            # can potentially relax this with a softer recovery approach:
            # if conditions get worse, decrease recovery tracker with safety to avoid dipping below zero
            # self.consecutive_recovery_months = max(0, self.consecutive_recovery_months - 1)
        
        # 3. Handle Action Transitions (while still inside the drought event)
        if (raw_action == 0) or in_recovery:
            # Hold current restriction in place until exit conditions met
            pass

        elif raw_action > self.current_action:
            # ESCALATION: Storage dropped deeper -> Escalate immediately
            self.current_action = raw_action
            self.months_in_curtailment = 0 # reset curtailment month counter as conditions become worse

        elif raw_action < self.current_action:
            # DE-ESCALATION: Storage improved -> Step down only if min_hold satisfied and indicator is above hold threhold
            if (self.months_in_curtailment >= self.min_hold) and (drought_indicator > self.indicator_hold):
                self.current_action = raw_action

        else:
            # STABLE ACTION (raw_action == current_action)
            # Maintain current restriction level
            # If raw_action is 0 (first block), strategy is to hold current curtailment
            # order until drought is over.
            pass

        # 3. Commit policy action updates if demand being curtailed
        if self.current_action > 0:
            # advance duration counter
            self.months_in_curtailment += 1

            # update curtailment rate
            self.current_curtailment = 1 - sum(demand_frac * self.curt_matrix[self.current_action,:,1 if year > 2019 else 0])
            
            # update max curtailment
            self.event_max_curtail = max(self.event_max_curtail, self.current_curtailment)

            # update cumulative curtailment stress, only count stress in peak-months (May to October):
            if ((month >= 5) and (month <= 10)) or (year <= 2010):
                self.event_stress_accum += max(0.0, self.current_curtailment)

    # DEFICIT FORECAST FUNCTIONS
    def get_hydro_block(self, month: int, cum_flow_apr: float) -> tuple[int, str]:
        """
        Returns the hydrologic condition block index and label:
        (0, 'driest'), (1, 'dry'), (2, 'normal'), (3, 'wet'), or (4, 'wettest')
        based on cumulative October-April naturalized Big Trees flow (in MG).
        Note: Both hydro_type_apr and cum_flow_apr must be in the same volume units.
        """
        if cum_flow_apr <= self.hydro_types[month]['driest']:
            return (0, 'driest')
        elif cum_flow_apr <= self.hydro_types[month]['dry']:
            return (1, 'dry')
        elif cum_flow_apr <= self.hydro_types[month]['normal']:
            return (2, 'normal')
        elif cum_flow_apr <= self.hydro_types[month]['wet']:
            return (3, 'wet')
        else:
            return (4, 'wettest')

    def estimate_tait_nat_daily_flows(self, bt_nat_cfs: np.ndarray) -> np.ndarray:
        """
        Estimates unimpaired/naturalized flow downstream at Tait Street (Tc, in cfs) from 
        naturalized Big Trees flow (BTUn, in cfs) using the piecewise power-law 
        regressions from Section 2.5 of the Santa Cruz hydrology model.
        """
        bt_arr = np.asarray(bt_nat_cfs, dtype=float)
        
        # Piecewise power-law regression split at 30 cfs
        tc_arr = np.where(
            bt_arr < 30.0,
            0.94378 * (bt_arr ** 1.05578),
            1.16888 * (bt_arr ** 0.99281)
        )
        
        # Physical guard: Tait Street flow is never less than Big Trees flow, with a 0.01 cfs floor
        tc_arr = np.maximum(tc_arr, bt_arr)
        tc_arr = np.maximum(tc_arr, 0.01)
        
        return tc_arr

    def estimate_tait_available(self, ts_cfs: np.ndarray, months: list[int], hydro_year: str, tait_bf3_dict: dict) -> np.ndarray:
        """
        Computes total San Lorenzo River flow available for diversion after 
        Tait Street HCP Tier III instream bypass requirements (TaitHCP3[:, 6], in cfs).

        Parameters:
        - ts_cfs: Unimpaired flow at Tait Street (cfs), scalar or array for May-Sep.
        - months: Calendar month(s) (1-12, e.g., [5, 6, 7, 8, 9]).
        - hydro_year: Hydrologic year classification (i.e., driest, dry, normal, wet, or wettest).
        - tait_bf3_table: 12x5 array of HCP Tier III baseflows (rows=Jan..Dec, cols=Block 1..5).
        
        Note: By default, the Tait bf3 flows blend the 3-day/week 10 cfs smolt pulse in dry/driest May.
        """
        
        # Look up monthly HCP Tier III baseflow goals (0-indexed)
        bypass_cfs = np.array([tait_bf3_dict[m][hydro_year] for m in months]).astype(float)
            
        # Available flow at Tait Street = max(0, Unimpaired Tait - Required Bypass)
        avail_tait = np.maximum(0.0, ts_cfs - bypass_cfs)
        
        return avail_tait

    def split_slr_available_flow_cfs(self, bt_nat_cfs: np.ndarray, tait_avail_cfs: np.ndarray, months: list[int]) -> tuple[np.ndarray, np.ndarray]:
        """
        Splits total HCP-available San Lorenzo River flow (avail_tait_cfs) into:
        1. bt_hcp3_cfs: Operational flow available at Big Trees / Felton (BTFinal3[:, 3])
        2. ts_hcp3_cfs: Additional operational flow available downstream at Tait Street (TBTait3[:, 5])

        Parameters:
        - bt_nat_cfs: Naturalized Big Trees flow (cfs).
        - tait_avail_cfs: Total river water available after Tait HCP bypass (cfs).
        - months: Calendar month(s) (1-12, e.g., [5, 6, 7, 8, 9]).
        """

        # 1. HCP available flow at Big Trees (cannot exceed physical BT flow or downstream HCP allowance)
        avail_hcp_bt = np.minimum(bt_nat_cfs, tait_avail_cfs)

        # 2. Pre-Existing (PX) legal bypass rule at Big Trees (May=20 cfs, Jun-Aug=0 cfs, Sep=10 cfs)
        px_bypass = self.px_bypass_cfs[np.asarray(months, dtype=int)]
        avail_px_bt = np.maximum(0.0, bt_nat_cfs - px_bypass)

        # 3. Operational flow available at Big Trees (stricter of HCP and PX limits)
        bt_hcp3_cfs = np.minimum(avail_hcp_bt, avail_px_bt)

        # 4. Additional operational flow available downstream at Tait Street (TBTait3)
        # Includes water bypassed at BT due to PX rules + tributary accretion between BT and Tait
        ts_hcp3_cfs = np.maximum(0.0, tait_avail_cfs - bt_hcp3_cfs)

        return bt_hcp3_cfs, ts_hcp3_cfs

    def estimate_nc_cfs(self, bt_nat_cfs: np.ndarray, block_idx: int, hydro_type: str, months: list[int]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """
        Predicts May–September operational divertible flows (cfs) for Laguna (LGHCP3), 
        Majors (MJHCP3), and Liddell Spring (LDHCP3) from naturalized Big Trees flow (cfs).
        
        Parameters:
        - bt_nat_cfs: 5-element array of naturalized Big Trees flow (cfs) for [May, Jun, Jul, Aug, Sep].
        - block_idx: 0-based hydrologic condition block (0=driest .. 4=wettest).
        
        Returns:
        - (lg_hcp3, mj_hcp3, ld_hcp3) in cfs.
        """
        bt = np.asarray(bt_nat_cfs, dtype=float)

        # 1. San Vicente Summer Curve (May–Oct)
        sv = np.maximum(0.01, 1e-7 * (bt ** 3) - 0.0002056 * (bt ** 2) + 0.138272 * bt - 0.75)

        # 2. Upper Laguna (LGc)
        if block_idx <= 1:
            lg = np.where(sv < 1.0, 0.4043 * (sv ** 0.1109),
                np.where(sv < 20.0, 0.3987 * (sv ** 1.1047), 0.5452 * sv))
        elif block_idx == 2:
            lg = np.where(sv < 1.0, 0.5796 * (sv ** 0.0957), 0.5452 * sv)
        else:
            lg = np.where(sv < 1.0, 0.7551 * (sv ** 0.088),
                np.where(sv < 20.0, 0.748 * (sv ** 0.8944), 0.5452 * sv))
        lg = np.maximum(0.01, lg)

        # 3. Upper Majors (MJc)
        if block_idx <= 1:
            mj = np.where(lg < 1.0, 0.4455 * lg + 0.5257,
                np.where(lg < 10.0, 0.9577 * (lg ** 0.7601), 0.2225 * (lg ** 1.3962)))
        elif block_idx == 2:
            mj = np.where(lg < 1.0, 0.5574 * lg + 0.6361,
                np.where(lg < 10.0, 1.1947 * (lg ** 0.6766), 0.2225 * (lg ** 1.3962)))
        else:
            mj = np.where(lg < 1.0, 0.6148 * lg + 0.8721,
                np.where(lg < 10.0, 1.4873 * (lg ** 0.581), 0.2225 * (lg ** 1.3962)))
        mj = np.maximum(0.01, mj)

        # 4. Liddell Spring (LDc)
        ld = np.where(lg < 4.0, 1.8414 * (lg ** 0.1325), 1.5252 * (lg ** 0.2717))
        ld = np.maximum(0.01, ld)

        # 5. Anadromous Reach Flows (LGAc, MJAc, LDAc)
        lga = np.maximum(0.01, 1.4004 * (lg ** 1.013))
        mja = np.maximum(0.01, 0.9278 * (mj ** 1.0911))
        lda = np.maximum(0.01, 0.5507 * np.exp(0.8614 * ld))

        # 6. Tier III Flow Goals (with May smolt outmigration adjustment)
        lg_goal = np.array([self.lag_bf3[m][hydro_type] for m in months])
        mj_goal = np.array([self.maj_bf3[m][hydro_type] for m in months])
        ld_goal = np.array([self.lid_bf3[m][hydro_type] for m in months])

        if block_idx >= 2:
            lg_goal[0] = max(lg_goal[0], 3.8)
            mj_goal[0] = max(mj_goal[0], 3.4)
        else:
            lg_goal[0] = (3.0 / 7.0) * 3.8 + (4.0 / 7.0) * lg_goal[0]
            mj_goal[0] = (3.0 / 7.0) * 3.4 + (4.0 / 7.0) * mj_goal[0]

        # 7. Divertible Operational Flow (capped at upper station flow)
        lg_hcp3 = np.minimum(lg, np.maximum(0.0, lga - lg_goal))
        mj_hcp3 = np.minimum(mj, np.maximum(0.0, mja - mj_goal))
        ld_hcp3 = np.minimum(ld, np.maximum(0.0, lda - ld_goal))

        return ld_hcp3, lg_hcp3, mj_hcp3

    def estimate_newell_cfs(self, bt_nat_cfs: np.ndarray) -> np.ndarray:
        """
        Predicts May–September local inflow into Loch Lomond 
        reservoir (LLc, in cfs) from naturalized Big Trees flow (cfs).
        
        Parameters:
        - bt_nat_cfs: 5-element array of naturalized Big Trees flow (cfs) for [May, Jun, Jul, Aug, Sep].
        
        Returns:
        - ll_inflow in cfs.
        """

        # Loch Lomond Local Inflow (Sections 1.6 Upper Newell -> 1.7 Loch Lomond Dam)
        upper_newell = 0.00906 * (bt_nat_cfs ** 1.24839)
        ll_inflow = np.maximum(0.01, upper_newell * (8.25 / 4.81))

        return ll_inflow

    def estimate_river_supply(self, bt: np.ndarray, tait: np.ndarray, lid: np.ndarray, lag: np.ndarray, maj: np.ndarray, d_farmer: np.ndarray) -> np.ndarray:
        """
        Esimate total river supply volume given:
            1. average daily flowrates of all supply sources in MGD
            2. average daily farmer demand
            3. maximum diversion capacities (NC creeks, Tait diversion)
        Assumptions:
            - little to no rain during summer months (to bypass turbidity check)
            - Felton pump will not be used in May or September (pump is off from June to August) 
        Notes:
            - Update: added tait groundwater supply
        """

        # initialize variables
        available_SW_supply = np.zeros_like(bt)

        # Loop over summer months
        for m in range(len(bt)):
            ### A. NC Supply
            # 1. Account for individual creek capacities and total NC pipeline capacity
            total_NC_supply = min(min(self.c_lid, lid[m]) + min(self.c_lag, lag[m]) + min(self.c_maj, maj[m]), self.c_NC)

            # 2. Account for farmer demand
            available_NC_supply = total_NC_supply - d_farmer[m]

            ### B. Supply at Tait Street - account for total diversion capacity and environmetal flow buffer
            # 1. Available river water at Tait Street diversion
            total_slr_supply = max(0.0, bt[m] + tait[m] - self.slr_env_buffer)

            # 2. Apply Tait diversion capacity
            available_tait_supply = min(total_slr_supply, self.c_tait)

            ### C. Combined NC, Tait Div, and Tait Well Supply
            # 1. Groundwater Well Extraction capped by monthly profile limit
            tait_well_supply = self.c_tait_well.get(m+5, 0.0) # harde-coding summer months here

            # 2. Total diversion capped by total Tait diversion capacity
            available_SW_supply[m] = min(available_NC_supply + available_tait_supply + tait_well_supply, self.c_tait_total)

        return available_SW_supply

    def deficit_forecast(self, 
                         effective_annual_demand: float,
                         LL_vol: float,
                         WR_LL_store: float, WR_LL_release: float,
                         WR_b12: float, WR_oakwell: float,
                         deficit_threshold: float = 0.0):
        """
        Performs simple supply forecast based on hydrologic condition. Uses scaled cumulative flow forecasts together with the 
        Hydrologic Model to predict supply from May to September. Compares projected supply with current effective demand and 
        computes monthly water deficit volumes. 
        
        If deficit volume exceeds deficit_threshold, sets deficit_status to True (deficit is projected),
        otherwise sets deficit_status to False (no deficit expected).

        Inputs:
            effective_annual_demand: projected annual demand, in MG
            LL_vol: reservoir volume at the start of the month, in MG
            WR_LL_store: water right indicating how much Newell water can be stored in the reservoir, in MG
            WR_LL_release: water right indicating how much Newell reservoir water can be diverted to the WTP, in MG
            WR_b12: water right indicating how much ground water can be extracted from the Beltx 12 wells, in MG
            WR_oakwell: water right indicating how much ground water can be extracted from the Live Oakwells, in MG
            deficit_threhold: total deficit volume above which function will return True, in MG (default is 0 MG)

        Notes:
        1. Assumes that the current month is May as the function can only be called at
        the start of May.
        2. Cannot store Newell inflow in July and August.
        3. Precipitation supply into reservoir is neligible.
        4. WR_LL_store and WR_LL_release reset in September, the last summer month
        """

        # define summer months (May to September)
        summer_months = [5,6,7,8,9]

        # 1. Compuate scaling factor (to scale flows relative to cumulative flow volumes)
        alpha = self.bt_nat_accum / self.hydro_types[4][self.hydro_month_type]

        # 2. Compute projected monthly flow volumes in average MG per day
        Q_bt_mgd = alpha * np.array([
            (self.hydro_types[i][self.hydro_month_type] - self.hydro_types[i-1][self.hydro_month_type]) / self.days_in_months_base[i] for i in summer_months
        ])

        # 3. Convert flow volumes from average daily MGD to average daily CFS
        Q_bt_nat_cfs = (1/self.CFS_to_MGD) * Q_bt_mgd

        # 4. Estimate unimpaired/naturalized flows at Tait Street
        Q_tait_nat_cfs = self.estimate_tait_nat_daily_flows(bt_nat_cfs=Q_bt_nat_cfs)

        # 5. Estiamte available flow at Tait
        Q_tait_avail_cfs = self.estimate_tait_available(
            ts_cfs=Q_tait_nat_cfs, 
            months=summer_months, 
            hydro_year=self.hydro_month_type, 
            tait_bf3_dict=self.tait_bf3)

        # 6. Split flow and extract operational flows into upstream Big Trees/Felton yeild and downstream Tait Street yield
        bt_hcp3_cfs, ts_hcp3_cfs = self.split_slr_available_flow_cfs(
            bt_nat_cfs=Q_bt_nat_cfs, 
            tait_avail_cfs=Q_tait_avail_cfs, 
            months=summer_months)

        # 7. Determine operational flows from North Coast Creeks and Newell Creek Inflow into LL Reservoir
        ld_hcp3_cfs, lg_hcp3_cfs, mj_hcp3_cfs = self.estimate_nc_cfs(
            bt_nat_cfs=Q_bt_nat_cfs,
            block_idx=self.hydro_block,
            hydro_type=self.hydro_month_type, 
            months=summer_months)

        # 8. Determine newell flow (inflow into LL reservoir)
        new_MGD = self.CFS_to_MGD * self.estimate_newell_cfs(bt_nat_cfs=Q_bt_nat_cfs)

        # 9. Compute average daily farmer demand (MGD)
        monthly_fractions = np.array([self.p_NC_farm.get(m, 0.0) / 100 for m in summer_months])
        farmer_monthly_demand_MG = self.d_NC_Farm * monthly_fractions
        farmer_daily_demand_MGD = np.array([farmer_monthly_demand_MG[m-summer_months[0]] / self.days_in_months_base[m] for m in summer_months])

        # 10. Estimate average daily surface water supply flow in MGD
        sw_supply_MGD = self.estimate_river_supply(
            bt=self.CFS_to_MGD * bt_hcp3_cfs,
            tait=self.CFS_to_MGD * ts_hcp3_cfs,
            lid=self.CFS_to_MGD * ld_hcp3_cfs,
            lag=self.CFS_to_MGD * lg_hcp3_cfs,
            maj=self.CFS_to_MGD * mj_hcp3_cfs,
            d_farmer=farmer_daily_demand_MGD)

        # 11. Convert average daily surface water supply flowrates into monthly volumes
        sw_supply_MG = np.array([sw_supply_MGD[m-summer_months[0]] * self.days_in_months_base[m] for m in summer_months])

        # 12. Project monthly urban demand volumes
        urban_demand_MG = effective_annual_demand * np.array([(self.p_demand[m] / 100) for m in summer_months])

        # 13. Compute Demand Deficit before reservoir and ground water
        demand_gap = np.maximum(urban_demand_MG - sw_supply_MG, 0.0)

        # 14. Monthly Reservoir Mass Balance
        #   Note: WR for LL store and release resets in September 
        V_current = LL_vol
        WR_store_remaining = WR_LL_store
        WR_release_remaining = WR_LL_release
        demand_deficit = np.zeros_like(demand_gap)
        for i in range(len(summer_months)):

            # define month
            month = 5 + i

            # Determine total monthly inflow
            newell_supply = new_MGD[i] * self.days_in_months_base[month]

            # Determine SLV and environmental spill requirement demands
            slv_demand = self.d_slv * self.days_in_months_base[month]
            env_spill = self.get_LL_env_flow(month, V_current, new_MGD[i]) * self.days_in_months_base[month]

            # Update reservoir volume after accounting for inflow and non urban demand outflows
            delta_V = newell_supply - slv_demand - env_spill
            if delta_V < 0:
                # reservoir volume loss, clip at drought reserve
                V_new = max(self.LL_reserve, V_current + delta_V)
                # if V_new is drawn down to reserve volume, no more water for urban demand
                # note: this also may indicate that the SLV demand and/or environmental spill requirment cannot be met this month
                if V_new <= self.LL_reserve:
                    # no change in demand deficit
                    demand_deficit[i] = demand_gap[i]
                    continue
            else:
                # reservoir volume gain

                # unless it's September, check with water right to see how much Newell water can be stored
                if month < 9:
                    newell_store = min(WR_store_remaining, newell_supply - env_spill)
                    # Update water right for the next month
                    WR_store_remaining -= newell_store
                else:
                    newell_store = newell_supply - env_spill

                # Update reservoir volume 
                V_new = min(self.LL_max, V_current + newell_store - slv_demand)
            
            # The remaining reservoir volume can be used to meet urban demand, conditional on release rights, unless it's September
            if month < 9:
                water_release_avail = min(WR_release_remaining, max(0.0, V_new - self.LL_reserve))
            else:
                water_release_avail = max(0.0, V_new - self.LL_reserve)

            # Can only supply the minimum between:
            #   1. Maximum release capacity
            #   2. total volume available to release after accounting for water rights
            #   3. demand that must be met this month
            water_release_actual = min(self.c_LL_release * self.days_in_months_base[month],
                                       water_release_avail,
                                       demand_gap[i])
            
            # update water right, unless it's September
            if month < 9:
                WR_release_remaining -= water_release_actual

            # update demand defict
            demand_deficit[i] = demand_gap[i] - water_release_actual

            # update reservoir volume for the next month
            V_current = V_new - water_release_actual

        # Determine if deficit is projected for this summer
        total_deficit = np.sum(demand_deficit)

        if (total_deficit > deficit_threshold):
            self.deficit_status = True
        else:
            self.deficit_status = False

    def get_daily_demand(self, total_monthly_demand: float, year: int, month: int) -> float:
        """
        Dynamically disaggregates demand from monthly to daily
        using the dedicated days-in-month lookup function.
        """
        # Get exact number of days in this month
        days_in_month = self.get_days_in_month(year, month)
        
        # Distribute monthly total evenly over the days of the month
        return total_monthly_demand / days_in_month

    def get_NC_supply(self, year: int, month: int, row: pd.Series) -> tuple:
        """
        Computes North Coast Pipeline supply.
        """
        
        # Extract daily creek inflows from the row
        i_lid = float(row.get('liddel', 0.0))
        i_lag = float(row.get('laguna', 0.0))
        i_maj = float(row.get('majors', 0.0))

        # Extract turbidity flags
        index = int(row.get('t', 0))
        t_nc = self.nc_turb[index]
        t_maj = self.maj_turb[index]
        
        # Determine NC farmer monthly demand using monthly profile and total annual demand
        monthly_fraction = float(self.p_NC_farm.get(month, 0.0)) / 100 # Look up the monthly allocation fraction from profiles
        farmer_monthly_demand = monthly_fraction * self.d_NC_Farm

        # Covert monthly demand to daily demand
        farmer_demand_base = self.get_daily_demand(farmer_monthly_demand, year, month)

        # track base and active farmer demand
        if self.current_action > 0:
            farmer_demand_act = self.nc_ag_curt[self.current_action,1 if year > 2019 else 0] * farmer_demand_base
        else:
            farmer_demand_act = farmer_demand_base

        # water routing logic
        s_lid = min(self.c_lid, i_lid * t_nc)
        s_lag = min(self.c_lag, i_lag * t_nc)
        s_maj = min(self.c_maj, i_maj * t_maj)

        # Apply max flow capacity of NC pipeline
        available_creek_flow = s_lid + s_lag + s_maj
        total_NC_diversion = min(available_creek_flow, self.c_NC)

        # Determine NC supply and unmet farmer demand
        s_NC = max(0.0, total_NC_diversion - farmer_demand_act)
        unmet_farmer_demand = max(0.0, farmer_demand_act - total_NC_diversion)
        
        return s_lid, s_lag, s_maj, s_NC, unmet_farmer_demand, farmer_demand_base - unmet_farmer_demand, farmer_demand_act - unmet_farmer_demand
    
    def get_oakwell_supply(self, month: int, demand_gap) -> float:
        """
        Computes the total daily extraction volume from the Live Oak Wells (Beltz Wells 8, 9, 10).
        Applies monthly profile capacities and tracks the running annual water right balance.
        Accounts for change in demand gap.
        """
        
        # 1. Fetch monthly extraction capacity for this month from the profile dictionary
        c_oakwell_daily = float(self.c_oakwell.get(month, 0.0))
        
        if c_oakwell_daily > 0.0:
            # 2. Assess remaining water right allowance
            remaining_right = max(0.0, self.WR_oakwell_limit - self.WR_oakwell_accum)

            # 3. Determine "today's" supply from the Live Oak Wells
            s_oakwell = min(demand_gap, c_oakwell_daily, remaining_right)
            
            # 4. Accumulate extraction to the water right and adjust demand gap
            self.WR_oakwell_accum += s_oakwell
            demand_gap -= s_oakwell
            
            return s_oakwell, demand_gap
            
        return 0.0, demand_gap

    def get_b12_supply(self, month: int, demand_gap) -> float:
        """
        Computes the daily extraction volume from the Beltz 12 Well.
        Strictly applies the critical dry year restriction, monthly profile capacities, 
        and tracks the running annual water right ledger balance.
        Accounts for change in demand gap.
        """
        
        # 1. Fetch monthly extraction capacity for this month from the profile dictionary
        # and extract only if a critically dry year has been declared
        c_b12_daily = float(self.c_b12.get(month, 0.0)) if self.is_critically_dry_year else 0.0
        
        # 2. Assess remaining permit allowance using the accumulation approach
        remaining_right = max(0.0, self.WR_b12_limit - self.WR_b12_accum)
        
        # 3. determine "today's" supply from Beltz 12 Well
        s_b12 = min(demand_gap, c_b12_daily, remaining_right)
        
        # 4. Accumulate extraction to the water right and adjust demand gap
        self.WR_b12_accum += s_b12
        demand_gap -= s_b12

        return s_b12, demand_gap

    def get_tait_supply(self, row: pd.Series, i_slr_felton: float, month: int, remaining_demand: float) -> float:
        """
        Computes the allowable SLR extraction at the Tait Street Diversion based on i_slr_felton, which 
        is a guess or calculation of the flow downstream of the Felton Diversion in the SLR.
        """

        # 1. Get SLR inflow at Tait Street Diversion (SLR basin between Felton and Tait Diversion)
        i_slr_tait = float(row.get('tait', 0.0))

        # 2. Extract turbidity flags
        index = int(row.get('t', 0))
        t_slr = self.slr_turb[index]

        # 3. Available River Flow after environmental buffer
        avail_river_flow = max(0.0, (i_slr_tait * t_slr) + (i_slr_felton * t_slr) - self.slr_env_buffer)

        # 4. River Diversion capped by available flow, max diversion capacity, or remaining demand
        s_tait_div = min(avail_river_flow, self.c_tait, remaining_demand)
        demand_after_tait_div = remaining_demand - s_tait_div
        
        # 5. Groundwater Well Extraction capped by monthly profile limit
        # Look up Tait Well max extraction from monthly profile dictionary
        c_tait_well_daily = float(self.c_tait_well.get(month, 0.0))
        s_tait_well = min(c_tait_well_daily, demand_after_tait_div)
            
        return s_tait_div, s_tait_well
    
    def get_hydraulic_constraint(self, reservoir_volume: float) -> float:
        """
        Computes a hydraulic constraint factor based on the current reservoir volume.
        The greater the reservoir volume, the harder the pump has to work.
        """

        if reservoir_volume > 1487:
            # equation obtained from original model from UMass team
            hydraulic_factor = -0.000234 * reservoir_volume + 1.1578  
        else:
            hydraulic_factor = 1

        return hydraulic_factor

    def calculate_discrete_pump_flow(self, felton_supply: float) -> float:
        """
        Takes a continuous available water volume and rounds it down to 
        the nearest discrete pump band capacity.
        """
        # If the water available doesn't even hit the lowest pump speed, pump is off
        if felton_supply < self.felton_pump_rates[0]:
            return 0.0
            
        # Filter pump rates that are less than or equal to the available supply
        allowable_rates = [rate for rate in self.felton_pump_rates if rate <= felton_supply]
        
        return max(allowable_rates) if allowable_rates else 0.0

    def route_san_lorenzo_river(self, date_row: pd.Series, row: pd.Series, s_NC: float, city_demand: float) -> tuple:
        """
        Solves the circular dependency between upstream Felton Diversion pumping and downstream Tait Street Diversion 
        using a convergence loop. Updates the persistent Felton extraction water right ledger post-convergence.
        Inputs:
            date_row        contains time-index data
            row             contains flow data
            s_NC            North Coast pipeline supply
            city_demand     City urban demand for the day
        
        Output (all outputs are consistent with mass balance at SLR Felton and SLR Tait nodes):
            actual_felton   Felton Diversion flow to LL reservoir
            s_tait_div      SLR Diversion at Tait 
            s_tait_well     Extraction from Tait Wells
            gap             unmet urban demand after non-Felton and LL reservoir supplies are applied
            i_slr_felton    SLR flow downstream of Felton diversion
        
        non-Felton and LL reservoir supplies = North Coast pipeline, Beltz 12 and Live Oakwells, 
        Tait Street basin inflow, Tait well
        All flows are in MGD, all volumes are in MG
        """

        month = int(date_row.get('month'))
        i_slr_bigtrees = float(row.get('bigtrees', 0.0))

        # Extract turbidity flags
        index = int(date_row.get('t', 0))
        t_slr = self.slr_turb[index]
        
        # Look up dynamic monthly pipeline capacity constraint for Felton Diversion from monthly profiles
        c_felton_daily = float(self.c_felton.get(month, 0.0))
        
        # Convergence parameters
        guess_felton = 0.0      # initial stable guess
        tolerance = 0.01        # relatively relaxed tolerance
        max_iterations = 100    # safety feature to make sure simulation doesn't spin out of control
        iteration_counter = 0
        
        # Placeholders for stable daily variables
        actual_felton = 0.0     # actual SLR extraction at Felton
        s_tait_div = 0.0        # diversion from SLR at Tait
        s_tait_well = 0.0       # extraction from Tait well
        gap = 0.0               # gap after accounting for only NC + Tait diversion + Tait well supplies
        
        # supply "downstream" of Felton diverion 
        #   - includes supply from NC + Tait diversion + Tait well 
        #   - excludes supply from Felton, LL Reservoir, and Beltz 12 Well and Live Oakwells
        s_ds_felton = 0.0 

        # compute total reservoir volume to check drought reserve condition
        v_tot = self.V_newell + self.V_felton + self.V_precip

        # compute unmet demand after accounting for NC supply
        unmet_demand_for_tait = max(0.0, city_demand - s_NC)

        # check if all conditions to divert from Felton are met
        if self.is_felton_pump_on and (self.first_flush) and (t_slr == 1) and (v_tot > self.LL_reserve):
            # Need to determine felton diversion using a recursive process to make sure 
            # we don't violate the SLR flow balance (extraction at felton should influence flow at tait)  
            while True:
                # 1. Flow balance downriver of Felton based on current iteration's guess
                i_slr_felton_guess = max(0.0, i_slr_bigtrees - guess_felton)
                
                # 2. Compute Tait Street diversion using the guessed flow
                s_tait_div, s_tait_well = self.get_tait_supply(row, i_slr_felton_guess, month, unmet_demand_for_tait)
                
                # 3. Sum up total downstream municipal supply and calculate current urban demand gap
                s_ds_felton = min(s_NC + s_tait_div + s_tait_well, self.c_tait_total)   # enforce flow capacity
                gap = max(0.0, city_demand - s_ds_felton)                               # remaining gap after all SW sources (and Tait well) except LL
                
                # 4. Process Felton pump criteria based supply gap assessment logic from base model
                # model checks if system-wide supply is enough to meet demand
                # if there is more than enough water, we can pump water from the river and store it in the LL reservoir
                # if there is not enough water, we can't pump from the river and need to divert directly to the WTP downstream at Tait
                c_oakwell_daily = float(self.c_oakwell.get(month, 0.0))
                c_b12_daily = float(self.c_b12.get(month, 0.0)) if self.is_critically_dry_year else 0.0
                is_system_in_supply_gap = (gap - c_oakwell_daily - c_b12_daily) > 0     # Is there still a gap after accounting for GW sources

                # 5. Process Felton pump criteria
                if (not is_system_in_supply_gap) and (c_felton_daily > 0.0):

                    # Leftover demand that Tait needs from Bigtrees (beyond local Taitside inflow)
                    leftover_tait_demand = max(0.0, unmet_demand_for_tait - float(row.get('tait', 0.0)))

                    # Flow at SLR at Felton available to pump to LL reservoir
                    felton_flow_avail = max(0.0, (i_slr_bigtrees - self.slr_env_buffer) - leftover_tait_demand)

                    # Apply hydraulic constraint and pipeline capacity
                    hyd_const = self.get_hydraulic_constraint(v_tot) # Hydraulic constraint for Felton pump, unitless
                    felton_pump_limit = min(felton_flow_avail, hyd_const * c_felton_daily)
                    
                    # Constrain by available physical storage space in Loch Lomond
                    LL_space = self.LL_max - v_tot
                    felton_supply = min(felton_pump_limit, LL_space)
                    
                    # Snap the continuous volume down to a discrete pump step setting
                    felton_pump_flow = self.calculate_discrete_pump_flow(felton_supply)
                else:
                    felton_pump_flow = 0.0
                    
                # 5. Check remaining annual legal extraction allowances
                remaining_felton_right = max(0.0, self.WR_felton_limit - self.WR_felton_accum)
                actual_felton = min(felton_pump_flow, remaining_felton_right)
                # adjust felton pump in case we are limited by the remaining felton right
                if actual_felton == remaining_felton_right:
                    actual_felton = self.calculate_discrete_pump_flow(remaining_felton_right)
                
                # 6. Evaluate if the iteration guess has stabilized
                if abs(guess_felton - actual_felton) < tolerance:
                    break
                    
                iteration_counter += 1
                if iteration_counter >= max_iterations:
                    print(f"Convergence warning on {int(date_row['year'])}-{int(date_row['month'])}-{int(date_row['day'])}: Loop capped out at {max_iterations} iterations.")
                    break
                    
                # Update the guess vector for the next iterative sweep
                guess_felton = actual_felton
                
        else:
            # felton pump cannot be used so we know the actual felton diversion
            actual_felton = 0.0
            
            # 1. Flow balance downriver of Felton
            i_slr_felton_actual = max(0.0, i_slr_bigtrees - actual_felton)

            # 2. Compute Tait Street diversion
            s_tait_div, s_tait_well = self.get_tait_supply(row, i_slr_felton_actual, month, unmet_demand_for_tait)

            # 3. Sum up total downstream municipal supply and calculate current urban demand gap
            s_ds_felton = min(s_NC + s_tait_div + s_tait_well, self.c_tait_total)
            gap = max(0.0, city_demand - s_ds_felton)

        # --- Post-Convergence Object State Commitment ---
        # Commit the validated daily pumping volume to our permanent ledger exactly once
        self.WR_felton_accum += actual_felton
        
        # Compute exact remaining river discharge leaving Felton boundary limits
        i_slr_felton = i_slr_bigtrees - actual_felton
        
        return actual_felton, s_tait_div, s_tait_well, gap, i_slr_felton
    
    def get_reservoir_surface_area(self, total_volume: float) -> float:
        """
        Interpolates the reservoir surface area based on the current 
        total stored volume using bathymetry data.
        Inputs:
            total_volume in MG
        Outputs:
            surface area in acres 
        """
        # Assumes self.bathymetry is a pandas DataFrame with 'volume' and 'area' columns
        if self.bathymetry is None or self.bathymetry.empty:
            return 0.0
        return float(np.interp(total_volume, self.bathymetry['storage_MG'], self.bathymetry['area_acre']))
    
    def get_LL_env_flow(self, month: int, total_volume: float, i_newell: float) -> float:
        """
        Determines mandatory environmental release requirements from Loch Lomond reservoir
        based on current month, total storage volume, and Newell Creek inflow.
        Converts CFS to MGD.
        """
        # Extract Storage Threshold, Low Flow CFS, and High Flow CFS from input data
        threshold, low_cfs, high_cfs = self.env_flows[month]

        # Deterimine required environmental flow and convert to MGD
        selected_cfs = high_cfs if total_volume >= threshold else low_cfs
        env_flow_base = selected_cfs * self.CFS_to_MGD
        
        # July and August special appropriation rules: stream fully appropriated
        # cannot store any Newell Creek water, all input must be spilled 
        if month in [7, 8]:
            return max(env_flow_base, i_newell)
            
        return env_flow_base

    def execute_reservoir_balance(self, month: int, day: int, i_newell: float, i_precip: float, o_evap: float, 
                                  total_o_env:float, actual_o_env: float, actual_d_slv: float,
                                  V_newell_morning: float, V_felton_morning: float, V_precip_morning: float,
                                  s_felton_div: float, urban_demand_gap: float) -> dict:
        """
        Executes the "evening" bookkeeping pass for the Loch Lomond reservoir. 
        Incorporate "afternoon" pumping (water from Felton Diversion), 
        releases as much as possible to satisfy municipal gap (there is no operating policy!), 
        checks for physical spills, and tracks water rights ledger accumulations.
        """
        # --- A: Inject the afternoon Felton pumping water into the morning volume ---
        V_newell_next = V_newell_morning
        V_felton_next = V_felton_morning + s_felton_div
        V_precip_next = V_precip_morning
        
        # --- B: Allocate Priority-Ordered Releases to satisfy the Urban Gap ---
        V_total_pre_release = V_newell_next + V_felton_next + V_precip_next
        
        # Physical maximum extraction capability from the reservoir today
        # Can only transfer to GHWTP if volume if above drought reserve
        if V_total_pre_release > self.LL_reserve:
            release_max = max(0.0, min(self.c_LL_release, V_total_pre_release - self.LL_min))
            release_target = min(urban_demand_gap, release_max)
        else:
            release_target = 0.0
        
        # 1. First priority release: Felton water bucket
        release_felton = min(release_target, V_felton_next)
        V_felton_next -= release_felton
        release_target -= release_felton
        
        # 2. Second priority release: Newell Creek water bucket (constrained by remaining water rights)
        remaining_release_right = max(0.0, self.WR_release_limit - self.WR_release_accum)
        release_newell = min(release_target, V_newell_next, remaining_release_right)
        V_newell_next -= release_newell
        release_target -= release_newell
        self.WR_release_accum += release_newell  # Increment persistent annual release permit tracker
        
        # 3. Third priority release: Direct Precipitation water bucket
        release_precip = min(release_target, V_precip_next)
        V_precip_next -= release_precip
        release_target -= release_precip
        
        # Final residual deficit is water the city needed but the reservoir couldn't provide
        total_reservoir_release = release_felton + release_newell + release_precip
        unmet_urban_demand = max(0.0, urban_demand_gap - total_reservoir_release)

        # --- C: Meet Leftover Environmental Flow and SLV Demand If Possible ---
        
        # First try to meet environmental spills
        # remaining environmental flow water to be spilled
        remaining_env = total_o_env - actual_o_env # this will be zero most of the time

        # Spill from Felton bucket, based on availablity
        env_spill_felton = min(remaining_env, V_felton_next)
        V_felton_next -= env_spill_felton
        remaining_env -= env_spill_felton

        # Spill from precip bucket, based on availablity
        env_spill_precip = min(remaining_env, V_precip_next)
        V_precip_next -= env_spill_precip
        remaining_env -= env_spill_precip # remaining_env is unmet environmental flow

        # Second try to meet environmental spills
        # remaining environmental flow water to be spilled
        remaining_slv = self.d_slv - actual_d_slv

        # Spill from Felton bucket, based on availablity
        slv_felton = min(remaining_slv, V_felton_next)
        V_felton_next -= slv_felton
        remaining_slv -= slv_felton

        # Spill from precip bucket, based on availablity
        slv_precip = min(remaining_slv, V_precip_next)
        V_precip_next -= slv_precip
        remaining_slv -= slv_precip # remaining_slv is unmet SLV demand
        
        # --- D: Physical Overfill Spill Check ---
        V_total_pre_spill = V_newell_next + V_felton_next + V_precip_next
        ll_spill = max(0.0, V_total_pre_spill - self.LL_max)

        # Track remaining spill obligation
        remaining_spill = ll_spill

        # Spill first from Newell bucket, capped by what is actually inside it
        spill_from_newell = min(remaining_spill, V_newell_next)
        V_newell_next -= spill_from_newell
        remaining_spill -= spill_from_newell

        # Spill from Felton bucket next if there's still excess water spilling over
        spill_from_felton = min(remaining_spill, V_felton_next)
        V_felton_next -= spill_from_felton
        remaining_spill -= spill_from_felton

        # Finally, spill from precipitation bucket if needed
        spill_from_precip = min(remaining_spill, V_precip_next)
        V_precip_next -= spill_from_precip
        
        # --- E: End-of-Day Water Rights Accounting ---
        # Evaluate how much net new Newell water was legally captured to charge against the annual storage right
        total_pre_evap = (self.V_newell + i_newell) + self.V_felton + (self.V_precip + i_precip) # Total system volume benchmark
        evap_newell_basis = 0.0
        if total_pre_evap > 0.0:
            # Estimate the proportional amount of evaporation that hit the Newell bucket
            evap_newell_basis = ((self.V_newell + i_newell) / total_pre_evap) * o_evap
            
        delta_v_newell_basis = max(0.0, i_newell - evap_newell_basis - actual_o_env - actual_d_slv - spill_from_newell)
        remaining_store_right = max(0.0, self.WR_store_limit - self.WR_store_accum)
        excess_newell_storage = max(0.0, delta_v_newell_basis - remaining_store_right)
        
        # If we exceeded our legal right to store this water, it is forced to spill paper-wise
        # Ensure paper rights corrections can never drag the physical bucket below zero
        actual_paper_spill = min(excess_newell_storage, V_newell_next)
        ll_spill += actual_paper_spill
        V_newell_next -= actual_paper_spill
        self.WR_store_accum += max(0.0, delta_v_newell_basis - actual_paper_spill)
        
        # --- F. Commit Finalized Values back to persistent Class Memory variables ---
        self.V_newell = V_newell_next
        self.V_felton = V_felton_next
        self.V_precip = V_precip_next
        
        # --- G: End-of-Year Accounting (September 1st Pool Consolidation) ---
        if month == 9 and day == 1:
            self.V_newell = self.V_newell + self.V_felton + self.V_precip
            self.V_felton = 0.0
            self.V_precip = 0.0
            
        return total_reservoir_release, ll_spill, unmet_urban_demand, remaining_env, remaining_slv

    def compute_demand_revenue(self, month: int, year: int, demand_array: np.ndarray, housing_units: np.ndarray, farmer_demand: float) -> float:
        """
        Compute revenue from variable portion of water use for each demand class.
        Inputs:
            month: month integer
            year: year integer
            demand_array: 9x1 vector of daily demands by class: 
                [single-family residential, multi-family residential, business, UCSC, industrial, municipal, irrigation, golf irrigation, water losses & other]
            housing units: 2x1 vector of number of single- and multi- family housing units
            farmer_demand: met daily north coast agriculture demand
        output:
            curt_cost: total monthly curtailment cost in 2025 USD 
        """

        # A: Residential Demand Revenue in 2025 MUSD

        # A1. Compute residential water use in each tier based on average household-level water use
        res_use_daily = self.MG_to_CCF * demand_array[0:2] / housing_units                  # total average household-level water use, CCF per day
        res_use_monthly = float(self.get_days_in_month(year, month)) * res_use_daily               # total average household-level water use, CCF per month
        res_tier_use = np.zeros((len(self.res_bounds),len(res_use_daily)))                        # average household-level water use in each tier, CCF per month
        use_accum = np.array([0.0,0.0])
        for i in range(res_tier_use.shape[0] - 1 , -1, -1):
            res_tier_use[i] = np.maximum(0.0, res_use_monthly - use_accum - self.res_bounds[i])
            use_accum += res_tier_use[i]
        
        # A2. Multiply water use in each tier by respective rate and scale based on number of housing units and convert monthly to daily cost
        res_cost = sum(np.dot(self.res_rates, res_tier_use) * housing_units) / float(self.get_days_in_month(year, month)) / 10**6

        # B: Commercial Demand Revenue (business, industrial, municipal, golf irrigation) in 2025 MUSD
        com_use = sum(self.MG_to_CCF * demand_array[[2,4,5,7]])
        com_cost = self.com_rate * com_use / 10**6       

        # C: UC Santa Cruz Demand Revenue in 2025 MUSD
        ucsc_use = self.MG_to_CCF * demand_array[3]
        ucsc_cost = self.ucsc_rate * ucsc_use / 10**6

        # D: Irrigation Demand Revenue in 2025 MUSD
        irr_use = self.MG_to_CCF * demand_array[6]
        irr_cost = self.irr_rate * irr_use / 10**6

        # E: North Coast Agriculture Demand Revenue in 2025 MUSD
        nc_ag_use = self.MG_to_CCF * farmer_demand
        nc_ag_cost = self.nc_ag_rate * nc_ag_use / 10**6

        return res_cost + com_cost + ucsc_cost + irr_cost + nc_ag_cost
    
    def run_simulation(self, policy_parameters: list[float], results: str ="objective", alpha: float = 1.0):
        """
        Prepares data frameworks and orchestrates the daily multi-year water systems balance simulation loop.
        
        'policy_parameters' input represents the curtailment policy parameters in the form:
            [K1, K2, K3, K4, K5] where K1...K5: reservoir storage threhold used to update curtailment action level 
        
        'results' input controls level of detail of results the simulation returns 
            "operations"    returns the operations-relevant results (supply sources, flow routing, reservoir storage, etc.).
            "demand"        returns demand-relevant results (i.e., effective baseline and active demand, curtailment actions, etc.)
            "objective"     returns performance objective value (float)
        By default, it is set to "objective"

        Output:

        pandas dataframe: systems model simulation results dataframe (results = "operations" or "demand")
        numpy float: objective function = total squared wataer shortage deficit + curt_weight * (total curtailed demand + total hardenended demand)
        
        Notes:
        Maintains proportional evaporation and priority-ordered municipal releases.
        Keeps track of three different reservoir volumes:
            1. Newell Creek water
            2. Felton Diversion Water
            3. Direct Precipitation Water
        
        Order of priority when releasing water to GHWTP:
            1. Felton water
            2. Newell water
            3. precipitation water
        
        It is assumed that only Newell water will be used for the following releases:
            1. Release to meet San Lorenzo Valley daily demand
            2. Minimum environmental flow releases
            3. Reservoir spill releases
        
        Other assumptions
            1. Reservoir outflows due to evaporation are proportionally removed from all three sources 
            2. If there is not enough Newell Creek water to satisfy environmental flows AND SLV demand,
               environmental flows take priority, then SLV demand. 
            3. Tait Well used to meet demand gap (by default), then if demand gap still exists 
               (after NC and Tait supplies): Live Oakwells are extracted first, then Beltz 12 Well.
        """

        # Initialize state variables
        self.initialize_state_values()
        
        # Determine number of days/timesteps
        num_days = len(self.date)

        # get critically dry status lookup dictionary
        crit_dry_dict = self.get_critically_dry()

        # update daily turbidity flag vectors
        self.get_turbidity()

        if results == 'operations':
        # Pre-allocate output arrays to store results
        #   Using pre-allocated numpy arrays completely eliminates inner-loop memory bottlenecks
            outputs = {
                "s_lid": np.zeros(num_days),
                "s_lag": np.zeros(num_days),
                "s_maj": np.zeros(num_days),
                "s_NC": np.zeros(num_days),
                "i_slr_felton": np.zeros(num_days),
                "s_tait_total": np.zeros(num_days),
                "s_tait_div": np.zeros(num_days),
                "s_tait_well": np.zeros(num_days),
                "felton_div": np.zeros(num_days),
                "s_oakwell": np.zeros(num_days),
                "s_b12": np.zeros(num_days),
                "V_newell": np.zeros(num_days),
                "V_felton": np.zeros(num_days),
                "V_precip": np.zeros(num_days),
                "V_total": np.zeros(num_days),
                "LL_to_WTP": np.zeros(num_days),
                "LL_evap_loss": np.zeros(num_days),
                "LL_env_spill": np.zeros(num_days),
                "LL_other_spill": np.zeros(num_days),
                "unmet_urban_demand": np.zeros(num_days),
                "unmet_farmer_demand": np.zeros(num_days),
                "unmet_env_flow": np.zeros(num_days),
                "unmet_slv_demand": np.zeros(num_days),
                "mass_balance_check": np.zeros(num_days),
            }
        elif results == "demand":
            outputs = {
                "reservoir_vol_MG": np.zeros(num_days),
                "drought_indicator": np.zeros(num_days),
                "LL_to_WTP_MGD": np.zeros(num_days),
                "deficit_status": np.zeros(num_days),
                "drought_status": np.zeros(num_days),
                "curtailment_action": np.zeros(num_days),
                "effective_curtailment_rate": np.zeros(num_days),
                "eff_base_factor": np.zeros(num_days),
                "months_in_curtailment": np.zeros(num_days),
                "consecutive_recovery_months": np.zeros(num_days),
                "base_demand_MGD": np.zeros(num_days),
                "eff_base_demand_MGD": np.zeros(num_days),
                "active_demand_MGD": np.zeros(num_days),
                "unmet_urban_demand": np.zeros(num_days),
                "base_revenue": np.zeros(num_days),
                "curtail_revenue": np.zeros(num_days),
                "curtailment_cost": np.zeros(num_days),
                "curtailment_check": np.zeros(num_days),
            }
        elif results == "forecast":
            outputs = {
                "bt_accum_flow": np.zeros(num_days),
                "hydro_type": np.zeros(num_days),
                "deficit_status": np.zeros(num_days),
            }
        else:
            unmet_demand = np.zeros(num_days)   # tracks daily unmet urban demand
            base_demand = np.zeros(num_days)    # tracks base daily demand
            eff_demand = np.zeros(num_days)     # tracks effective daily demand
            act_demand = np.zeros(num_days)     # tracks active daily demand
            curt_cost = np.zeros(num_days)      # tracks daily curtailment cost
        
        # Run Water Balance Simulation
        #   We process daily timesteps sequentially to respect historical continuity 
        #   and allow state variables to pass cleanly from day t to day t+1.
        # for t in tqdm(range(num_days), desc="Day", ncols=100, colour="green", mininterval=1, maxinterval=5):
        for t in range(num_days):

            # =========================================================================
            # 1. "MORNING" RESERVOIR CALCULATIONS (WEATHER, ENVIRONMENT FLOWS, SLV)
            # =========================================================================
            row = self.flow.iloc[t]
            date_row = self.date.iloc[t]
            year = int(date_row.get('year'))
            month = int(date_row.get('month'))
            day = int(date_row.get('day'))

            # A. Update seasonal/anniversary flags
            self.check_and_reset_water_rights(month, day)
            self.update_felton_pump_status(month, day)
            self.check_first_flush(month, day, float(row.get('bigtrees', 0.0)))
            self.check_critically_dry(year, month, day, crit_dry_dict)

            # B. Update Hydrologic Condition Tracker at the monthly timestep
            if day == 1:
                if t == 0:
                    # start of simulation assumes previous month was a normal month
                    pass
                else:
                    previous_month = month - 1 if month > 1 else 12
                    block, hydro_type = self.get_hydro_block(previous_month, self.bt_nat_accum)
                    self.hydro_block = block
                    self.hydro_month_type = hydro_type
            
            # C. Reservoir Physical Dynamics (Using yesterday's closing storage)
            v_total_start = self.V_newell + self.V_felton + self.V_precip # total volume in MG
            area_res = self.get_reservoir_surface_area(v_total_start) # surface area in acres

            # D. Newell Creek Inflow, Direct Precipitation, and Evaporation 
            i_newell = float(row.get('newell', 0.0))
            precip_rate = float(self.weather.iloc[t].get('precip_mm', 0.0)) # precipitation in mm/day
            i_precip = (precip_rate * (1 / self.ft_to_mm)) * area_res * (self.AF_to_MG) # direct precipitaiton inflow in MGD
            evap_rate = float(self.weather.iloc[t].get('evap_mm', 0.0)) # evaporation in mm/day
            o_evap = (evap_rate * (1 / self.ft_to_mm)) * area_res * (self.AF_to_MG) # reservoir evaporation in MGD

            # E. Determine minimum environmental flow requirements
            o_env = self.get_LL_env_flow(month, v_total_start, i_newell)

            # F. Compute available space in reservoir
            # Proportional evaporation splitting
            total_V_pre_evap = (self.V_newell + i_newell) + (self.V_felton) + (self.V_precip + i_precip)
            evap_newell = ((self.V_newell + i_newell) / total_V_pre_evap) * o_evap if total_V_pre_evap > 0 else 0.0
            evap_felton = ((self.V_felton) / total_V_pre_evap) * o_evap if total_V_pre_evap > 0 else 0.0
            evap_precip = ((self.V_precip + i_precip) / total_V_pre_evap) * o_evap if total_V_pre_evap > 0 else 0.0

            # Dynamic outflow capping of Newell Creek water
            # Track what is physically available in the Newell bucket after natural inflows and evaporation
            v_newell_avail = max(0.0, self.V_newell + i_newell - evap_newell)
            
            # Environmental flows have first priority on Newell water
            actual_o_env = min(o_env, v_newell_avail)
            v_newell_avail -= actual_o_env
            
            # San Lorenzo Valley demand has second priority on Newell water
            actual_d_slv = min(self.d_slv, v_newell_avail)
            v_newell_avail -= actual_d_slv

            # Establish safe, physically guaranteed morning volumes
            V_newell_morning = v_newell_avail
            V_felton_morning = max(0.0, self.V_felton - evap_felton)
            V_precip_morning = max(0.0, self.V_precip + i_precip - evap_precip)

            # =========================================================================
            # 2. PERFORM DEFICIT FORECAST AND APPLY CURTAILMENT POLICY
            # =========================================================================
            
            # A. Perform Deficit Forecast at the end of April/beginning of May
            if (month == 5) and (day == 1):
                self.deficit_forecast(
                    effective_annual_demand=self.demand_eff_base[self.month_to_idx[(year, month)]] / (self.p_demand[month] / 100),
                    LL_vol= self.V_newell + self.V_felton + self.V_precip,
                    WR_LL_store=max(0.0, self.WR_store_limit - self.WR_store_accum),
                    WR_LL_release=max(0.0, self.WR_release_limit - self.WR_release_accum),
                    WR_b12=max(0.0, self.WR_b12_limit - self.WR_b12_accum),
                    WR_oakwell=max(0.0, self.WR_oakwell_limit - self.WR_oakwell_accum),
                )
            
            # A. Apply curtailment policy at the monthly timestep
            if day == 1:
                current_month_idx = self.month_to_idx[(year, month)]

                # get demand fraction based on demand input data type
                if not isinstance(self.demand_input, pd.DataFrame):
                    # use demand fractions
                    demand_fraction = self.demand_class_frac
                else:
                    # read actual disagregated demand data from input
                    demand_class_vals = self.demand_input.iloc[current_month_idx][["sf_MG","mf_MG","bus_MG","ucsc_MG","ind_MG","mun_MG","irr_MG","golf_MG","loss_MG","demand_MG"]].values
                    demand_fraction = demand_class_vals[0:-1] / demand_class_vals[-1]

                self.update_monthly_curtailment_policy(policy_params=policy_parameters, month=month, year=year,
                                                       drought_indicator=self.drought_indicator[current_month_idx],
                                                       reservoir_storage=self.V_newell + self.V_felton + self.V_precip,
                                                       demand_frac=demand_fraction)
                self.demand_eff_base[current_month_idx] = self.eff_base_factor * self.demand_base[current_month_idx]
                self.demand_active[current_month_idx] = (1 - self.current_curtailment) * self.demand_eff_base[current_month_idx]
            
            # B. Get total urban demand for today (Disaggregating monthly baseline to daily)
            d_urban_daily = self.get_daily_demand(self.demand_active[current_month_idx], year, month)
            d_urban_daily_base = self.get_daily_demand(self.demand_base[current_month_idx], year, month)
            d_urban_daily_eff_base = self.get_daily_demand(self.demand_eff_base[current_month_idx], year, month)

            # =========================================================================
            # 3. AFTERNOON ROUTING: FELTON & TAIT DIV MASS BALANCE CONVERGENCE + GW 
            # =========================================================================

            # A. Gather North Coast Pipeline surface supplies
            s_lid, s_lag, s_maj, s_NC, unmet_farm, met_farm_base, met_farm_act = self.get_NC_supply(year, month, row)
            
            # B. Settle the recursive dependency between upstream Felton Diverion and downstream Tait Street Diversion
            slr_routing = self.route_san_lorenzo_river(date_row, row, s_NC, d_urban_daily)
            s_felton_div, s_tait_div, s_tait_well, gap1, i_slr_felton = slr_routing

            # C.  Beltz 12 Well and Live Oak Wells groundwater supplies
            # Assume we extract from Live Oakwells first, then Beltz 12 Well 
            s_oakwell, gap2 = self.get_oakwell_supply(month, gap1)
            s_b12, urban_demand_gap = self.get_b12_supply(month, gap2)

            # =========================================================================
            # 4. "EVENING" BOOKKEEPING: RESERVOIR MASS BALANCE & WATER RIGHTS
            # =========================================================================
            
            # A. Execute reservoir mass balance and water rights updates
            reservoir_summary = self.execute_reservoir_balance(month, day, i_newell, i_precip, o_evap,
                                                               o_env, actual_o_env, actual_d_slv,
                                                               V_newell_morning, V_felton_morning, V_precip_morning,
                                                               s_felton_div, urban_demand_gap)
            total_reservoir_release, ll_spill, unmet_urban_demand, remaining_env, remaining_slv = reservoir_summary
            
            # B. Compute Mass Balance Check change in volume = delta V = sum of inputs - sum of outputs
            change_in_volume = (self.V_newell + self.V_felton + self.V_precip) - v_total_start
            delta_V = (i_newell + i_precip + s_felton_div) - (total_reservoir_release + o_evap + (o_env - remaining_env) + (self.d_slv - remaining_slv) + ll_spill)

            # C. Update cumulative flow tracker
            self.bt_nat_accum += float(row.get('bigtrees_nat', 0.0))

            # =========================================================================
            # 5. "NIGHT" COST SHEET: REVENUE LOSS DUE TO CURTAILMENT
            # =========================================================================
            
            # Only execute if curtailment order in effect
            if self.current_action > 0:
                # A. Get disaggregated daily demand (base and active)
                demand_array_base = demand_fraction * d_urban_daily_base

                # Note: Below is NOT equivalent to demand_fraction * d_urban_daily because this implicitly assumes 
                # curtailment is distributed evenly across all demand classes, which it is not
                demand_array_active = self.curt_matrix[self.current_action,:,1 if year > 2019 else 0] * (demand_fraction * d_urban_daily_eff_base)

                # B. Compute revenue from un-curtailed demand
                revenue_base = self.compute_demand_revenue(month, year, demand_array_base, np.array([self.sf_units[current_month_idx],self.mf_units[current_month_idx]]), met_farm_base)

                # C. Compute revenue from curtailed demand
                revenue_act = self.compute_demand_revenue(month, year, demand_array_active, np.array([self.sf_units[current_month_idx],self.mf_units[current_month_idx]]), met_farm_act)

                # D. Compute curtailment cost as revenue loss to the utility
                curtailment_cost = revenue_base - revenue_act
            else:
                # E. No curtailment
                curtailment_cost = 0.0

            if results == "operations":
                # Save results to pre-allocated output arrays
                outputs["s_lid"][t] = s_lid
                outputs["s_lag"][t] = s_lag
                outputs["s_maj"][t] = s_maj
                outputs["s_NC"][t] = s_NC
                outputs["i_slr_felton"][t] = i_slr_felton
                outputs["s_tait_total"][t] = s_tait_div + s_tait_well
                outputs["s_tait_div"][t] = s_tait_div
                outputs["s_tait_well"][t] = s_tait_well
                outputs["felton_div"][t] = s_felton_div
                outputs["s_oakwell"][t] = s_oakwell
                outputs["s_b12"][t] = s_b12
                outputs["V_newell"][t] = self.V_newell
                outputs["V_felton"][t] = self.V_felton
                outputs["V_precip"][t] = self.V_precip
                outputs["V_total"][t] = self.V_newell + self.V_felton + self.V_precip
                outputs["LL_to_WTP"][t] = total_reservoir_release
                outputs["LL_evap_loss"][t] = o_evap
                outputs["LL_env_spill"][t] = o_env - remaining_env
                outputs["LL_other_spill"][t] = ll_spill
                outputs["unmet_urban_demand"][t] = unmet_urban_demand
                outputs["unmet_farmer_demand"][t] = unmet_farm
                outputs["unmet_env_flow"][t] = remaining_env
                outputs["unmet_slv_demand"][t] = remaining_slv
                outputs["mass_balance_check"][t] = change_in_volume - delta_V
            elif results=="demand":
                outputs["reservoir_vol_MG"][t] = self.V_newell + self.V_felton + self.V_precip
                outputs["drought_indicator"][t] = self.drought_indicator[current_month_idx]
                outputs["LL_to_WTP_MGD"][t] = total_reservoir_release
                outputs["deficit_status"][t] = 1 if self.deficit_status else 0
                outputs["drought_status"][t] = 1 if self.drought_state else 0
                outputs["curtailment_action"][t] = self.current_action
                outputs["effective_curtailment_rate"][t] = self.current_curtailment
                outputs["eff_base_factor"][t] = self.eff_base_factor
                outputs["months_in_curtailment"][t] = self.months_in_curtailment
                outputs["consecutive_recovery_months"][t] = self.consecutive_recovery_months
                outputs["base_demand_MGD"][t] = self.get_daily_demand(self.demand_base[current_month_idx], year, month)
                outputs["eff_base_demand_MGD"][t] = self.get_daily_demand(self.demand_eff_base[current_month_idx], year, month)
                outputs["active_demand_MGD"][t] = d_urban_daily
                outputs["unmet_urban_demand"][t] = unmet_urban_demand
                outputs["curtailment_cost"][t] = curtailment_cost
            elif results == "forecast":
                outputs["bt_accum_flow"][t] = self.bt_nat_accum
                outputs["hydro_type"][t] = self.hydro_block
                outputs["deficit_status"][t] = 1 if self.deficit_status else 0
            else:
                unmet_demand[t] = unmet_urban_demand
                base_demand[t] = d_urban_daily_base
                eff_demand[t] = d_urban_daily_eff_base
                act_demand[t] = d_urban_daily
                curt_cost[t] = curtailment_cost
               
        # =========================================================================
        # 5. POST-SIMULATION CONSOLIDATION & RETURN
        # =========================================================================
        
        # output is operations data - pandas dataframe
        if results != "objective":
            # Convert the tracking dictionary of numpy arrays into a clean Pandas DataFrame
            # reuse the original flow time-series index to preserve date context (year, month, day)
            simulation_results_df = pd.DataFrame(outputs, index=self.date.index)
            
            # Attach calendar date context columns from the input data for easy plotting
            simulation_results_df['year'] = self.date.year.values
            simulation_results_df['month'] = self.date.month.values
            simulation_results_df['day'] = self.date.day.values

            return simulation_results_df
        
        # output is performance metric
        else:
            # deficit cost
            total_square_deficit = np.sum(np.power(unmet_demand,2))
            deficit_cost = alpha*total_square_deficit

            # curtailment cost
            curtail_cost = np.sum(curt_cost)

            return (deficit_cost,curtail_cost)
