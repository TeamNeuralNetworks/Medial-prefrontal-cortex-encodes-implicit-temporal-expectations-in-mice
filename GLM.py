import pandas as pd
import numpy as np
import statsmodels.api as sm
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import KFold
from sklearn.metrics import r2_score
import matplotlib.pyplot as plt
from scipy.ndimage import gaussian_filter1d
from sklearn.linear_model import Ridge, Lasso, BayesianRidge
# -----------------------------
# 1. Load data
# -----------------------------
delay = 'Fixed Delay'
data_set_mode = 'P0_first'
pre_reward_duration = 'all'
bin_size = 0.05

lag = 0 #in bins not in s, negativ value meaning past neuronal activity predict current metric
metric = "wheel"

smoothing = 4

# df = pd.read_excel(rf'D:/PaperFede/processed_data/GLM/bin_size_{bin_size}/{data_set_mode}/{delay}/{pre_reward_duration}/data/spike_all_mice_GLM.xlsx')

df = pd.read_excel(rf'D:/PaperFede/processed_data/GLM/bin_size_{bin_size}/{data_set_mode}/{delay}/{pre_reward_duration}/data/individual_mice/mouse_174_GLM.xlsx')

if lag < 0:
    time_point_to_remove = sorted(df['times'].dropna().unique())[lag:]
    df[metric] = df[metric].tolist()[abs(lag):] + time_point_to_remove
    df = df[~df['times'].isin(time_point_to_remove)]

if lag > 0:
    df[metric] = [np.nan]*lag + df[metric].tolist()[:lag]
    time_point_to_remove = sorted(df['times'].unique())[:lag]
    df = df[~df['times'].isin(time_point_to_remove)]
    
# df = df[(df['times'] > 0.5) & (df['times'] < 4)]

# Optional: drop columns with NaNs
df = df.dropna(axis=1)


# -----------------------------
# 2. Identify predictors and response
# -----------------------------
# Response: continuous time

if smoothing != 0 and metric != 'times':
    df[metric] = df.groupby('trial_nb')[metric].transform(
        lambda x: gaussian_filter1d(x, sigma=smoothing, axis=0)
    )

y = df[metric]

# Neural predictors (spikes)
unit_cols = [c for c in df.columns if c.startswith("unit_")]
# unit_cols = np.random.choice(unit_cols, size=40, replace=False)

if smoothing != 0:
    df[unit_cols] = df.groupby('trial_nb')[unit_cols].transform(
        lambda x: gaussian_filter1d(x, sigma=smoothing, axis=0)
    )

x = df[unit_cols]

# # Standardize predictors
# scaler = StandardScaler()
# X = pd.DataFrame(
#     scaler.fit_transform(X),
#     columns=unit_cols,
#     index=df.index
# )

# Add intercept
# X = sm.add_constant(X)

x_values = x.values
y_values = y.values

# -----------------------------
# 3. Trial-based cross-validated GLM
# -----------------------------
unique_trials = df['trial_nb'].unique()  # get all trial numbers
kf = KFold(n_splits=5, shuffle=True)  # split trials, not rows

r2_train_scores = []
r2_test_scores = []
y_pred_all = np.zeros_like(y.values)
alpha = 0.01 # ridge strength

for train_trials_idx, test_trials_idx in kf.split(unique_trials):
    train_trials = unique_trials[train_trials_idx]
    test_trials = unique_trials[test_trials_idx]
    
    train_mask = df['trial_nb'].isin(train_trials).values
    test_mask  = df['trial_nb'].isin(test_trials).values
    
    x_train, x_test = x_values[train_mask], x_values[test_mask]
    y_train, y_test = y_values[train_mask], y_values[test_mask]
        
    scaler = StandardScaler()
    x_train_scaled = scaler.fit_transform(x_train)
    x_test_scaled  = scaler.transform(x_test)
    
    # model = BayesianRidge()
    model = Ridge(alpha=alpha)
    # model = Lasso(alpha=alpha)
    
    model.fit(x_train, y_train)
    
    # coef = model.coef_
    # neuron_names = unit_cols  # if X_train is a DataFrame
    # coef_series = pd.Series(model.coef_, index=neuron_names)
    # coef_series.abs().sort_values(ascending=False)
    # coef_series.sort_values(ascending=False)
    # plt.figure()
    # coef_series.sort_values().plot(kind='barh', figsize=(8, 6))
    # plt.xlabel('Ridge coefficient')
    # plt.ylabel('Neuron')
    # plt.title('Neuron contributions to predicted time')
    # plt.show()

    y_pred_train = model.predict(x_train)
    y_pred_test  = model.predict(x_test)
    
    y_pred_all[test_mask] = y_pred_test
    
    r2_train_scores.append(r2_score(y_train, y_pred_train))
    r2_test_scores.append(r2_score(y_test, y_pred_test))

print(f"Cross-validated R²: train_mean={np.mean(r2_train_scores):.3f}, train_std={np.std(r2_train_scores):.3f}, "
      f"test_mean={np.mean(r2_test_scores):.3f}, test_std={np.std(r2_test_scores):.3f}")
# -----------------------------
# 4. Predicted vs Actual plot
# -----------------------------
plt.figure(figsize=(6, 6))
plt.scatter(y.values, y_pred_all, alpha=0.5)
plt.plot([y.min(), y.max()], [y.min(), y.max()], 'r--', linewidth=2)
plt.xlabel("Actual time (s)")
plt.ylabel("Predicted time (s)")
plt.title("Predicted vs Actual Time (Continuous GLM)")
plt.show()

# -----------------------------
# 5. Mean predicted vs actual per time bin
# -----------------------------
time_points = np.unique(df["times"])
y_pred_mean = [np.mean(y_pred_all[df["times"]==t]) for t in time_points]
y_actual_mean = [np.mean(y[df["times"]==t]) for t in time_points]

plt.figure(figsize=(8, 3))
plt.plot(time_points, y_pred_mean, label="Predicted time", linewidth=2)
plt.plot(time_points, y_actual_mean, color='r', label="Actual time", linewidth=2)
plt.xlabel("Time (s)")
plt.ylabel("Signal")
plt.title("Mean predicted vs actual time across all trials")
plt.legend()
plt.show()
