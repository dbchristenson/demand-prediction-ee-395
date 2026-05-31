import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.linear_model import LinearRegression, Lasso
from sklearn.preprocessing import PolynomialFeatures
from sklearn.pipeline import make_pipeline
from sklearn.metrics import mean_squared_error, r2_score

sns.set_style("whitegrid")

# --- Load data (one value per line) ---
demand = pd.read_csv('q5_demand.txt', header=None, names=['Demand'])
temp = pd.read_csv('q5_high_temperature.txt', header=None, names=['Temperature'])
df = pd.concat([demand, temp], axis=1)

# --- Train / test split (matches notebook) ---
train_df = df.sample(frac=0.8, random_state=42)
test_df = df.drop(train_df.index)
X = train_df.Temperature.values.reshape(-1, 1)
y = train_df.Demand.values

# --- Models per problem 4: (1) linear, (2) poly d=5, (3) poly d=5 + L1 (lambda=1e-5) ---
D = 5
lr = LinearRegression().fit(X, y)
poly = make_pipeline(PolynomialFeatures(D), LinearRegression()).fit(X, y)
lasso = make_pipeline(PolynomialFeatures(D), Lasso(alpha=1e-5, max_iter=100000)).fit(X, y)

models = {'Linear': lr, f'Polynomial (d={D})': poly, f'Lasso (d={D}, $\\lambda$=1e-5)': lasso}

# --- Evenly spaced input grid for smooth prediction curves ---
xs = np.linspace(df.Temperature.min(), df.Temperature.max(), 400).reshape(-1, 1)

# --- Overlay plot: all predictions over the input data ---
plt.figure(figsize=(8, 5.5))
plt.scatter(df.Temperature, df.Demand, s=14, color='0.6', alpha=0.6, label='Data')
colors = {'Linear': 'tab:blue', f'Polynomial (d={D})': 'tab:green', f'Lasso (d={D}, $\\lambda$=1e-5)': 'tab:red'}
styles = {'Linear': '-', f'Polynomial (d={D})': '--', f'Lasso (d={D}, $\\lambda$=1e-5)': ':'}
for name, m in models.items():
    plt.plot(xs, m.predict(xs), color=colors[name], linestyle=styles[name], lw=2.2, label=name)
plt.xlabel('High Temperature')
plt.ylabel('Peak Demand')
plt.title('Peak Demand vs. High Temperature — Regression Fits')
plt.legend()
plt.tight_layout()
plt.savefig('q4_overlay.png', dpi=160)
plt.close()

# --- Individual fits panel ---
fig, axes = plt.subplots(1, 3, figsize=(15, 4.5), sharey=True)
for ax, (name, m) in zip(axes, models.items()):
    ax.scatter(df.Temperature, df.Demand, s=12, color='0.6', alpha=0.6)
    ax.plot(xs, m.predict(xs), color=colors[name], lw=2.4)
    ax.set_title(name)
    ax.set_xlabel('High Temperature')
axes[0].set_ylabel('Peak Demand')
plt.tight_layout()
plt.savefig('q4_individual.png', dpi=160)
plt.close()

# --- Test-set metrics ---
Xte = test_df.Temperature.values.reshape(-1, 1)
yte = test_df.Demand.values
rows = []
for name, m in models.items():
    yp = m.predict(Xte)
    rows.append({'Model': name.replace('$\\lambda$', 'lambda'),
                 'MSE': mean_squared_error(yte, yp),
                 'RMSE': np.sqrt(mean_squared_error(yte, yp)),
                 'R2': r2_score(yte, yp)})
res = pd.DataFrame(rows).set_index('Model').round(4)
print(res)
res.to_csv('q4_metrics.csv')
