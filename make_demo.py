import numpy as np, pandas as pd, os
os.makedirs("demo", exist_ok=True)
rng = np.random.default_rng(7)
T = 4000; t = np.arange(T)
s1 = 0.5*np.sin(2*np.pi*t/50) + 0.01*t/T + rng.normal(0,0.1,T)
s2 = 0.3*np.sin(2*np.pi*t/23) + 0.2*np.cos(2*np.pi*t/100) + rng.normal(0,0.12,T)
s3 = 0.1*np.sin(2*np.pi*t/10) + 0.15*np.sin(2*np.pi*t/200) + rng.normal(0,0.08,T)
pd.DataFrame({"sensor_1": s1, "sensor_2": s2, "sensor_3": s3}).to_csv("demo/demo_signals.csv", index=False)
print("Wrote demo/demo_signals.csv")
