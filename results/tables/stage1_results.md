# Stage 1 — Out-of-Sample Covariance Forecasting Results (Test Split)

| Model | QLIKE ↓ | Frob (Cov) ↓ | Frob (Corr) ↓ | Top-10% Vol QLIKE ↓ | Top-10% Corr-Jump Frob ↓ | Realized GMV Vol ↓ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| Rolling RCov (W=6) | 45.8038 | 0.008828 | 1.1333 | 418.6688 | 1.8148 | 0.008253 |
| EWMA (λ=0.80) | 41.2272 | 0.008743 | 1.1259 | 374.4324 | 1.7982 | 0.008097 |
| Ledoit-Wolf (W=60) | 37.9445 | 0.005256 | 1.6139 | 322.1334 | 1.8881 | 0.008963 |
| DCC-GARCH(1,1) | 26.3402 | 0.005476 | 1.2775 | 213.0933 | 1.7400 | 0.008887 |
| SPD-CrossAttn (Ours) | 24.2792 | 0.007720 | 1.1184 | 206.7251 | 1.7809 | 0.008146 |
