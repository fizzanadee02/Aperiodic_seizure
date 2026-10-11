import numpy as np
from scipy.signal import welch


def _sigmoid(v, e0=2.5, v0=6.0, r=0.56):
    return 2 * e0 / (1 + np.exp(r * (v0 - v)))


def simulate(A=3.25, B=22.0, C=135.0, p_mean=220.0, p_sd=5.0,
             a=100.0, b=50.0, T=20.0, dt=1e-4, fs_out=500,
             burn=2.0, seed=0):
    rng = np.random.default_rng(seed)
    C1, C2, C3, C4 = C, 0.8 * C, 0.25 * C, 0.25 * C
    n_steps = int((T + burn) / dt)
    step_out = int(round(1 / (fs_out * dt)))
    x = np.zeros(6)
    out = []
    sqdt = np.sqrt(dt)
    noise = rng.standard_normal(n_steps)
    for i in range(n_steps):
        y0, y1, y2, d0, d1, d2 = x
        dx = np.empty(6)
        dx[0], dx[1], dx[2] = d0, d1, d2
        dx[3] = A * a * _sigmoid(y1 - y2) - 2 * a * d0 - a * a * y0
        dx[4] = A * a * (p_mean + C2 * _sigmoid(C1 * y0)) - 2 * a * d1 - a * a * y1
        dx[5] = B * b * C4 * _sigmoid(C3 * y0) - 2 * b * d2 - b * b * y2
        x = x + dx * dt
        x[4] += A * a * p_sd * sqdt * noise[i]
        if i % step_out == 0:
            out.append(x[1] - x[2])
    eeg = np.asarray(out)
    return eeg[int(burn * fs_out):], fs_out


def psd(eeg, fs, nperseg=None):
    nperseg = nperseg or int(4 * fs)
    f, p = welch(eeg - eeg.mean(), fs=fs, nperseg=nperseg)
    return f, p


if __name__ == "__main__":
    eeg, fs = simulate(T=10)
    f, p = psd(eeg, fs)
    m = (f > 2) & (f < 40)
    peak = f[m][np.argmax(p[m])]
    print(f"samples={len(eeg)}, fs={fs}, peak freq={peak:.1f} Hz")