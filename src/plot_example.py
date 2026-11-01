import matplotlib.pyplot as plt
from jansen_rit import simulate, psd

settings = [("Baseline (A=3.25, B=22)", 3.25, 22.0),
            ("Low inhibition (A=3.25, B=15)", 3.25, 15.0),
            ("High inhibition (A=3.25, B=30)", 3.25, 30.0)]

fig, axes = plt.subplots(2, 3, figsize=(14, 6))
for col, (title, A, B) in enumerate(settings):
    eeg, fs = simulate(A=A, B=B, T=12, seed=1)
    f, p = psd(eeg, fs)
    t = [i / fs for i in range(len(eeg))]
    axes[0, col].plot(t[:1000], eeg[:1000], lw=0.8)
    axes[0, col].set_title(title)
    axes[0, col].set_xlabel("Time (s)")
    axes[0, col].set_ylabel("mV")
    axes[1, col].loglog(f[1:], p[1:])
    axes[1, col].set_xlim(1, 40)
    axes[1, col].set_xlabel("Frequency (Hz)")
    axes[1, col].set_ylabel("Power")
fig.tight_layout()
fig.savefig("figures/example_traces.png", dpi=150)
print("Saved figures/example_traces.png")