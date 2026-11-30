import matplotlib.pyplot as plt
import numpy as np
from iq5model import iq5model

iq5 = iq5model(Rs=0.0618, lut="./LUT_lamda_abcT_20261119_091223.csv")

target_speed_rpm_141 = 141.0
current_radpsec_141 = target_speed_rpm_141 * np.pi / 30.0
We_141 = current_radpsec_141 * iq5.pole_pairs
f1_141 = We_141 / (2.0 * np.pi)

dt = 0.001
total_time = 10.0
total_steps = int(total_time / dt)

time_history = []
v_abc_history = []
theta_mech_cum_deg = 0.0
lamda_abc_old = None

for step in range(total_steps):
    current_time = step * dt
    _, theta_elec_deg = iq5.check_degree(theta_mech_cum_deg * iq5.pole_pairs)
    lamda_abc, _, _, _, _ = iq5.get_lambda(0.0, 0.0, theta_elec_deg)
    lamda_abc = np.asarray(lamda_abc, dtype=float).ravel()

    if lamda_abc_old is not None:
        v_abc_bemf = (lamda_abc - lamda_abc_old) / dt
    else:
        v_abc_bemf = np.zeros(3, dtype=float)

    time_history.append(current_time)
    v_abc_history.append(v_abc_bemf)
    lamda_abc_old = lamda_abc.copy()

    delta_mech_deg = np.rad2deg(current_radpsec_141 * dt)
    theta_mech_cum_deg = (theta_mech_cum_deg + delta_mech_deg) % 360.0

time_arr = np.asarray(time_history, dtype=float)
v_abc_arr = np.asarray(v_abc_history, dtype=float)

wave_mask = (time_arr >= 0.2) & (time_arr <= 0.4)
fft_mask = (time_arr >= 1.0) & (time_arr <= 10.0)

t_wave = time_arr[wave_mask]
v_wave = v_abc_arr[wave_mask]

v_fft_seg = v_abc_arr[fft_mask]
n_fft = v_fft_seg.shape[0]
fft_freqs = np.fft.rfftfreq(n_fft, d=dt)

orders = np.arange(1, 16)
target_freqs = orders * f1_141
bin_indices = np.array([int(np.argmin(np.abs(fft_freqs - f_t))) for f_t in target_freqs])

amps_by_order = np.zeros((len(orders), 3), dtype=float)
for phase_idx in range(3):
    spec = (2.0 / n_fft) * np.abs(np.fft.rfft(v_fft_seg[:, phase_idx]))
    spec[0] /= 2.0
    amps_by_order[:, phase_idx] = spec[bin_indices]

base_fs = plt.rcParams["font.size"] * 3.0

with plt.rc_context({
    "font.size": base_fs,
    "axes.titlesize": base_fs * 0.95,
    "axes.labelsize": base_fs * 0.90,
    "xtick.labelsize": base_fs * 0.78,
    "ytick.labelsize": base_fs * 0.78,
    "legend.fontsize": base_fs * 0.75,
    "svg.fonttype": "none",  # 텍스트를 패스로 깨지 않고 편집 가능한 텍스트로 유지
}):
    fig, (ax_top, ax_bot) = plt.subplots(
        2,
        1,
        figsize=(20, 14),
        constrained_layout=True,
    )

    colors = ["red", "green", "blue"]
    line_labels = ["V_a", "V_b", "V_c"]

    for i in range(3):
        ax_top.plot(t_wave, v_wave[:, i], label=line_labels[i], color=colors[i], linewidth=2.0)

    ax_top.set_xlim(0.2, 0.4)

    ax_top.set_xlabel("Time [s]", labelpad=8)
    ax_top.set_ylabel("Voltage [V]", labelpad=8)
    ax_top.grid(True, linestyle="--", alpha=0.45)
    ax_top.legend(loc="upper right", framealpha=0.9)

    bar_width = 0.24
    offsets = [-bar_width, 0.0, bar_width]

    for i in range(3):
        ax_bot.bar(
            orders + offsets[i],
            amps_by_order[:, i],
            width=bar_width,
            color=colors[i],
            label=line_labels[i],
            edgecolor="none",
        )

    ax_bot.set_xticks(orders)
    ax_bot.set_xlim(0.3, 15.7)

    ax_bot.set_xlabel("Harmonic Order", labelpad=8)
    ax_bot.set_ylabel("Amplitude [V]", labelpad=8)
    ax_bot.grid(True, linestyle="--", alpha=0.45)
    ax_bot.legend(loc="upper right", framealpha=0.9)

    # SVG 벡터 파일 저장 (반드시 plt.show() 이전에 호출)
    fig.savefig("bemf_fft_141rpm.svg", format="svg")
    plt.show()