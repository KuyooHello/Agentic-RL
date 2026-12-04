import matplotlib.pyplot as plt
import matplotlib.patches as patches
import numpy as np
from pathlib import Path

plt.rcParams['font.sans-serif'] = ['DejaVu Sans', 'Arial', 'Helvetica']
plt.rcParams['axes.edgecolor'] = '#CBD5E1'
plt.rcParams['axes.linewidth'] = 0.9

fig = plt.figure(figsize=(16.0, 6.0), dpi=220, facecolor='#FFFFFF')

fig.text(
    0.025, 0.935,
    "AgenticArXiv-RL: Controlled 7-Group DAPO Ablation & Anti-Reward-Hacking",
    fontsize=16.5, fontweight='bold', color='#0F172A'
)
fig.text(
    0.025, 0.885,
    "Multi-Turn Tool-Use RL  |  Positive-Anchored & Family-Balanced Dynamic Sampling + Success-Gated Efficiency Reward",
    fontsize=10.5, color='#475569'
)

line = patches.ConnectionPatch(
    (0.025, 0.855), (0.975, 0.855),
    coordsA='figure fraction', coordsB='figure fraction',
    color='#E2E8F0', linewidth=1.2
)
fig.add_artist(line)

gs = fig.add_gridspec(1, 3, width_ratios=[1.35, 1.15, 0.95], left=0.052, right=0.975, top=0.765, bottom=0.145, wspace=0.29)

# Panel A: Training Gradient Quality (G2-G5)
ax1 = fig.add_subplot(gs[0, 0])
groups_a = ['G2\nOutcome', 'G3\nBase', 'G3b\nZPD', 'G4a\nNaiveDyn', 'G4b\nGatedDyn', 'G5\n+GatedEff']
active_rate = [22.9, 16.2, 34.2, 100.0, 60.0, 65.4]
toxic_cnt = [12, 6, 10, 40, 0, 0]
x_a = np.arange(len(groups_a))

colors_a = ['#94A3B8', '#94A3B8', '#64748B', '#FCA5A5', '#2563EB', '#059669']
bars1 = ax1.bar(x_a, active_rate, width=0.56, color=colors_a, edgecolor='none', alpha=0.92, zorder=3, label='Active Non-Zero Var (%)')

ax1.set_ylim(0, 122)
ax1.set_ylabel('Active Non-Zero Var Groups (%)', fontsize=9.5, fontweight='bold', color='#1E293B')
ax1.set_xticks(x_a)
ax1.set_xticklabels(groups_a, fontsize=8.5, color='#334155')
ax1.grid(axis='y', linestyle='--', alpha=0.45, color='#CBD5E1', zorder=0)
ax1.spines['top'].set_visible(False)

for i, (b, val) in enumerate(zip(bars1, active_rate)):
    cx = b.get_x() + b.get_width() / 2
    if i in (0, 1):
        ax1.text(cx, val / 2, f'{val:.1f}%', ha='center', va='center',
                 fontsize=8.2, fontweight='bold', color='#FFFFFF', zorder=4)
    elif i == 2:
        ax1.text(cx - 0.16, val + 2.4, f'{val:.1f}%', ha='center', va='bottom',
                 fontsize=8.3, fontweight='bold', color='#1E293B', zorder=4)
    else:
        ax1.text(cx, val + 2.2, f'{val:.1f}%', ha='center', va='bottom',
                 fontsize=8.3, fontweight='bold', color='#1E293B', zorder=4)

ax1_r = ax1.twinx()
ax1_r.plot(x_a, toxic_cnt, color='#DC2626', marker='o', markersize=6.8, linewidth=2.2, zorder=5, label='Toxic Gradients (count)')
ax1_r.set_ylim(-5, 53)
ax1_r.set_ylabel('Toxic Gradients (std>0, max<0.8)', fontsize=9.2, fontweight='bold', color='#DC2626')
ax1_r.tick_params(axis='y', colors='#DC2626', labelsize=8.5)
ax1_r.spines['top'].set_visible(False)
ax1_r.spines['right'].set_color('#FCA5A5')

pill_pos = [
    (0, 12 + 3.2, 'bottom'),
    (1, 6 + 3.2, 'bottom'),
    (2, 10 - 3.6, 'top'),
    (3, 40 - 3.8, 'top'),
    (4, 0 + 3.0, 'bottom'),
    (5, 0 + 3.0, 'bottom'),
]
for (xi, py, va), tc in zip(pill_pos, toxic_cnt):
    bg = '#FEF2F2' if tc > 0 else '#ECFDF5'
    fg = '#B91C1C' if tc > 0 else '#047857'
    ec = '#FECACA' if tc > 0 else '#A7F3D0'
    ax1_r.text(xi, py, f'{tc}', ha='center', va=va, fontsize=8.2, fontweight='bold',
               color=fg, bbox=dict(boxstyle='round,pad=0.20', facecolor=bg, edgecolor=ec, lw=0.9), zorder=6)

ax1_r.annotate('Toxic spike!\n(40 groups)', xy=(2.85, 39.5), xytext=(1.25, 36.5),
               fontsize=8.0, fontweight='bold', color='#B91C1C',
               arrowprops=dict(arrowstyle='->', color='#DC2626', lw=1.2),
               bbox=dict(boxstyle='round,pad=0.28', facecolor='#FEF2F2', edgecolor='#FCA5A5'), zorder=7)

ax1.set_title('A. Training Signal Utilization vs. Toxic Gradients', fontsize=10.8, fontweight='bold', color='#0F172A', pad=10, loc='left')
h1, l1 = ax1.get_legend_handles_labels()
h2, l2 = ax1_r.get_legend_handles_labels()
ax1.legend(h1 + h2, l1 + l2, loc='upper left', fontsize=7.8, frameon=True, facecolor='#FFFFFF', edgecolor='#E2E8F0')

# Panel B: rl_train Recovery & Anti-Hacking
ax2 = fig.add_subplot(gs[0, 1])
groups_b = ['G1\nSFT', 'G2', 'G3', 'G3b', 'G4a', 'G4b', 'G5']
tool_acc = [96.8, 90.3, 90.3, 93.5, 90.3, 96.8, 96.8]
false_fin = [3.2, 9.7, 9.7, 6.5, 9.7, 3.2, 3.2]
x_b = np.arange(len(groups_b))
w = 0.36

b_ta = ax2.bar(x_b - w/2, tool_acc, width=w,
               color=['#475569', '#94A3B8', '#94A3B8', '#94A3B8', '#F87171', '#2563EB', '#059669'],
               label='Tool Accuracy (%)', zorder=3)
b_ff = ax2.bar(x_b + w/2, false_fin, width=w, color='#F59E0B', alpha=0.90, label='False Finish Rate (%)', zorder=3)

ax2.axhline(96.8, color='#475569', linestyle=':', linewidth=1.1, alpha=0.65, zorder=2)
ax2.set_ylim(0, 124)
ax2.set_xticks(x_b)
ax2.set_xticklabels(groups_b, fontsize=8.5, color='#334155')
ax2.set_ylabel('Percentage (%)', fontsize=9.5, fontweight='bold', color='#1E293B')
ax2.grid(axis='y', linestyle='--', alpha=0.45, color='#CBD5E1', zorder=0)
ax2.spines['top'].set_visible(False)
ax2.spines['right'].set_visible(False)

for b, v in zip(b_ta, tool_acc):
    ax2.text(b.get_x() + b.get_width()/2, v + 1.6, f'{v:.1f}', ha='center', va='bottom', fontsize=7.4, fontweight='bold', color='#1E293B')
for b, v in zip(b_ff, false_fin):
    ax2.text(b.get_x() + b.get_width()/2, v + 1.6, f'{v:.1f}', ha='center', va='bottom', fontsize=7.4, fontweight='bold', color='#B45309')

ax2.annotate('Recovered to SFT\n(0 degradation)', xy=(5.82, 100.5), xytext=(4.35, 111.5),
             fontsize=7.8, fontweight='bold', color='#047857',
             arrowprops=dict(arrowstyle='->', color='#059669', lw=1.15),
             bbox=dict(boxstyle='round,pad=0.25', facecolor='#ECFDF5', edgecolor='#A7F3D0'))

ax2.set_title('B. rl_train Tool Accuracy & False Finish (31 Tasks)', fontsize=10.8, fontweight='bold', color='#0F172A', pad=10, loc='left')
ax2.legend(loc='upper left', fontsize=7.8, frameon=True, facecolor='#FFFFFF', edgecolor='#E2E8F0')

# Panel C: Pure Efficiency on 45 Common Tasks
ax3 = fig.add_subplot(gs[0, 2])
groups_c = ['G1\n(SFT)', 'G4a\n(Naive)', 'G4b\n(Gated)', 'G5\n(+Eff)']
asst_tok = [99.5, 100.2, 100.4, 97.3]
x_c = np.arange(len(groups_c))
colors_c = ['#64748B', '#F87171', '#3B82F6', '#059669']

bars3 = ax3.bar(x_c, asst_tok, width=0.56, color=colors_c, alpha=0.92, zorder=3)
ax3.set_ylim(93.5, 103.0)
ax3.axhline(99.5, color='#64748B', linestyle=':', linewidth=1.1, alpha=0.75, zorder=2)
ax3.set_xticks(x_c)
ax3.set_xticklabels(groups_c, fontsize=8.6, color='#334155')
ax3.set_ylabel('Mean Assistant Tokens (3.00 Turns)', fontsize=9.2, fontweight='bold', color='#1E293B')
ax3.grid(axis='y', linestyle='--', alpha=0.45, color='#CBD5E1', zorder=0)
ax3.spines['top'].set_visible(False)
ax3.spines['right'].set_visible(False)

in_labels = ['base', '+0.7%', '+0.9%', '-3.1%\nvs G4b']
for i, (b, v, dl) in enumerate(zip(bars3, asst_tok, in_labels)):
    cx = b.get_x() + b.get_width() / 2
    ax3.text(cx, v + 0.16, f'{v:.1f}', ha='center', va='bottom', fontsize=8.8, fontweight='bold',
             color='#047857' if i == 3 else '#1E293B')
    ax3.text(cx, 94.15, dl, ha='center', va='bottom', fontsize=7.6, color='#FFFFFF', fontweight='bold')

ax3.annotate('Lowest tokens &\n0 Reward Hacking', xy=(3.0, 98.15), xytext=(2.45, 101.45),
             ha='center', fontsize=7.8, fontweight='bold', color='#047857',
             arrowprops=dict(arrowstyle='->', color='#059669', lw=1.2, connectionstyle='arc3,rad=-0.12'),
             bbox=dict(boxstyle='round,pad=0.25', facecolor='#ECFDF5', edgecolor='#A7F3D0'))

ax3.set_title('C. Pure Efficiency (45 Common Pass³ Tasks)', fontsize=10.8, fontweight='bold', color='#0F172A', pad=10, loc='left')

fig.text(
    0.025, 0.025,
    "Protocol: Full-param bf16 DAPO (beta=0, lr=5e-6, batch=16, G=4, 60 steps, RTX 6000D)  |  Eval: 4 splits (r=3, seed=45)  |  Panel C isolates 45 common strictly-succeeded tasks (no early-stop bias).",
    fontsize=8.2, color='#64748B'
)

out_path = Path("imgs/ablation_overview.png")
out_path.parent.mkdir(parents=True, exist_ok=True)
plt.savefig(out_path, dpi=220, facecolor='#FFFFFF')
print(f"[OK] Saved {out_path}")
