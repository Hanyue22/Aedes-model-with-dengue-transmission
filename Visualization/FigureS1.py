import numpy as np
import matplotlib.pyplot as plt

INITIAL_FEMALE_AGE_DISTRIBUTION_0 = 1.0
LOW_DENSITY_GROWTH_RATE = 6.0
BETAMAX = 1.0
FRACTION_OF_FEMALES_THAT_REPRODUCE_PER_WEEK = 1.0
D = 2 * BETAMAX * FRACTION_OF_FEMALES_THAT_REPRODUCE_PER_WEEK

X_MAX = 2.0


def concave_curve(c):
    return 2 * INITIAL_FEMALE_AGE_DISTRIBUTION_0 * (
        LOW_DENSITY_GROWTH_RATE / D / ((LOW_DENSITY_GROWTH_RATE - 1) * c + 1))


def linear_curve(c):
    return 2 * INITIAL_FEMALE_AGE_DISTRIBUTION_0 * (
        ((1 - LOW_DENSITY_GROWTH_RATE) * c + LOW_DENSITY_GROWTH_RATE) / D)


base = concave_curve(1.0)


def rel_concave(c):
    return concave_curve(c) / base


def rel_linear(c):
    return linear_curve(c) / base


def rel_mix(c):
    return 0.5 * rel_concave(c) + 0.5 * rel_linear(c)


def used_in_work(c):
    return np.where(c <= 1.0, rel_mix(c), rel_concave(c))


c01 = np.linspace(0, 1.0, 501)
c_ext = np.linspace(0, X_MAX, 1001)

concave = rel_concave(c01)
linear = rel_linear(c01)
used = used_in_work(c_ext)

COLOR_CONCAVE = '#0072B2'
COLOR_LINEAR = '#D55E00'
COLOR_USED = '#A83E74'

fig, ax = plt.subplots(1, 1, figsize=(12, 7), dpi=300, facecolor='w', edgecolor='k')

ax.plot(c01, concave, color=COLOR_CONCAVE, linewidth=2.5, linestyle='-',
        label='Concave curve', zorder=3)
ax.plot(c01, linear, color=COLOR_LINEAR, linewidth=2.5, linestyle='--',
        label='Linear curve', zorder=3)

ax.plot(c_ext, used, color=COLOR_USED, linewidth=3.2, linestyle='-',
        label='Curve used in this work', zorder=4)

ax.axhline(1.0, color='gray', linestyle=':', linewidth=1.2, alpha=0.8, zorder=1)
ax.axvline(1.0, color='gray', linestyle=':', linewidth=1.2, alpha=0.6, zorder=1)


ax.set_xlabel('Competition ratio', fontsize=20, fontweight='bold')
ax.set_ylabel('Relative growth rate', fontsize=20, fontweight='bold')
ax.set_xlim(0, X_MAX)
ax.set_ylim(0, LOW_DENSITY_GROWTH_RATE + 0.6)
ax.set_xticks(np.arange(0, X_MAX + 0.01, 0.2))
ax.set_xticklabels(['0'] + [f'{v:.1f}' for v in np.arange(0.2, X_MAX + 0.01, 0.2)])
ax.set_yticks(np.arange(0, LOW_DENSITY_GROWTH_RATE + 1, 1))
ax.tick_params(axis='both', labelsize=18)
ax.grid(axis='y', alpha=0.3)
ax.legend(fontsize=15, loc='upper right', frameon=True)

plt.tight_layout()
output_filename = 'growth_vs_competition.png'
plt.savefig(output_filename, dpi=300)
plt.close(fig)

print(f"✓ 图已保存为: {output_filename}")
for name, curve, xs in [('concave', concave, c01), ('linear', linear, c01),
                        ('used', used, c_ext)]:
    line = f"  {name:<8} c=0 → {curve[0]:.4f} | c=1 → {curve[np.argmin(np.abs(xs - 1.0))]:.4f}"
    if name == 'used':
        line += f" | c={X_MAX} → {curve[-1]:.4f}"
    print(line)
print(f"  分段连续性: mix(1)={rel_mix(1.0):.4f}, concave(1)={rel_concave(1.0):.4f}")
