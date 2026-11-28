# =============================================================
# 📈 密度依赖曲线：Relative Growth Rate vs. Competition Ratio
# -------------------------------------------------------------
# 参考曲线来自 SLIM 模型的繁殖公式（density dependence 的两种基本形式）：
#   concave = 2 * I0 * ( R / D / ((R-1)*c + 1) )
#   linear  = 2 * I0 * ( ((1-R)*c + R) / D )
#   mix     = 0.5*concave + 0.5*linear
# 本工作实际采用的曲线（Curve used in this work）：
#   c ≤ 1 用 mix，c > 1 用 concave（两段在 c=1 处均为 1，连续）
# 其中 I0 = INITIAL_FEMALE_AGE_DISTRIBUTION[0]、R = LOW_DENSITY_GROWTH_RATE、
# D = 2*BETAMAX*FRACTION_OF_FEMALES_THAT_REPRODUCE_PER_WEEK 均为常数。
#
# 纵轴取 relative growth rate：把每条曲线除以 c=1 处的公共值 (2*I0/D) 归一化，
# 于是 c=1 → 1（种群更替），c=0 → R=6（低密度最大增长率）。
# 归一化会消掉 2*I0/D 因子，因此常数取占位值不影响曲线形状。
# =============================================================
import numpy as np
import matplotlib.pyplot as plt

# —— 常数（占位值；归一化后不影响曲线）——
INITIAL_FEMALE_AGE_DISTRIBUTION_0 = 1.0
LOW_DENSITY_GROWTH_RATE = 6.0
BETAMAX = 1.0
FRACTION_OF_FEMALES_THAT_REPRODUCE_PER_WEEK = 1.0
D = 2 * BETAMAX * FRACTION_OF_FEMALES_THAT_REPRODUCE_PER_WEEK

X_MAX = 2.0   # 🔧 X 轴范围：延伸到 2.0 以展示本工作曲线 c>1 的 concave 段


def concave_curve(c):
    """Concave 密度依赖：c 越大增长被压得越狠（下凸曲线）"""
    return 2 * INITIAL_FEMALE_AGE_DISTRIBUTION_0 * (
        LOW_DENSITY_GROWTH_RATE / D / ((LOW_DENSITY_GROWTH_RATE - 1) * c + 1))


def linear_curve(c):
    """Linear 密度依赖：随 c 线性下降"""
    return 2 * INITIAL_FEMALE_AGE_DISTRIBUTION_0 * (
        ((1 - LOW_DENSITY_GROWTH_RATE) * c + LOW_DENSITY_GROWTH_RATE) / D)


# —— 归一化为 relative growth rate（除以 c=1 处的公共值 2*I0/D）——
base = concave_curve(1.0)  # = linear_curve(1.0) = 2*I0/D


def rel_concave(c):
    return concave_curve(c) / base


def rel_linear(c):
    return linear_curve(c) / base


def rel_mix(c):
    return 0.5 * rel_concave(c) + 0.5 * rel_linear(c)


def used_in_work(c):
    """本工作采用的分段曲线：c ≤ 1 用 mix，c > 1 用 concave"""
    return np.where(c <= 1.0, rel_mix(c), rel_concave(c))


# —— 采样 ——
c01 = np.linspace(0, 1.0, 501)       # 参考曲线只画 0-1
c_ext = np.linspace(0, X_MAX, 1001)  # 本工作曲线画 0-X_MAX

concave = rel_concave(c01)
linear = rel_linear(c01)
used = used_in_work(c_ext)

# —— 绘图样式 ——
# Okabe-Ito 衍生三色（已通过 dataviz palette validator：CVD ΔE≥8、对比度≥3:1）
COLOR_CONCAVE = '#0072B2'  # 蓝
COLOR_LINEAR = '#D55E00'   # 朱红
COLOR_USED = '#A83E74'     # 红紫（本工作曲线；加深一档保证 CVD 区分与对比度）

fig, ax = plt.subplots(1, 1, figsize=(12, 7), dpi=300, facecolor='w', edgecolor='k')

# 参考曲线（0-1）
ax.plot(c01, concave, color=COLOR_CONCAVE, linewidth=2.5, linestyle='-',
        label='Concave curve', zorder=3)
ax.plot(c01, linear, color=COLOR_LINEAR, linewidth=2.5, linestyle='--',
        label='Linear curve', zorder=3)

# 本工作采用的分段曲线（0-X_MAX，加粗突出）
ax.plot(c_ext, used, color=COLOR_USED, linewidth=3.2, linestyle='-',
        label='Curve used in this work', zorder=4)

# 参考线：c=1 更替水平（横向）+ 分段切换点（纵向），两线交于 (1,1) 平衡点
ax.axhline(1.0, color='gray', linestyle=':', linewidth=1.2, alpha=0.8, zorder=1)
ax.axvline(1.0, color='gray', linestyle=':', linewidth=1.2, alpha=0.6, zorder=1)

# 曲线说明只由 legend 承担，不在曲线上额外加文字标注

# 轴与外观
ax.set_xlabel('Competition ratio', fontsize=20, fontweight='bold')
ax.set_ylabel('Relative growth rate', fontsize=20, fontweight='bold')
ax.set_xlim(0, X_MAX)
ax.set_ylim(0, LOW_DENSITY_GROWTH_RATE + 0.6)
ax.set_xticks(np.arange(0, X_MAX + 0.01, 0.2))
# 原点只写 0，不写 0.0
ax.set_xticklabels(['0'] + [f'{v:.1f}' for v in np.arange(0.2, X_MAX + 0.01, 0.2)])
ax.set_yticks(np.arange(0, LOW_DENSITY_GROWTH_RATE + 1, 1))
ax.tick_params(axis='both', labelsize=18)
ax.grid(axis='y', alpha=0.3)
ax.legend(fontsize=15, loc='upper right', frameon=True)

plt.tight_layout()
output_filename = 'growth_vs_competition.png'
plt.savefig(output_filename, dpi=300)
plt.close(fig)

# —— 端点校验：c=0 应为 6，c=1 应为 1；本工作曲线分段连续 ——
print(f"✓ 图已保存为: {output_filename}")
for name, curve, xs in [('concave', concave, c01), ('linear', linear, c01),
                        ('used', used, c_ext)]:
    line = f"  {name:<8} c=0 → {curve[0]:.4f} | c=1 → {curve[np.argmin(np.abs(xs - 1.0))]:.4f}"
    if name == 'used':
        line += f" | c={X_MAX} → {curve[-1]:.4f}"
    print(line)
print(f"  分段连续性: mix(1)={rel_mix(1.0):.4f}, concave(1)={rel_concave(1.0):.4f}")
