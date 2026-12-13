# 直接求解 Kvaerno5 各阶段的扰动灵敏度

[实测结果](implicit/RESULTS.zh.md) · [实验脚本](run_forces.py) · [求解器改动](../../../abcmb/utils/fixediter_kvaerno5.py) · [原有 HMC 方法](METHOD.zh.md)

## 为什么改求导算法

[此前的 L4 实验](RESULTS.zh.md)中，双链加入梯度后一次求值从 19.32 秒增至 89.37 秒，新增耗时的 95% 来自扰动方程。固定迭代求解器每次尝试一个时间步时，先算一个显式阶段，然后算六个隐式阶段。每个隐式阶段用同一份预条件矩阵做六次弦迭代。原路径对这 36 次迭代逐次传播切向量，使用了求解器原有的冻结预条件矩阵规则。

新路径保留原始前向迭代、误差控制、RSA 切换和密集输出。开启 `implicit_jvp=True` 后，JAX 使用自定义的一阶前向微分规则。只支持本研究分支上 `hierarchy_schur=True` 的标准线性标量扰动层级、完整状态雅可比和固定次数弦迭代。开关默认关闭。

## 从方程到实现

用 $h$ 表示本节的积分步长，$f_i$ 表示第 $i$ 个阶段的斜率。固定波数、时刻和背景后，扰动方程右侧 $F$ 对状态线性。令 $A_i=\partial_y F(t_i,y_i,p)$，则

$$
f_i=F(t_i,y_i,p),\qquad
y_i=y_0+h\sum_{j\le i}a_{ij}f_j,\qquad t_i=t_0+c_i h.
$$

先把所有阶段斜率暂时视为常数，计算

$$
b_i=D F\left(t_i, y_0+h\sum_{j\le i}a_{ij}\operatorname{stop}(f_j),p\right).
$$

$D$ 表示一次给定参数方向上的全导数。这里同时传播背景、参数、初值、阶段时刻和步长的切向量。七个 $b_i$ 用一次向量化调用计算。恢复各阶段之间的依赖后，第零阶段 $df_0=b_0$。对其余阶段，Kvaerno5 的对角系数 $\gamma=0.26$，所以

$$
M_i df_i=b_i+h A_i\sum_{j<i}a_{ij}df_j,\qquad M_i=I-\gamma h A_i.
$$

令 $r_i=\sum_{j<i}a_{ij}df_j/\gamma$，利用 $I-M_i=\gamma h A_i$，得到

$$
df_i=M_i^{-1}(b_i+r_i)-r_i.
$$

这样能省掉一次显式的 $A_i$ 矩阵向量乘法。第一隐式阶段的 Schur 因子由前向求解器提供。最后两个阶段位于同一时刻，只有四个额外的时刻需要计算因子。程序用 vmap 同时构建这四份因子，所有参数方向共享它们。六次灵敏度回代仍需依次进行。最后恢复所有斜率的导数，传播到步末状态和 Diffrax 用于输出插值的 $h f_i$。

## 额外四个时刻的矩阵如何压缩

本模型的 103 个状态分成 25 个核心变量和六条高多极链，共 78 个高阶变量。每条链的子矩阵只有三条对角线，每行最多依赖连续三个高阶变量。每条链从头按模 3 对列着色。不同链不直接耦合，核心的接口行各只读一条链的第一个变量。这样每种颜色只需传播一个方向。25 个核心变量仍各用独立方向。

每个额外时刻的状态雅可比从 103 个方向减少到 28 个方向。这里压缩的是状态雅可比的列，六个宇宙学参数的导数没有删减。前向弦迭代仍使用完整状态雅可比。准备模型时检查允许的稀疏结构和颜色冲突，步进时检查第一次构造的完整矩阵。分组算法依赖受支持物种的结构在其他阶段也保持不变，不适用于自定义的非线性右端项。

设每条链首个变量与核心中第 $p_j$ 个变量耦合，双向系数为 $u_j,v_j$。把阶段矩阵分成核心 $H$ 与各链的三对角块 $T_j$。定义 $w_j=T_j^{-1}e_1 v_j$，则消元只需要修改核心矩阵的几个对角元，

$$
S=H-\sum_j u_j(w_j)_1 e_{p_j}e_{p_j}^{\mathsf T}.
$$

处理右端项 $(b_c,b_j)$ 时，先计算 $z_j=T_j^{-1}b_j$，再按

$$
x_c=S^{-1}\left(b_c-\sum_j u_j(z_j)_1e_{p_j}\right),\qquad x_j=z_j-w_j(x_c)_{p_j}
$$

回代。两个实现使用同一个消元关系，适应不同设备的线性代数库。

| 模型选项 | 额外阶段采用的实现 |
|---|---|
| `implicit_jvp=False` | 默认算法，对原有弦迭代逐次微分 |
| `implicit_jvp=True` | 每个时刻形成完整雅可比并做 Schur 分解 |
| `implicit_jvp="banded"` | 分组求导，直接存储三条对角线。对高阶块做三对角求解，核心用 LU，实测设备为 CPU |
| `implicit_jvp="packed"` | 分组求导，从三条对角线恢复最多 15 阶的小块，批量求逆并保存核心的回代系数，实测设备为 GPU |

小块路径也需要存储局部稠密因子。它避免的是额外时刻完整的 103 阶矩阵。没有改变波数范围、时间积分容差或多极截断。

## 数值含义与限制

当弦迭代收敛到阶段方程的根时，以上公式给出隐式根的导数。有限次数弦迭代一般留有残差，所以直接解出的灵敏度和原算法的离散导数可能有差异。两者均受 Diffrax 的自适应步长策略影响。局部误差中的弦迭代收敛项只用于前向步长控制，没有为它提供新的灵敏度。该方法针对一阶谱导数，不能据此假设二阶导数或反向模式可用。

[测试](../../../pytests/test_implicit_jvp.py) 用随时间变化的刚性线性系统，对照独立的稠密阶段方程求解，检查初值、步长、起始时刻、物理参数、七个插值斜率以及展开和循环两种执行方式。真实 ABCMB 的验证另列。HMC 仍用光滑部分生成提议，接受率始终用包含原始 SimAll EE 的完整目标计算。

## 复现

在[指定环境](README.md)中从 research/planck 目录运行。CUDA 对照复用同一进程的背景、谱投影和似然函数，只有扰动演化替换为原有的迭代微分。先用新算法实际运行 HMC，再用旧算法在完全相同的起点和积分子步位置重新求值。随机游走和重新生成有限差分不在这个命令内执行。

```bash
export PYTHONPATH="$PWD:$PYTHONPATH"
export JAX_ENABLE_X64=true XLA_PYTHON_CLIENT_PREALLOCATE=false
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
unset CLIPY_NOJAX
export JAX_PLATFORMS=cuda,cpu
python hmc/run_forces.py --paired-implicit --rounds 2 --data data --out matched/out
python hmc/paired.py matched/out
python hmc/run_forces.py --implicit-mode packed --rounds 1 --positions-from matched/out --data data --out packed/out
python hmc/paired.py matched/out --candidate packed/out
export JAX_PLATFORMS=cpu XLA_FLAGS=--xla_cpu_enable_fast_math=false
python hmc/replay.py --data data --out matched/out
python hmc/replay.py --data data --out packed/out
python hmc/paired_cpu.py matched/cpu
python hmc/paired_cpu.py matched/banded --mode banded
python -m pytest -q ../../pytests/test_implicit_jvp.py ../../pytests/test_hierarchy_schur.py ../../pytests/test_linear_stages.py
```
