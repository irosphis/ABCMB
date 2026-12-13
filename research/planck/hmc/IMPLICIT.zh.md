# 直接求解 Kvaerno5 各阶段的扰动灵敏度

[实验脚本](run_forces.py) · [求解器改动](../../../abcmb/utils/fixediter_kvaerno5.py) · [原有 HMC 方法](METHOD.zh.md)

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
export JAX_PLATFORMS=cpu XLA_FLAGS=--xla_cpu_enable_fast_math=false
python hmc/replay.py --data data --out matched/out
python hmc/paired_cpu.py matched/cpu
python -m pytest -q ../../pytests/test_implicit_jvp.py ../../pytests/test_hierarchy_schur.py ../../pytests/test_linear_stages.py
```
