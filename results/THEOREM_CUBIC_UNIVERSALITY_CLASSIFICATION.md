# 非线性立方晶系超弹性与 Cauchy 弹性普适变形及晶向场完整分类定理

> **项目归档状态**：通过 `src_symbolic/` 精确符号代数恒等证明（残差精确恒等于 `0` + 禁戒分支 `SymPy Rational` 精确有理数反例认证）与 `verification/` 完全独立三维笛卡尔坐标超越本构群平均 `mpmath`（115位工作精度，普适分支残差 $7.51\times 10^{-108}\sim 5.21\times 10^{-46} < 10^{-45}$）双重交叉验真。

---

## 1. 引理 1（立方点群在一阶非线性弹性中的 Laue 并合与三阶应变分裂定理）

设物质点 $\mathbf{X}$ 处的局部正交右手晶轴标架为 $\mathbf{Q}(\mathbf{X}) = [\mathbf{N}_1\;\mathbf{N}_2\;\mathbf{N}_3] \in SO(3)$，晶轴系下的右 Cauchy–Green 应变张量为 $\tilde{\mathbf{C}} = \mathbf{Q}^T \mathbf{F}^T \mathbf{F} \mathbf{Q} \in \mathrm{Sym}_3^+(\mathbb{R})$。记对角元与非对角平方元为：

$$(a_1, a_2, a_3) = (\tilde{C}_{11}, \tilde{C}_{22}, \tilde{C}_{33}), \qquad (b_1, b_2, b_3) = (\tilde{C}_{23}^2, \tilde{C}_{31}^2, \tilde{C}_{12}^2), \qquad c_{123} = \tilde{C}_{12}\tilde{C}_{23}\tilde{C}_{31}.$$

1. **Laue 诱导并合**：由于中心反演 $-\mathbf{I}$ 在偶阶极张量空间 $\mathrm{Sym}_3(\mathbb{R})$ 上恒等作用（$(-\mathbf{I})^T\tilde{\mathbf{C}}(-\mathbf{I}) = \tilde{\mathbf{C}}$），晶体学全部 5 个立方点群 $\{T, T_h, T_d, O, O_h\}$ 在任意一阶非线性超弹性 $W=\hat{W}(\tilde{\mathbf{C}})$ 及一阶非线性 Cauchy 弹性 $\tilde{\mathbf{S}}=\hat{\mathbf{S}}(\tilde{\mathbf{C}})$ 中**精确并合为且仅并合为两个截然不同的非线性立方类**：
   - **高对称立方类 $\mathcal{C}_{\mathrm{II}} = \{O_h, O, T_d\}$**（含中心对称八面体群 $O_h$、手性八面体/Gyroid 群 $O$、四面体群 $T_d$）：在 $\mathrm{Sym}_3$ 上诱导群阶数为 $24$；其完备多项式不变量基由 **9 个生成元** $\{J_1,\dots,J_9\}$ 构成（次数 $1,2,2,3,3,3,4,4,5$）。
   - **低对称立方类 $\mathcal{C}_{\mathrm{I}} = \{T_h, T\}$**（含二倍体黄铁矿群 $T_h$ 与手性四面体群 $T$）：在 $\mathrm{Sym}_3$ 上诱导群阶数为 $12$；其完备多项式不变量基由 **14 个生成元**构成，即 $\{J_1,\dots,J_9\}$ 加上 **5 个 $A_3$-循环不变、$S_3$-反对称分裂不变量** $\{K_1,\dots,K_5\}$（次数 $3,3,4,5,6$），首项为：
     $$K_1(\tilde{\mathbf{C}}) = (a_1 - a_2)(a_2 - a_3)(a_3 - a_1), \qquad K_2(\tilde{\mathbf{C}}) = a_1(b_2 - b_3) + a_2(b_3 - b_1) + a_3(b_1 - b_2).$$

2. **线弹性简并与三阶有限变形分裂（Molien 级数严格恒等式）**：
   $$\begin{aligned}
   M_{\mathcal{C}_{\mathrm{II}}}(t) &= \frac{t^8 - t^7 + t^6 + t^4 + t^2 - t + 1}{t^{14} - 2t^{13} + 2t^{10} + 2t^9 - 3t^8 - 3t^6 + 2t^5 + 2t^4 - 2t + 1} = 1 + t + 3t^2 + \mathbf{6}t^3 + 11t^4 + 18t^5 + 32t^6 + O(t^7), \\
   M_{\mathcal{C}_{\mathrm{I}}}(t)  &= \frac{t^6 - t^5 + 3t^3 - t + 1}{t^{12} - 2t^{11} - t^{10} + 2t^9 + 3t^8 - 6t^6 + 3t^4 + 2t^3 - t^2 - 2t + 1} = 1 + t + 3t^2 + \mathbf{8}t^3 + 14t^4 + 26t^5 + 48t^6 + O(t^7).
   \end{aligned}$$
   在 $t^1$ 与 $t^2$ 阶两者维数同为 $1$ 与 $3$（证明线弹性中 $\mathcal{C}_{\mathrm{I}}$ 与 $\mathcal{C}_{\mathrm{II}}$ 共享完全相同的 3 常数刚度张量，不可区分）；分裂严格始于 $\tilde{\mathbf{C}}$ 的三次项（$\dim_3 \mathcal{C}_{\mathrm{I}} - \dim_3 \mathcal{C}_{\mathrm{II}} = 8 - 6 = 2$）。

---

## 2. 定理 1（可压缩立方弹性体与多晶等三轴膨胀普适性定理）

1. **均匀晶向分类**：若晶轴场均匀（$\mathbf{Q}(\mathbf{X}) = \mathbf{Q}_0 \in SO(3)$），可压缩立方固体（$\mathcal{C}_{\mathrm{II}}$ 与 $\mathcal{C}_{\mathrm{I}}$）的普适变形当且仅当为均匀变形 $\mathbf{x} = \mathbf{F}_0\mathbf{X} + \mathbf{c}$（$\det\mathbf{F}_0 > 0$）。
2. **多晶有限膨胀普适性（与横观各向同性/正交各向异性/单斜晶系的本质分水岭）**：
   对于任意有限等三轴膨胀变形 $\mathbf{x} = \lambda\mathbf{R}_0\mathbf{X} + \mathbf{c}$（$\lambda > 0$），**空间任意非均匀三维多晶取向场 $\mathbf{Q}(X_1,X_2,X_3) \in SO(3)$** 在 $\mathcal{C}_{\mathrm{II}}$ 与 $\mathcal{C}_{\mathrm{I}}$ 两类非线性立方超弹性及 Cauchy 弹性固体中**恒满足无体力精确平衡 $\operatorname{div}\boldsymbol{\sigma} \equiv \mathbf{0}$**（正交各向异性 $D_{2h}$ 在 $\lambda\neq 1, \nabla\mathbf{Q}\neq\mathbf{0}$ 时即违背平衡）。

---

## 3. 定理 2（均匀变形 Family 0 下非均匀晶向场 $\mathbf{Q}(\mathbf{X})$ 的规范分裂定理）

1. **轴对称均匀拉伸 $\mathbf{C}_0 = \operatorname{diag}(\lambda_1^2, \lambda_2^2, \lambda_2^2)$（$\lambda_1 \neq \lambda_2$）**：设特征晶轴平行于拉伸主轴 $\mathbf{e}_1$，法平面内绕 $\mathbf{e}_1$ 旋转角为 $\psi(X_1,X_2,X_3)$：
   - **$\langle 100\rangle \parallel \mathbf{e}_1$**：在 $\mathcal{L}_{11}\,(\mathcal{C}_{\mathrm{II}})$ 中对**任意三维光滑函数 $\psi(X_1,X_2,X_3)$** 普适（可压缩与不可压缩均成立）；在 $\mathcal{L}_{10}\,(\mathcal{C}_{\mathrm{I}})$ 中被 $K_1$ 产生切向应力分裂 $(\sigma_{22}-\sigma_{33})|_{\psi=0} = -\frac{4\lambda_2^2}{\det\mathbf{F}}(\lambda_1^2-\lambda_2^2)^2 \frac{\partial W}{\partial K_1} = -\frac{4}{\lambda_1}(\lambda_1^2-\lambda_2^2)^2 \frac{\partial W}{\partial K_1}$ 破缺（一般三维拉格朗日角 $\psi=X_1 X_2+X_3^2$ 在有理拉伸 $(\lambda_1,\lambda_2)=(4, 1/2)$、$\mathbf{X}_0=(0,1,0)$ 处空间旋度残差为精确有理数 $[3969/2,\; 3969/32,\; 0]^T \neq \mathbf{0}$），可压缩下退化为一维胆甾相扭转 $\psi=\psi(X_1)$，不可压缩下退化为 $\partial_{X_1}(\operatorname{div}\mathbf{T})_{2,3}=0$ 及精确二维 PDE $(\partial_{X_2}^2-\partial_{X_3}^2)\sin 2\psi - 2\partial_{X_2}\partial_{X_3}\cos 2\psi = 0$（容许 $\psi=\psi(X_1)$、平面涡旋向错 $\psi=\Theta+\psi_0$ 及广义解 $\psi=\frac{1}{2}\arcsin(c X_2)$）。
   - **$\langle 111\rangle \parallel \mathbf{e}_1$**：在 **$\mathcal{L}_{11}\,(\mathcal{C}_{\mathrm{II}})$ 与 $\mathcal{L}_{10}\,(\mathcal{C}_{\mathrm{I}})$ 两类晶系中均对任意三维光滑函数 $\psi(X_1,X_2,X_3)$ 普适**。
   - **$\langle 110\rangle \parallel \mathbf{e}_1$**：即便在 $\mathcal{L}_{11}\,(\mathcal{C}_{\mathrm{II}})$ 中亦不支持一般三维 $\psi(X_1,X_2,X_3)$（$W=J_2$ 在 $\psi=X_1 X_2+X_3^2, \mathbf{X}_0=(0,1,0)$ 处有理反例旋度 $[63/2,\; 63/32,\; 0]^T \neq \mathbf{0}$）。
2. **三轴异伸长拉伸（$\lambda_1 \neq \lambda_2 \neq \lambda_3$）**：当 $\langle 100\rangle \parallel \mathbf{e}_1$（或 $\mathcal{C}_{\mathrm{II}}$ 中 $\langle 110\rangle \parallel \mathbf{e}_1$）且具有一维层合扭转 $\psi = \psi(X_1)$ 时，**不可压缩立方体对任意光滑函数 $\psi(X_1)$ 精确普适**（由静水压 $p(x_1)=\sigma_{11}(x_1)+p_0$ 平衡），而可压缩立方体在 $\psi'(X_1)\neq 0$ 时不普适。

---

## 4. 定理 3（不可压缩立方体非均匀变形 Family 1–5 完整晶向选择定则与几何阻碍定理）

> **核心对偶机制**：柱/板弯曲拉伸变形（Family 1, 2, 3, 5；高斯曲率 $K=0$）要求法向/径向或轴向具备 **$C_2$ 二重旋转/镜面对称**以消除横向剪应力（自旋-1 分量）；球壳膨胀翻转变形（Family 4；高斯曲率 $K = 1/r^2 > 0$）则受球面曲率约束，要求径向具备 **$C_{\ge 3}$ 或 $C_{2v}(45^\circ)$ 对称**以消除切平面正应力差（自旋-2 分量）。由此导出柱面族与球面族在 $\langle 100\rangle / \langle 110\rangle / \langle 111\rangle$ 三大晶向上的精确对偶反转！

| Ericksen 变形族 | 特征几何方向 | 晶向 $\langle 100\rangle$ | 晶向 $\langle 110\rangle$ | 晶向 $\langle 111\rangle$ | 容许的非均匀晶向规范自由度 |
| :--- | :--- | :---: | :---: | :---: | :--- |
| **Family 1**（矩形块有限弯曲-拉伸-剪切） | 厚度法向 $\hat{\mathbf{E}}_X$ | $\mathcal{C}_{\mathrm{II}}$ ✅ / $\mathcal{C}_{\mathrm{I}}$ ✅ | $\mathcal{C}_{\mathrm{II}}$ ✅ / $\mathcal{C}_{\mathrm{I}}$ ❌ | $\mathcal{C}_{\mathrm{II}}$ ❌ / $\mathcal{C}_{\mathrm{I}}$ ❌ | **任意板厚 Bouligand 螺旋扭转函数 $\psi(X)$** |
| **Family 2**（柱扇区展平-拉伸-剪切） | 柱径向 $\hat{\mathbf{E}}_R$ | $\mathcal{C}_{\mathrm{II}}$ ✅ / $\mathcal{C}_{\mathrm{I}}$ ✅ | $\mathcal{C}_{\mathrm{II}}$ ✅ / $\mathcal{C}_{\mathrm{I}}$ ❌ | $\mathcal{C}_{\mathrm{II}}$ ❌ / $\mathcal{C}_{\mathrm{I}}$ ❌ | **任意径向梯度扭转函数 $\psi(R)$** |
| **Family 3**（圆筒充气-扭转-伸长-剪切） | 柱径向 $\hat{\mathbf{E}}_R$ | $\mathcal{C}_{\mathrm{II}}$ ✅ / $\mathcal{C}_{\mathrm{I}}$ ✅ | $\mathcal{C}_{\mathrm{II}}$ ✅ / $\mathcal{C}_{\mathrm{I}}$ ❌ | $\mathcal{C}_{\mathrm{II}}$ ❌ / $\mathcal{C}_{\mathrm{I}}$ ❌ | **任意径向螺旋缠绕角函数 $\psi(R)$** |
| **Family 4**（球壳有限膨胀/外翻，正交晶系无解） | 球径向 $\hat{\mathbf{E}}_R$ | $\mathcal{C}_{\mathrm{II}}$ ✅ / $\mathcal{C}_{\mathrm{I}}$ ❌ | $\mathcal{C}_{\mathrm{II}}$ ❌ / $\mathcal{C}_{\mathrm{I}}$ ❌ | $\mathcal{C}_{\mathrm{II}}$ ✅ / $\mathcal{C}_{\mathrm{I}}$ ✅ | **任意三维破缺球对称光滑角场 $\psi(R,\Theta,\Phi)$** |
| **Family 5**（恒不变量圆环楔膨胀-方位剪切） | 柱轴向 $\hat{\mathbf{E}}_Z$ | $\mathcal{C}_{\mathrm{II}}$ ✅ / $\mathcal{C}_{\mathrm{I}}$ ✅ | $\mathcal{C}_{\mathrm{II}}$ ✅ / $\mathcal{C}_{\mathrm{I}}$ ❌ | $\mathcal{C}_{\mathrm{II}}$ ❌ / $\mathcal{C}_{\mathrm{I}}$ ❌ | **横截面内任意常数偏转角 $\psi_0 \in [0,2\pi)$** |

### 附：引理 2（球面高斯曲率阻碍引理——无需李对称性假设排除 Family 4 切向各向异性分支）
在 Family 4 球壳变形中，无论切平面晶向角 $\psi(R,\Theta,\Phi)$ 如何选取，径向平衡分量 $(\operatorname{div}\boldsymbol{\sigma})_r$ 仅依赖球面迹不变量 $\tau_2(r)+\tau_3(r)$ 而与 $(\theta,\phi)$ 严格无关，迫使切向应力偏量满足球面无散度方程 $\operatorname{div}_{S^2}\mathbf{M}(\psi) = \mathbf{0}$。当 $\tau_2(r) \not\equiv \tau_3(r)$（如 $\mathcal{C}_{\mathrm{I}}$ 的 $\langle 100\rangle$ 径向分支或 $\mathcal{C}_{\mathrm{II}}$ 的 $\langle 110\rangle$ 径向分支）时，该一阶线性方程组唯一解出：

$$\frac{\partial \psi}{\partial \theta} = 0, \qquad \frac{\partial \psi}{\partial \phi} = -\cos\theta \quad \Longrightarrow \quad \frac{\partial^2 \psi}{\partial \theta \partial \phi} - \frac{\partial^2 \psi}{\partial \phi \partial \theta} = \sin\theta \neq 0.$$

即球面正高斯曲率 $K_{S^2} > 0$ 直接导致局部可积性处处破缺。这在不依赖 Yavari & Goriely (2021 *JMPS* §7) “主方向继承变形李对称性”先验假设的前提下，严格证毕了局部不存在任何光滑非对称主方向挽救方案；反之，当 $\tau_2(r)\equiv\tau_3(r)$（即 $\mathcal{C}_{\mathrm{II}}$ 的 $\langle 100\rangle/\langle 111\rangle$ 与 $\mathcal{C}_{\mathrm{I}}$ 的 $\langle 111\rangle$）时，任意破坏球对称性的三维非均匀函数 $\psi(R,\Theta,\Phi)$ 均为精确普适解。
