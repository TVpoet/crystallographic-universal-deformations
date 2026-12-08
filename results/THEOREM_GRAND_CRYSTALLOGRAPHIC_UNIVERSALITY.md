# 三维全部 32 晶体点群（11 类 Laue 群）非线性普适变形大统一分类定理

> **项目归档状态**：完整覆盖晶体学全部 **7 大晶系、32 个点群（11 个非线性 Laue 等价类）** 及连续极限群（横观各向同性 $D_{\infty h}$、手性横观各向同性 $C_{\infty h}$、各向同性 $O(3)$），彻底补全 Yavari & Goriely（2021 *JMPS*、2023 *J. Elasticity*、2025 *ARMA*）非线性普适纲领中缺失的 **8 个晶体非线性对称类**（三斜 $C_i$、四方 $C_{4h}/D_{4h}$、三方 $C_{3i}/D_{3d}$、六方 $C_{6h}/D_{6h}$、立方 $T_h/O_h$）。全部结论均通过 `src_symbolic/` 精确符号恒等证明（`= 0` 与精确代数/有理数反例）及 `verification/` 零共享代码三维笛卡尔 115–175 位精度 `mpmath` 双重交叉验真（普适分支与 Table 4 精确比对残差 $< 10^{-45}$）。

---

## 1. 主定理 I（32 晶体点群的非线性 Laue 并合与四重高阶应变分裂）

在一阶简单超弹性 $W = \hat{W}(\tilde{\mathbf{C}})$ 与一阶非线性 Cauchy 弹性 $\tilde{\mathbf{S}} = \hat{\mathbf{S}}(\tilde{\mathbf{C}})$ 中，由于中心反演 $-\mathbf{I}$ 在 $\mathrm{Sym}_3(\mathbb{R})$ 上恒等作用，全部 32 个晶体点群精确并合为 **11 个两两不等价的非线性对称类**（对应 11 个中心对称 Laue 群 $G_{\mathrm{Laue}} = \langle G, -\mathbf{I}\rangle$）。

与线弹性仅有的 **7 类晶体对称性**（计入连续各向同性 $\mathrm{O}(3)$ 共 8 类）相比，**非线性有限变形在四个晶系处发生本质分裂**：

1. **六方晶系脱离横观各向同性（三阶分裂）**：$\mathcal{L}_8\,(C_{6h})$、$\mathcal{L}_9\,(D_{6h})$ 与横观各向同性 $D_{\infty h}$ 在 $\tilde{\mathbf{C}}$ 的一、二次多项式维数同为 `[2, 5]`（线弹性完全简并为 5 模量横观各向同性体），但在**三次项（$d=3$）严格分裂为 `9`（$D_{\infty h}$）vs. `10`（$D_{6h}$，新增 $\operatorname{Re}\eta_2^3$）vs. `12`（$C_{6h}$，新增 $\operatorname{Re}\eta_2^3, \operatorname{Im}\eta_2^3$ 及手性 $\operatorname{Im}(\eta_1^2\bar{\eta}_2)$）**。
2. **立方晶系高低对称分裂（三阶分裂）**：$\mathcal{L}_{10}=\{T,T_h\}$ 与 $\mathcal{L}_{11}=\{T_d,O,O_h\}$ 在 $d=1,2$ 维数同为 `[1, 3]`（线弹性 3 模量完全简并），在 $d=3$ 严格分裂为 `8` vs. `6`。
3. **四方晶系相位锁定分裂**：线弹性中 $\mathcal{L}_4\,(C_{4h})$（7 分量）可通过基面常旋转归并入 $\mathcal{L}_5\,(D_{4h})$（6 模量）；非线性下二次项 $\operatorname{Im}\eta_2^2$ 与三次项 $\operatorname{Im}(\eta_1^2\bar{\eta}_2)$ 相位不可同时消去，$\mathcal{L}_4=\{C_4,S_4,C_{4h}\}$ 与 $\mathcal{L}_5=\{D_4,C_{4v},D_{2d},D_{4h}\}$ 彻底不等价。
4. **三方晶系手性/非镜面分裂**：$\mathcal{L}_6=\{C_3,C_{3i}\}$（无任何二重轴或镜面）与 $\mathcal{L}_7=\{D_3,C_{3v},D_{3d}\}$（含 3 条基面二重轴，如 $\alpha$-石英、方解石、蓝宝石）在非线性普适变形下展现定性相反的存废行为。

---

## 2. 主定理 II（可压缩多晶膨胀与轴向 $c$-轴无展曲/无弯曲准则）

在有限等三轴膨胀 $\mathbf{x} = \lambda\mathbf{R}_0\mathbf{X} + \mathbf{c}$（$\lambda \neq 1$）下：
1. **三维任意多晶取向普适性充要条件**：对任意光滑三维取向场 $\mathbf{Q}(X_1,X_2,X_3)\in \mathrm{SO}(3)$ 恒满足 $\operatorname{div}\boldsymbol{\sigma}\equiv\mathbf{0}$，**当且仅当**材料属于 **5 个立方点群**（$\mathcal{L}_{10}\cup\mathcal{L}_{11}$）或各向同性体。
2. **轴向六类晶系（四方 $C_{4h},D_{4h}$、三方 $C_{3i},D_{3d}$、六方 $C_{6h},D_{6h}$）的向列相平衡律**：由 $C_3,C_4,C_6$ 稳定性，$\tilde{\mathbf{C}}=\lambda^2\mathbf{I}$ 处应力具有轴对称形式 $\boldsymbol{\sigma} = p_0(\lambda)\mathbf{I} + \tau_c(\lambda)\,\mathbf{n}\otimes\mathbf{n}$（其中 $\mathbf{n}=\mathbf{N}_3(\mathbf{X})$ 为主轴场），故：
   - 对固定主轴 $\mathbf{N}_3 = \text{const}$ 叠加**任意三维基面自旋角 $\psi(X_1,X_2,X_3)$**（以及满足无展曲 $\operatorname{div}\mathbf{n}=0$ 且无弯曲 $(\mathbf{n}\cdot\nabla)\mathbf{n}=\mathbf{0}$ 的一维纯胆甾相扭转主轴场），恒精确满足 $\operatorname{div}\boldsymbol{\sigma}\equiv\mathbf{0}$；
   - 一旦主轴场含非零展曲或弯曲（如 $\mathbf{Q}=\mathbf{R}_y(X_1)$，符号散度为 `[8*sin(2*x), 0, 8*cos(2*x)]`），平衡立即破缺。

---

## 3. 主定理 III & IV（不可压缩 Family 1–5 的 $C_2$ 二重轴定理与 $C_{\ge 3}$ 球面曲率定理）

对于任意晶体点群 $G \subset O(3)$，记其中心对称 Laue 闭包群为 $G_{\mathrm{Laue}} = \langle G, -\mathbf{I}\rangle$，其在三维实射影空间 $\mathbb{R}\mathbb{P}^2$（无向晶向集）中的**二重旋转轴集**为 $\mathcal{A}_{2}(G_{\mathrm{Laue}}) = \{\pm\mathbf{d}\in S^2 : \mathbf{R}_{\mathbf{d}}(\pi) \in G_{\mathrm{Laue}}\}$，**三次及以上高次旋转轴集**为 $\mathcal{A}_{\ge 3}(G_{\mathrm{Laue}}) = \{\pm\mathbf{d}\in S^2 : \exists\, n\in\{3,4,6\},\, \mathbf{R}_{\mathbf{d}}(2\pi/n) \in G_{\mathrm{Laue}}\}$：

1. **主定理 III（柱/板变形族 Family 1, 2, 3, 5 的 $C_2$ 轴充要定理）**：
   - Family 1（$\mathbf{d}\parallel\hat{\mathbf{E}}_X$）、Family 2（$\mathbf{d}\parallel\hat{\mathbf{E}}_R$）、Family 3（$\mathbf{d}\parallel\hat{\mathbf{E}}_R$）携带**任意一维光滑 Bouligand/螺旋扭转函数 $\psi(X)$ 或 $\psi(R)$**，以及 Family 5（$\mathbf{d}\parallel\hat{\mathbf{E}}_Z$）携带**任意常数截面角 $\psi_0$** 对该类所有非线性超弹性及 Cauchy 弹性本构普适，**当且仅当 $\pm\mathbf{d} \in \mathcal{A}_{2}(G_{\mathrm{Laue}})$**。
2. **主定理 IV（球壳膨胀/外翻族 Family 4 的 $C_{\ge 3}$ 轴与高斯曲率阻碍充要定理）**：
   - Family 4（球径向 $\mathbf{d}\parallel\hat{\mathbf{E}}_R$）对所有该类非线性超弹性及 Cauchy 弹性本构普适，**当且仅当 $\pm\mathbf{d} \in \mathcal{A}_{\ge 3}(G_{\mathrm{Laue}})$**；此时切平面内**任意破坏球对称性的三维光滑规范角场 $\psi(R,\Theta,\Phi)$** 均精确普适；而一切 $\pm\mathbf{d} \notin \mathcal{A}_{\ge 3}(G_{\mathrm{Laue}})$ 的方向均因切向正应力差 $\tau_2(r)\neq\tau_3(r)$ 触发球面正高斯曲率局部不可积阻碍（$\partial_\theta\psi_\phi - \partial_\phi\psi_\theta = \sin\theta \neq 0$），在任意局部开集上无光滑解。

---

## 4. 全部 32 晶体点群 / 11 类 Laue 群普适变形全景总表

| 编号与 Laue 类 | 所属晶系 | 包含点群（共 32 群） | 诱导阶 $\|\rho\|$ | Molien 维数 $(d=1,2,3)$ | 柱/板族（Fam 1,2,3,5）普适晶向数 $\|\mathcal{A}_2\|$ 及晶向 | 球壳族（Fam 4）普适晶向数 $\|\mathcal{A}_{\ge 3}\|$ 及晶向 | 文献状态 |
| :--- | :--- | :--- | :---: | :---: | :--- | :--- | :---: |
| **$\mathcal{L}_1 (C_i)$** | 三斜 | $C_1, C_i$ | $1$ | $(6, 21, 56)$ | **0**（全部非均匀族无解） | **0**（无解） | **本文首证** |
| **$\mathcal{L}_2 (C_{2h})$** | 单斜 | $C_2, C_s, C_{2h}$ | $2$ | $(4, 13, 32)$ | **1**：独轴 `[001]`（+Bouligand $\psi$） | **0**（无解） | Yavari 2021 + 本文扩充 $\psi$ |
| **$\mathcal{L}_3 (D_{2h})$** | 正交 | $D_2, C_{2v}, D_{2h}$ | $4$ | $(3, 9, 20)$ | **3**：`[100], [010], [001]` | **0**（无解） | Yavari 2021 + 本文扩充 $\psi$ |
| **$\mathcal{L}_4 (C_{4h})$** | 低对称四方 | $C_4, S_4, C_{4h}$ | $4$ | $(2, 7, 16)$ | **1**：仅 $c$-轴 `[001]`（基面全禁戒） | **1**：仅 $c$-轴 `[001]`（+$3\text{D}\,\psi$） | **本文首证** |
| **$\mathcal{L}_5 (D_{4h})$** | 高对称四方 | $D_4, C_{4v}, D_{2d}, D_{4h}$ | $8$ | $(2, 6, 12)$ | **5**：`[001]` + 2条`<100>` + 2条`<110>` | **1**：仅 $c$-轴 `[001]`（+$3\text{D}\,\psi$） | **本文首证** |
| **$\mathcal{L}_6 (C_{3i})$** | **低对称三方** | $C_3, C_{3i}(=S_6)$ | $3$ | $(2, 7, 20)$ | **0（柱/板非均匀族全部覆灭！）** | **1：仅 `[0001]` 存活（反常反转！）** | **本文首证** |
| **$\mathcal{L}_7 (D_{3d})$** | 高对称三方 | $D_3, C_{3v}, D_{3d}$ | $6$ | $(2, 6, 14)$ | **3**：3条基面 $C_2$ 轴（**`[0001]` 禁戒！**） | **1**：仅 `[0001]`（基面全禁戒） | **本文首证** |
| **$\mathcal{L}_8 (C_{6h})$** | 低对称六方 | $C_6, C_{3h}, C_{6h}$ | $6$ | $(2, 5, \mathbf{12})$ | **1**：仅 `[0001]`（三阶破缺基面 TI） | **1**：仅 `[0001]`（+$3\text{D}\,\psi$） | **本文首证** |
| **$\mathcal{L}_9 (D_{6h})$** | 高对称六方 | $D_6, C_{6v}, D_{3h}, D_{6h}$ | $12$ | $(2, 5, \mathbf{10})$ | **7**：`[0001]` + 6条基面离散 $C_2$ 轴（$30^\circ$间隔） | **1**：仅 `[0001]`（+$3\text{D}\,\psi$） | **本文首证** |
| **$\mathcal{L}_{10} (T_h)$** | 低对称立方 | $T, T_h$ | $12$ | $(1, 3, \mathbf{8})$ | **3**：3条 `<100>`（`<110>, <111>` 禁戒） | **4**：仅 4条 `<111>`（`<100>` 禁戒！） | **本文首证** |
| **$\mathcal{L}_{11} (O_h)$** | 高对称立方 | $T_d, O, O_h$ | $24$ | $(1, 3, \mathbf{6})$ | **9**：3条 `<100>` + 6条 `<110>` | **7**：3条 `<100>` + 4条 `<111>` | **本文首证** |
| *$D_{\infty h}$（对比）* | *横观各向同性* | *连续纤维群 $O(2)\times\mathbb{Z}_2$* | $\infty$ | $(2, 5, \mathbf{9})$ | $\infty$：`[0001]` + 基面任意连续方向 | **1**：`[0001]` | Yavari 2021 |
| *$O(3)$（对比）* | *各向同性* | *连续正交群 $SO(3), O(3)$* | $\infty$ | $(1, 2, 3)$ | $\infty$：三维空间任意方向 | $\infty$：三维空间任意方向 | Ericksen 1954 |

### 三大标志性物理新效应强调
1. **低对称三方晶系 $\mathcal{L}_6 = \{C_3, C_{3i}\}$（如白云石 $\mathrm{CaMg(CO_3)_2}$、钛铁矿 $\mathrm{FeTiO_3}$）的“几何曲率反常反转”**：群阶高于单斜群 $C_{2h}$，却因缺乏二重轴导致平面/柱面弯曲拉伸变形（Family 1, 2, 3, 5）**在所有晶向上全军覆没**，唯独正曲率球壳膨胀/外翻（Family 4，单斜与正交晶系均无解）在三重轴 `[0001]` 上**完美存活**。
2. **高对称三方晶系 $\mathcal{L}_7 = \{D_3, C_{3v}, D_{3d}\}$（$\alpha$-石英、方解石、蓝宝石）的正交分裂**：球壳膨胀（Family 4）**仅允许主轴 `[0001]`**，而柱/板变形（Family 1, 2, 3, 5）**禁止主轴 `[0001]`、仅允许垂直于主轴的 3 条基面二重轴**，两类几何的普适晶向集严格正交不交（$\mathcal{A}_2 \cap \mathcal{A}_{\ge 3} = \varnothing$）。
3. **六方晶系（石墨烯/蜂窝超材料、镁、钛、氮化镓）对横观各向同性的三阶非线性破缺**：线弹性把六方晶系完全等同于横观各向同性体（基面连续旋转不变）；在有限变形三阶应变能（$\operatorname{Re}\eta_2^3$ 与 $\operatorname{Im}\eta_2^3$）作用下，连续圆周对称塌缩为 $D_{6h}$ 的 **6 个 $30^\circ$ 离散共振方向**（有理反例旋度 `97609941/62500`）或在 $C_{6h}$ 中彻底消失。


---

## 5. 主定理 V（二阶应变梯度与手性尺度破缺定理：32 点群完全退简并）

在一阶简单弹性理论 $W = \hat{W}(\tilde{\mathbf{C}})$ 中，中心反演 $-\mathbf{I}$ 恒等作用导致全部 32 个点群并合为 11 个 Laue 类（手性点群如 Gyroid $O$、石英 $D_3$ 与中心对称群 $O_h, D_{3d}$ 及非中心对称压电型点群 $T_d$ 简并）。引入表征晶格单胞特征尺度 $\ell > 0$ 的**二阶应变梯度超弹性** $W = \hat{W}(\tilde{\mathbf{C}}, \ell\tilde{\mathbf{G}})$（其中 $\tilde{G}_{abc} = Q_{ia}Q_{jb}Q_{kc}\,\partial C_{ij}/\partial X_k$ 在 $-\mathbf{I}$ 下反号 $\tilde{\mathbf{G}}\mapsto -\tilde{\mathbf{G}}$），严格证出以下三条尺度破缺定理：

1. **Laue 简并的完全解除（`7 -> 11 -> 32` 忠实表示定理）**：在 24 维运动学空间 $\mathrm{Sym}_3 \oplus \mathcal{G}_3$ 上，全部 32 个晶体点群诱导的矩阵群阶数与其三维正交点群阶数严格相等且两两互异，形成三级晶体弹性对称性阶梯：**线弹性（7 类晶体对称性；含各向同性 $\mathrm{O}(3)$ 为 8 类）$\to$ 一阶非线性弹性（11 个晶体 Laue 类；含连续群 $C_{\infty h},D_{\infty h},\mathrm{O}(3)$ 为 14 类）$\to$ 二阶应变梯度非线性弹性（全部 32 类晶体点群）**。
2. **手性赝标量与圆管扭转（Family 3）正反整流效应（区分手性 Gyroid $O$ / 石英 $D_3$ / $SO(3)$ 与 $O_h$ / $D_{3d}$）**：
   - 手性耦合不变量 $\mathcal{J}_{\mathrm{chir}}(\tilde{\mathbf{C}}, \tilde{\mathbf{G}}) = \epsilon_{abd}\tilde{C}_{bc}\tilde{G}_{cda}$ 在全部 **11 个纯旋转手性（对映体）点群** $\{C_1, C_2, D_2, C_4, D_4, C_3, D_3, C_6, D_6, T, O\}$ 及手性各向同性 $SO(3)$ 中严格不变，而在其余 21 个含镜面或反演中心的点群中严格禁戒。
   - 在不可压缩圆管拉伸-扭转变形（Family 3：$r = R/\sqrt{\lambda_z},\; \theta = \Theta + D Z,\; z = \lambda_z Z$）下，精确求得 $\mathcal{J}_{\mathrm{chir}} = \frac{2D(1-\lambda_z^3)}{\lambda_z^2}$；代入四阶 Toupin 超应力平衡算子 $\mathbf{b} = \operatorname{Div}_{\mathbf{X}}(\partial W/\partial\mathbf{F} - \operatorname{Div}_{\mathbf{X}}\,\partial W/\partial\nabla\mathbf{F})$，证出拉回旋度 $\operatorname{curl}_{\mathbf{X}}(\mathbf{F}^T\mathbf{b}) \equiv \mathbf{0}$——即**圆管拉伸扭转在手性固体中依然保持严格普适**，但同时涌现**线性拉-扭自发耦合**与**奇次扭转径向压差整流效应**（对 $W = \chi\ell I_1\mathcal{J}_{\mathrm{chir}}$，$\mathbf{q}(+D) - \mathbf{q}(-D) = [8\chi\ell D^3 X_1/\lambda_z^3,\; 8\chi\ell D^3 X_2/\lambda_z^3,\; 0]^T \neq \mathbf{0}$，顺螺旋拧与逆螺旋拧产生相反径向压差修正，而 $O_h$ 严格正反对称）。
3. **非中心对称四面体群 $T_d$ 的球壳破缺（区分 $T_d$ 与 $O, O_h$）**：压电型四面体点群 $T_d$（如闪锌矿 $\mathrm{ZnS}$、砷化镓 $\mathrm{GaAs}$）虽不含手性项 $\mathcal{J}_{\mathrm{chir}}$，但独有极性应变梯度不变量 $W_{T_d} = \tilde{C}_{23}\tilde{G}_{111} + \tilde{C}_{31}\tilde{G}_{222} + \tilde{C}_{12}\tilde{G}_{333}$（在 $O$ 与 $O_h$ 中禁戒），使原本在一阶理论中普适的 `[001]`-径向球壳膨胀（Family 4）产生非零超应力旋度（在有理测试点 $\mathbf{X}=(9/25, 12/25, 4/5), A=7$ 处精确有理旋度为 `[-21/20, -7/5, -7/8] != 0`），从而将同一 Laue 类 $\mathcal{L}_{11}=\{T_d, O, O_h\}$ 内的三个点群在宏观力学响应上彻底分离。
