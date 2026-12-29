# **论文审稿意见**

**论文题目：** *Quantifying Blur Preference in Diffusion Priors: Spectral Characterization and an Exploratory Analysis of Blind Image Deconvolution*

**总体建议：**

Major Revision（大修）



我从研究创新性、理论推导、实验设计、统计可靠性、结果解释、可重复性及论文写作几个方面进行了审查，并检查了论文中的主要公式、表格和图1–图3。

我的总体判断是：

**这是一篇有一定研究价值、实验工作量较大、作者对研究局限性比较诚实的论文。但是，现有证据尚不足以充分支撑其关于谱曲线预测能力和跨场景泛化能力的核心结论。尤其是最终测试样本数量、真实图像上的验证范围，以及当前版本的代码和数据归档问题，需要认真解决。**

我不建议直接拒稿，但也不建议以目前版本接收。

## **一、论文主要内容与创新性评价**

### **1. 研究内容**

论文研究的是扩散模型图像先验中的一个现象：同一张图像经过模糊处理后，其在扩散模型噪声边缘分布中的概率密度可能反而高于原始清晰图像。

作者定义：

\\[ \Lambda(t,u)=\log p_t(h\*x)-\log p_t(x) \\]

其中，\\(t\\) 为扩散噪声水平，\\(h\\) 为模糊算子，\\(u\\) 是模糊算子的平均保留频谱功率。

论文主要开展了四方面工作：

1. 在 EDM/FFHQ-64 模型上研究模糊偏好随频谱衰减程度的变化。
2. 提出经验性的谱曲线模型：

\\[ \bar{\Lambda}(u) \approx M(\text{shape})u^{b\_\infty} \exp\left(\frac{A}{q}u^q\right) \\]

3. 使用 NCSN++、ADM 等不同扩散模型进行有限的交叉验证。
4. 将研究结果用于探索盲图像去卷积中的算子选择问题。

其中，作者报告在100张BSDS真实图像的800个低噪声图像—模糊核组合中，所有组合都表现为正的模糊偏好。

对于谱曲线预测，作者报告四个独立构造的最终测试形状具有1.786%的相对RMSE。

这些工作形成了一套相对完整的实验框架。

main(20261224-002842).pdf



### **2. 创新性评价**

我认为论文的创新性属于**中等，主要是实验性和定量分析方面的创新**。

需要明确区分三个层次：

| 研究内容             | 创新性评价       |
| ---------------- | ----------- |
| 扩散先验偏好模糊图像的现象    | 已有研究，不是本文首创 |
| 建立统一的频谱坐标及配对密度测量 | 有一定方法学价值    |
| 提出积分形式的经验谱曲线模型   | 有一定创新性      |
| 对未见频谱形状进行单点校准预测  | 是论文较有价值的贡献  |
| 将模糊偏好用于盲去卷积      | 目前属于初步探索    |

作者没有将已有现象包装成自己的原创发现，这一点值得肯定。

但是，本文真正需要证明的不是模糊偏好是否存在，而是：

**所提出的谱曲线模型是否具有超越当前实验数据和人为构造频谱形状的预测能力。**

这是我审稿时最关注的问题。

# **二、主要问题（Major Comments）**

以下问题是我认为影响论文能否接收的关键问题。

## **1. 主要谱曲线模型缺乏充分的真实图像验证**

这是我认为论文最重要的实验问题。

从论文实验设计看：

- 主要谱曲线拟合使用的是120张由EDM/FFHQ-64生成的图像。
- 100张BSDS真实图像主要用于验证密度偏好的正负号。
- NCSN++实验虽然使用100张真实FFHQ图像，但作者明确承认这些图像属于训练分布，并不是独立的held-out测试集。
- ADM实验使用构造的连续VP-ODE代理，其架构、训练数据、条件设置和分辨率同时发生变化。

这里存在一个需要解决的问题：

作者验证了真实图像上存在模糊偏好，却没有充分证明所提出的定量谱曲线模型同样能够准确描述独立真实图像上的谱曲线。

这两件事情并不等价。

例如，BSDS实验目前能够支持：

\\[ \Lambda(t,u)>0 \\]

但不能直接支持：

\\[ \bar{\Lambda}(u) \approx M(\text{shape})u^{b\_\infty} \exp\left(\frac{A}{q}u^q\right) \\]

在真实自然图像上的预测误差也能够保持在较低水平。

**建议作者补充以下实验：**

1. 在100张BSDS图像上直接进行完整的谱曲线测量。
2. 使用部分真实图像拟合参数，在剩余图像上预测曲线。
3. 对不同类型的自然图像分别进行验证。
4. 明确区分模型生成图像上的规律与真实图像上的规律。

如果暂时无法完成这些实验，建议明显收缩论文中有关真实图像谱规律的结论。

## **2. 最终测试形状数量过少，1.786%的预测误差可能被高估其普遍性**

这是第二个关键问题。

论文在Section V中提出一个比较有意思的预测协议：

- 使用七个参考形状学习共享指数。
- 对未知形状只测量一个校准点。
- 预测该形状剩余的谱曲线点。

这个设计本身是合理的。

但是，最终独立测试只使用四种人为构造的频谱形状：

- R4C：cosine-power
- R4E：exponential-rational
- R4G：Gompertz
- R4S：compact smoothstep

每个形状只有一个校准点，之后预测其他点。

论文报告：

\\[ \text{Relative RMSE}=1.786\\% \\]

这个结果看起来非常好，但我认为仍然存在两个问题。

**第一，独立测试的形状数量只有四个。**

四种人为构造的谱形状还不足以证明模型可以推广到一般的未知模糊核。

**第二，误差置信区间主要反映图像抽样的不确定性。**

作者已经明确说明，bootstrap置信区间没有覆盖形状总体和全部数值估计不确定性。这意味着1.786%不能直接理解为对任意新模糊核的预测精度。

建议：

- 增加更多独立测试的模糊核形状。
- 引入真实光学PSF、运动模糊及非径向各向异性谱形状。
- 按模糊核形状进行分组交叉验证。
- 报告形状层面的误差分布，而不仅仅是图像层面的bootstrap结果。

我建议作者将1.786%的结果表述为：

在当前四种独立构造的测试形状和指定校准协议下，模型取得的经验预测误差。

不宜将其泛化为普遍的预测性能。

## **3. 频谱坐标&#x20;**\\(u\\)**&#x20;的定义需要进一步论证**

论文使用：

\\[ u=\langle | \hat h(f)|^2\rangle_R \\]

这里的 \\(R\\) 是64×33的非冗余rFFT频谱网格。

作者特别指出，这不是一般意义上的Parseval能量比，而是对rFFT网格进行不加权平均。

同时定义了完整频谱坐标：

\\[ u\_{\mathrm{full}} = \frac{\sum\_{f\in R}c_f|\hat h(f)|^2} {\sum\_{f\in R}c_f} \\]

作者报告，两种坐标在八个参考核上的差异为0.0015–0.0085。

这里我的问题是：

**为什么使用非冗余rFFT网格的简单平均，而不是完整频谱的共轭加权平均？**

对于各向同性模糊，这种差异可能比较小；但对于非径向、各向异性的频谱，权重方式可能会改变不同算子之间的匹配关系。

论文的主要结论高度依赖这个坐标，因此建议：

1. 使用 \\(u\_{\mathrm{full}}\\) 重新拟合主要谱曲线。
2. 比较两种坐标下的参数变化。
3. 比较两种坐标下的预测误差。
4. 讨论这种坐标定义是否能够推广至其他分辨率。

另外，论文通过零相位频谱构造控制路径。这些算子虽然能够控制频谱衰减，但其空间域响应可能具有负旁瓣和全图像支持，并不等同于通常意义上的物理模糊核。

作者已经对此有所说明，但建议进一步区分：

- 真实物理模糊核实验；
- 人为构造的频谱控制算子实验。

避免让读者将两种实验结果理解为完全等价。

## **4. 盲去卷积实验目前不足以支撑有实质意义的算法结论**

论文Section VII的处理比较谨慎，但我认为该部分的实验说服力仍然不足。

首先，PnP实验采用21个模糊强度的离散网格，并经过有限次数的迭代。作者自己也承认，得到的是网格上的最低目标值，不是经过认证的profile-MAP解。

其次，直接梯度优化存在比较明显的问题：

- 16个最佳profile全部选择了 \\(\theta=0\\)。
- 部分优化图像的像素绝对值达到1.752，超出了原始图像的[-1,1]范围。
- 最大梯度RMS达到0.472。
- 作者没有给出全局最优性保证。

这些结果说明优化过程尚未充分收敛，也可能存在图像变量与模糊参数之间的边界或退化问题。

尤其值得关注的是：

如果图像变量不施加合理的取值约束，优化过程可能利用图像变量本身吸收模糊核变化，导致模糊参数的选择失去明确的物理意义。

建议作者考虑：

1. 增加图像变量的合理取值约束。
2. 明确优化停止标准。
3. 增加不同初始化下的收敛分析。
4. 对比不同参数约束和优化器的结果。

如果无法完成这些实验，我建议将Section VII明确定位为数值现象观察，而不是关于扩散先验导致盲去卷积偏差的实验证据。

## **5. 当前论文版本的可重复性存在实质性缺口**

这是一个比较严重的问题。

论文Data and Code Availability部分明确说明：

之前的Zenodo v1.0.1归档对应review-2阶段，并不覆盖当前review-4实验，需要后续发布新的归档。

论文虽然提及当前的 `review4_repro_manifest.json`，但我进一步检查了作者的公开GitHub仓库。

目前仓库首页README仍然指向：

- `review2_repro_manifest.json`
- `analyze_review2.py`
- `review2_environment.txt`

而不是当前论文对应的完整复现实验流程。仓库页面也没有展示当前版本的正式Release。

相关页面：[作者公开GitHub仓库](https://github.com/BinNong/diffusion-blur-preference?utm_source=chatgpt.com)。

[image](https://www.google.com/s2/favicons?domain=https://github.com\&sz=32)

GitHub



这与论文声称当前版本已经具有完整复现材料的表述不完全一致。

建议作者在正式接收之前提供：

- 当前版本的不可变代码归档。
- 与论文所有实验对应的原始结果。
- 完整的模型版本和权重SHA-256。
- 实验环境及依赖版本。
- 完整运行命令。
- NCSN++、BSDS及blind deconvolution相关原始数据。
- 论文中引用的Supplementary Material。

尤其是作者在文中承认存在13个脚本的半像素错误，并进行了修正。

因此，这些修正是否能够通过独立运行复现，应该得到充分验证。

**在当前研究中，可重复性不是附加要求，而是支撑核心定量结论的重要组成部分。**

## **6. 谱形状描述符的统计分析还需要加强**

Table VII使用14种形状分析若干谱描述符与 \\(\log M\\) 的相关关系。

其中：

| 描述符                 | Spearman相关系数 |
| ------------------- | ------------ |
| Transition width    | 0.8681       |
| Width/dynamic range | 0.8549       |
| Passband            | -0.8805      |
| Radial centroid     | -0.5165      |
| RMS anisotropy      | -0.3275      |

这些结果有一定启发性。

但是，样本量只有14种形状，同时进行了多个统计检验，作者报告的置换检验p值没有进行多重比较校正。

建议：

- 使用Holm或其他合理的方法进行多重检验校正。
- 提供各描述符的明确数学定义。
- 进一步说明leave-one-kernel-category-out验证的实施方式。
- 避免对小样本相关性结果作因果性解释。

我认为这一部分可以作为探索性结果保留，但不应将其作为已经确定的统一形状机制。

# **三、次要问题（Minor Comments）**

以下问题不会单独决定论文是否接收，但建议修改。

**1. 参考文献[10]需要更新。**

这是一个明确的文献引用问题。

论文将Nguyen等人的工作列为2025年的arXiv预印本，并写明尚未找到正式发表的期刊。

但截至2026年12月24日，该工作已经正式发表于：

*SIAM Journal on Imaging Sciences*, Volume 19, Issue 4, December 2026, pp. 2670–2700.

DOI: 10.1137/26M1856330。

[image](https://www.google.com/s2/favicons?domain=https://epubs.siam.org\&sz=32)

epubs.siam.org



而当前PDF的生成日期是2026年12月23日。因此，作者应该更新参考文献，并基于正式发表的版本重新检查相关工作之间的创新性边界。

**2. 建议进一步解释不同实验数据集之间的关系。**

目前论文涉及EDM、NCSN++、ADM、FFHQ、AFHQv2和BSDS等多个数据来源。

建议增加一张实验流程图，清楚标明：

- 训练参考形状；
- 模型选择验证形状；
- 最终测试形状；
- 训练分布图像；
- 真实自然图像。

这样可以显著提高实验设计的透明度。

**3. 需要给出相对RMSE的完整数学定义。**

特别是多个形状、多个频谱点同时参与计算时，应说明误差如何归一化和汇总。

**4. 论文部分图表和文字可以进一步精简。**

目前论文对于实验边界和局限性的反复说明较多。虽然体现了作者的严谨态度，但也在一定程度上影响阅读流畅性。

建议适当整合重复内容。

# **四、论文的主要优点**

上述问题比较多，但我认为这篇论文并不是一篇质量较差的工作。它有以下值得肯定的地方。

**第一，研究问题明确。**

作者没有重新声称发现扩散模型的模糊偏好，而是将重点转向定量测量和预测。

**第二，数学定义比较规范。**

尤其是区分rFFT坐标与完整频谱坐标、区分清晰图像先验与含噪边缘分布，以及区分配对密度偏好与后验中的算子偏差，这些处理是合理的。

**第三，数值误差分析比较认真。**

作者并没有简单地把Hutchinson估计误差、图像抽样误差和ODE积分误差混在一起，而是分别分析了它们。

**第四，实验结论相对克制。**

特别是在盲去卷积部分，作者没有把有限迭代得到的最低目标值描述成全局最优解，也没有声称取得了PSNR或SSIM提升。

**第五，直接积分拟合比先数值求导再拟合更加合理。**

这是论文比较值得保留的技术改进。直接拟合积分后的曲线，能够减少对数值微分和端点噪声的敏感性。

# **五、审稿评分**

以下是我按照常见SCI期刊或计算机视觉、图像处理类会议的审稿维度给出的主观评分。

| 评价维度  | 评分（5分制） | 评价             |
| ----- | ------- | -------------- |
| 研究意义  | 4.0     | 问题有研究价值        |
| 创新性   | 3.0     | 主要是定量刻画和经验模型   |
| 理论严谨性 | 3.5     | 基本推导合理，机制尚未建立  |
| 实验充分性 | 2.5     | 实验较多，但独立泛化证据不足 |
| 统计可靠性 | 3.0     | 有误差分析，形状样本偏少   |
| 可重复性  | 2.0     | 当前版本归档尚未充分对应   |
| 写作质量  | 4.0     | 结构完整，边界意识较好    |

**最终审稿建议**

# **Major Revision**

不建议当前版本直接接收。若作者无法解决当前版本复现材料与实际结果不匹配的问题，则建议拒稿。

# **六、可以直接提交给期刊的总体审稿意见**

下面是我建议采用的正式审稿结论，经过适当压缩，可直接作为Reviewer Comments的主体。

### Overall Assessment

This manuscript investigates the blur preference phenomenon in diffusion priors through a paired log-density measurement and proposes an empirical spectral scaling model. The authors conduct extensive numerical experiments using EDM, NCSN++, and ADM-based models, as well as synthetic and real natural images.

The paper has several positive aspects. In particular, the distinction between the empirical spectral coordinate and the full-spectrum coordinate is carefully discussed. The authors also make a commendable effort to separate image-sampling uncertainty, Hutchinson trace-estimation variability, and numerical integration errors. The direct integrated-curve fitting strategy is a reasonable improvement over fitting a differentiated numerical curve.

However, several important issues remain before the manuscript can be considered for publication.

First, the generalization evidence for the proposed spectral scaling model is still limited. The main characterization relies primarily on generated FFHQ images, while the BSDS experiments mainly establish the positivity of the paired density contrast rather than the accuracy of the proposed scaling law on real natural images. The NCSN++ experiments also use training-distribution FFHQ images rather than a genuinely held-out dataset.

Second, the final shape-prediction experiment involves only four independently constructed test profiles, each calibrated using a single measurement. Although the reported relative RMSE of 1.786% is encouraging, the current evidence is insufficient to establish broad generalization to arbitrary blur profiles. The reported bootstrap intervals mainly characterize image-sampling uncertainty and do not fully account for shape-population uncertainty.

Third, the definition of the retained spectral power coordinate deserves further sensitivity analysis. The manuscript uses an unweighted average over the non-redundant rFFT grid rather than the conjugate-weighted full-spectrum average. The robustness of the fitted parameters and prediction errors to this coordinate choice should be demonstrated.

Fourth, the blind-deconvolution experiments are preliminary. The PnP results are based on discrete grid minima rather than certified profile minima. In the direct optimization experiments, all selected profiles choose the zero-blur boundary, while the optimized image variables can exceed the original intensity range. These observations warrant more careful interpretation and should not be regarded as evidence of a general operator-estimation bias.

Fifth, reproducibility requires attention. The manuscript states that the previously archived Zenodo release does not cover the current experimental version. The public repository README also continues to direct users to the review-2 reproduction manifest. A complete, immutable archive corresponding to the submitted manuscript, including the relevant raw results, configurations, scripts, and environment information, is necessary.

Finally, the related-work discussion and reference [10] should be updated to reflect its publication in the SIAM Journal on Imaging Sciences in December 2026.

Overall, I consider the manuscript potentially valuable as an empirical study of diffusion-prior blur preference and spectral characterization. Nevertheless, the current evidence does not yet fully support the breadth of the generalization claims. I recommend **Major Revision**, with particular emphasis on independent validation, statistical interpretation, and reproducibility.

## **七、我的最终判断**

我认为这篇论文最值得保留和发展的部分，是：

**用统一的频谱坐标刻画扩散先验的模糊偏好，并通过单点校准预测未知谱形状的密度曲线。**

这比盲目提出一个新的去卷积算法更具有研究上的连续性。

但目前论文有一个明显的证据结构问题：

**论文已经较充分证明的内容**

较充分

低噪声下部分真实图像上的模糊偏好确实存在

**有初步证据，但尚需加强的内容**

需加强

经验谱曲线能够预测未见过的频谱形状

**目前尚未充分证明的内容**

不足

该规律对一般真实模糊核、跨数据集和实际盲去卷积具有普遍适用性

**一句话总结：这篇论文有发表潜力，但应当作为一篇以实证定量分析为核心的论文来评价，而不能把有限的实验结果提升为具有普遍意义的扩散先验理论或盲去卷积结论。**

我最建议优先要求作者解决的是第1、2、5项：真实图像验证、独立形状泛化、完整版本复现。这三项比单纯增加几组实验或者润色公式更重要。