第三轮审稿意见：最新修订稿再审
审稿论文： Quantifying Blur Preference in Diffusion Priors: Spectral Characterization and an Exploratory Analysis of Blind Image Deconvolution

本轮审阅版本： 2026年12月29日上传的15页PDF。

总体评价：明显改善
 建议：Minor Revision（小修）

这次修订稿我重新检查了摘要、数学模型、真实图像实验、空间PSF实验、统计结果、图表以及代码可用性。

我的判断与上一轮有所不同：

这一次，作者终于补齐了上一轮要求的核心实验结果，并且对实验失败的情况也进行了如实报告。论文的科学论证已经形成相对完整的闭环。

我认为论文现在已经基本达到可发表的学术水平。剩余问题主要集中在统计解释、实验细节和公开复现材料，而不是核心研究思路存在根本性缺陷。
一、上一轮主要问题的解决情况
审稿问题	最新修改	本轮判断
真实图像上的谱曲线验证不足	新增BSDS、CIFAR-10完整留出实验	已解决
跨数据集泛化证据不足	新增双向指数迁移实验	基本解决
物理模糊核验证不足	新增8种直接空间PSF实验	已补充，得到重要负结果
rFFT与full-grid坐标合理性	新增两种坐标下的重新拟合	已解决
多重假设检验	新增Holm校正	已解决
盲去卷积部分存在过度解释	明确为探索性数值分析	已解决
代码和数据的公开复现	提供本地候选归档，尚未公开正式版本	部分解决
我认为这次最重要的变化是：作者没有为了获得漂亮的实验结果而回避模型失效的情况，而是把失效实验纳入了论文的核心结论。

这对论文可信度有积极作用。
二、核心实验结果重新评价
1. 真实图像上的预测实验：基本达到审稿要求
这是上一轮我最希望作者补充的实验。

本轮第8–10页终于给出了实际结果。

实验采用：
- 100张BSDS真实图像；
- 100张CIFAR-10真实测试图像；
- 每组50张拟合、50张测试；
- 七种参考频谱形状学习共享指数；
- 每个目标形状使用拟合图像均值提供一个校准值；
- 测试图像完全不参与指数拟合和校准。
第9页 Table VIII：真实图像留出预测结果
指数来源	测试数据	rFFT预测误差
BSDS	BSDS	1.968%
CIFAR-10	CIFAR-10	4.085%
CIFAR-10	BSDS	2.594%
BSDS	CIFAR-10	4.004%
这些结果说明：

第一，经验曲线不仅适用于EDM生成的人脸图像，也能描述一定范围内的真实自然图像平均曲线。

第二，跨数据集传递共享指数具有一定可行性。

第三，CIFAR-10上的误差更大，说明训练分布与测试图像分布之间的差异会影响预测性能。

作者还明确说明，跨数据集迁移仍然需要目标数据集的一个拟合图像均值作为校准值。因此，这不是无校准的零样本预测。

这个区别处理得正确。

main(20261229-021238).pdf
 
本轮评价：基本满足要求
仍然有一个统计问题
CIFAR-10主实验的预测误差是4.085%，但作者新增的五次类别分层划分结果为1.362%–2.687%。

也就是说，原先指定的主划分误差反而高于另外五次划分的结果。

作者对此没有隐瞒，而是将其解释为数据划分敏感性。

我认可这种处理态度，但建议进一步报告五次划分的具体误差，而不只是提供最大值和最小值。

另外，作者应当说明：
- 五次划分的均值和标准差；
- 五次划分与主划分的关系；
- 是否存在图像重复进入不同划分的情况。
这些划分使用的是同一批100张图像，并非五组额外独立数据。

不需要为了这一点重新开展大量实验，但应当避免将这五次结果当成独立数据集上的重复验证。
2. 直接空间PSF实验：这是本次修订中最有价值的新增内容
上一轮我曾经指出，作者以前使用的零相位频谱算子不能完全代表真实空间模糊核。

本轮作者增加了八种非负空间PSF，并进行了直接实验。

第11页 Table X：直接空间PSF预测误差
空间PSF	固定指数预测误差	类别留出预测误差
R5MO	75.059%	43.129%
R5MA	76.178%	44.045%
R5GA	82.111%	43.815%
R5DO	120.183%	68.059%
R5DE	86.484%	48.845%
R5ML	97.052%	57.995%
R5MD	71.379%	38.039%
R5AO	79.622%	43.036%
更重要的是：
- 固定共享指数下的rFFT总体预测误差为86.004%。
- 23种形状的类别留出交叉验证总体误差为31.130%。
- 八种直接PSF在类别留出实验中的误差仍然达到38.039%–68.059%。
这说明，原有经验指数不能直接推广到这些非负空间PSF。


这里我特别肯定作者的一点：

作者没有把失败结果解释成异常值，也没有简单剔除表现不好的物理核，而是将其作为经验模型适用边界的证据。

这使论文从单纯报告一个高精度拟合模型，转变成一项具有可检验适用范围的实证研究。

main(20261229-021238).pdf
 main(20261229-021238).pdf

不过，还有一个需要说明的技术细节：

Figure 6明确使用未修改的63×63空间核，而图像分辨率为64×64，采用循环卷积。

这种核的空间支持几乎覆盖整幅图像。因此，当前负结果应严格理解为：在所测试的空间核和循环卷积条件下，共享指数预测失效。

建议作者补充更明确的PSF参数，包括核的定义、归一化、尺度参数及边界处理，并避免把这一结果泛化到所有实际光学PSF。

另外，R5DO和R5DE使用两个相邻测量点插值得到校准值，而不是直接测量一个校准点。作者已经在Table X中注明，建议Figure 6的图例也明确区分，避免读者误解为所有PSF严格采用相同的单点测量协议。

本条意见总体满意，不需要作者改变负结果，只需要进一步明确实验边界。
3. rFFT与Full-grid比较：修改合理
第8页Table VI继续保留两种频谱坐标的对比。

最新结果显示：
指标	rFFT	Full-grid
Dense log RMSE	0.018694	0.018899
验证形状误差	1.466%	1.538%
最终测试形状误差	1.786%	1.940%
两种坐标的结果差异不大。

作者也明确说明，选择rFFT主要是为了保持原实验定义，而不是因为事后发现它有更好的预测精度。

这种处理具有合理性。

我不再要求作者增加新的频谱坐标实验。
三、理论、统计和写作方面的剩余问题
4. Bootstrap置信区间需要明确适用范围
第9页Table VIII采用2000次图像级bootstrap。

作者明确指出，bootstrap时固定共享指数和拟合图像的校准值，只对50张测试图像重新抽样。

因此，得到的95%置信区间反映的是：

在当前拟合指数和校准值固定条件下，测试图像抽样引起的不确定性。

它不包含拟合图像引起的指数估计误差、校准值估计误差，也不包含完整的Hutchinson随机迹估计误差。

作者已经在表注中披露这一点，我认为是正确的。

但建议进一步提供一个完整流程的敏感性分析：

同时重新抽样拟合图像和测试图像，重新拟合共享指数、重新计算校准值，再计算预测误差。

这样可以获得更全面的泛化不确定性。

若计算成本较高，可以将其作为补充材料中的敏感性结果，而不必取代当前主要实验。
5. 直接空间PSF的实验定义需要进一步规范
建议补充一个简明表格，列出八种空间PSF：
项目	需要明确的信息
核类型	Moffat、Gaussian、Defocus、Motion、Airy等
核尺寸	63×63
归一化	是否满足核元素和为1
各向异性	长短轴及方向参数
运动模糊	运动方向、长度和轨迹
边界处理	Circular convolution
尺度选择	六种尺度如何确定
这些细节有助于后续研究者复现实验，也有助于判断预测误差究竟来自谱形状差异、空间支持范围还是边界处理。

如果这些内容已经放在Supplementary Material中，只需确认补充文件与主文同时提交。
6. 结论的适用范围需要继续保持克制
我认为作者目前的结论方向正确：

经验模型适用于部分正值、平滑、零相位频谱形状的条件性曲线预测，但不适用于一般物理空间PSF。

建议保留这个边界。

尤其不要将1.466%、1.786%等结果表述成对任意模糊核都有的预测准确率。

这项研究真正的学术价值在于：
- 建立配对密度测量；
- 提供可重复的频谱参数化描述；
- 通过独立图像验证条件性预测；
- 通过空间PSF实验明确模型失效的范围。
不需要再额外强调其具有普遍的盲去卷积算法价值。
四、仍然没有解决的问题：公开代码归档
接收前必须处理
这是我本轮唯一认为需要作为接收条件的实质性问题。

第14页Data and Code Availability明确说明：
- 已有Zenodo v1.0.1只覆盖review-2版本；
- 当前版本有新的本地候选压缩包；
- 新版manifest记录了源代码、原始数据、PSF配置及哈希；
- 当前版本的正式GitHub Release和Zenodo归档尚未发布。
main(20261229-021238).pdf
我再次检查了作者的公开仓库：
作者GitHub仓库GitHub Releases页面截至2026年12月29日，我能够核实到的公开README仍指向review-2的manifest和运行脚本，Release页面显示的正式版本也仍为v1.0.1和v1.0.0，而不是当前的review-5版本。

GitHub+1

建议作者在正式接收前：
1. 发布review-5对应的不可变代码归档。
2. 上传新的Zenodo版本。
3. 保证review-5的18,960项新增实验记录能够通过manifest核验。
4. 提供实际执行脚本、环境配置和完整运行命令。
5. 确认正文中的代码地址能够直接访问对应版本。
作者已经做好了本地归档准备，这一点是积极的。但本地哈希检查并不能代替公开归档和独立复现。
五、本轮最终评分
按常见SCI图像处理、计算机视觉及信号处理期刊的审稿尺度
评价指标	本轮评分（5分制）
研究意义	4.0
创新性	3.5
理论严谨性	3.5
实验充分性	4.0
统计可靠性	3.5
可重复性	3.0
写作质量	4.0
与上一轮相比，我将实验充分性从3.0提高到4.0。

主要原因是：真实图像留出预测和直接空间PSF负结果现在都已经有具体数据支撑，核心研究结论更加完整。
第三轮审稿最终意见
Minor Revision
倾向接收，但要求完成最后的复现材料公开和实验细节澄清。

接收前重点处理：
1. 正式发布当前版本的GitHub和Zenodo归档。
2. 补充CIFAR-10五次重复划分的具体结果。
3. 明确PSF定义、循环卷积及插值校准协议。
4. 进一步说明图像抽样、拟合参数及数值估计的不确定性边界。

六、可直接提交编辑部的英文审稿意见
我建议采用下面这份第三轮审稿结论。
Reviewer Report – Third Round
Overall Assessment
The revised manuscript has improved substantially compared with the previous version. The authors have now addressed the most important experimental concerns by adding completed real-image held-out prediction experiments, bidirectional cross-dataset exponent transfer, and direct spatial-PSF stress tests.

In particular, the new BSDS and CIFAR-10 experiments provide quantitative evidence for conditional mean-curve prediction on real images. The reported relative RMSE values are 1.968% and 4.085%, respectively. The cross-dataset exponent-transfer results are also useful, although the target dataset still contributes one calibration value.

I particularly appreciate the inclusion of the negative results from the eight direct nonnegative spatial PSFs. The pooled prediction error of 86.004%, together with the category-held-out results, provides an important qualification of the proposed empirical model. The revised manuscript no longer suggests that the shared exponent is a universal law for arbitrary physical blur kernels.

The rFFT/full-grid comparison is also appropriately reported. The multiple-testing correction and the more cautious interpretation of the blind-deconvolution experiments are satisfactory.

Overall, the revised work now presents a coherent empirical characterization with both positive and negative validation results.
Remaining Comments
1. Statistical stability of the real-image splits

The primary CIFAR-10 split reports a relative RMSE of 4.085%, whereas the five additional class-stratified splits yield values between 1.362% and 2.687%.

The authors appropriately acknowledge this sensitivity. However, I recommend reporting the individual results of all five additional splits, together with their mean and standard deviation. This would make the split sensitivity more transparent.

The bootstrap intervals in Table VIII also condition on the fitted exponent and calibration anchor. Please emphasize that they do not include uncertainty from the fitting-image subset or the complete numerical density-estimation procedure.

2. Direct spatial-PSF specification

The new spatial-PSF experiment is valuable. However, the use of 63 × 63 kernels on 64 × 64 images with circular convolution should be explicitly considered when interpreting the negative transport result.

Please ensure that the PSF parameterization, normalization, support, anisotropy, motion direction, and boundary conventions are fully documented.

For R5DO and R5DE, the calibration value is interpolated from two source operators rather than obtained from one exact measured anchor. This is disclosed in the current manuscript, but the distinction should also be made clear in the figure and experimental description.

3. Reproducibility and public release

The manuscript states that the current review-5 reproduction package and manifest have been prepared locally, while the existing public GitHub and Zenodo release still corresponds to review-2.

I consider publication of the current-version immutable archive an important condition before final acceptance. It should include the new real-image and spatial-PSF results, their configurations, raw data, and exact reproduction commands.
Final Recommendation
The revised manuscript has made substantial progress. The main scientific conclusions are now appropriately limited to conditional spectral-curve transport within the tested operator families, and the direct-PSF experiments provide a useful negative result against a universal-kernel interpretation.

I do not consider additional major conceptual or theoretical changes necessary.

My recommendation is Minor Revision. Subject to the clarification of the remaining statistical and experimental details and the publication of the current reproducibility archive, I would be supportive of acceptance.




七、作为审稿人的最后判断
我想特别强调一个变化：

上一版论文的主要问题是作者提出了一个预测效果很好的经验模型，却没有充分说明它在真实图像和物理模糊核上能否成立。

这一版则不同。

作者现在已经展示：
- 对指定零相位频谱族，预测效果较好；
- 对BSDS和CIFAR-10真实图像均值曲线，仍有一定预测能力；
- 对跨数据集指数迁移，存在一定效果但需要目标域校准；
- 对直接空间PSF，预测明显失效。
这种同时呈现适用范围与失效边界的研究，比单纯追求一个很低的RMSE更有学术价值。

我的建议是：论文的科学内容可以考虑接收，不必再要求作者开展大规模的新实验。最后重点检查公开代码、统计解释和PSF实验定义即可。

如果作者能在下一版完成这些修改，我会倾向于接收。