第二轮审稿意见（修订稿再审）
审稿对象： Quantifying Blur Preference in Diffusion Priors: Spectral Characterization and an Exploratory Analysis of Blind Image Deconvolution

审稿结论：
Major Revision（仍建议大修）

我已经重新审阅了本次上传的13页修订稿，并与上一版进行了逐项对照。

先说结论：这一轮修改是有实质进步的，作者确实回应了上一轮的部分核心意见，而不是简单修改文字。 特别是频谱坐标敏感性分析、多重检验校正以及盲去卷积部分的结论边界，都有明显改善。

但是，我发现了一个新的重要问题：

修订稿新增了真实图像曲线迁移实验和空间PSF实验的研究方案，却没有在当前主文中充分展示这两项实验的具体结果。

因此，目前还不能确认这些新增实验是否真正解决了上一轮提出的泛化性问题。

我的建议是：保持大修，不建议这一轮直接接收。但论文已经比上一版更接近可发表状态。
一、上一轮审稿意见逐项复核
这是本轮最重要的部分。
上一轮主要意见	本轮修改情况	我的判断
缺乏真实图像上的谱曲线验证	新增BSDS、CIFAR-10真实图像曲线迁移方案	部分解决
最终测试频谱形状过少	新增直接空间PSF及23-shape category-CV	部分解决
rFFT坐标定义缺乏充分论证	新增rFFT与full-grid对比拟合	基本解决
盲去卷积结论过度解释	改为数值观察，明确不主张算子偏差机制	基本解决
多重统计检验没有校正	新增Holm校正	已解决
代码与实验版本不一致	仍然没有当前版本正式公开归档	未解决
参考文献[10]信息不准确	已更新为正式期刊文献	已解决
下面重点解释。
1. 频谱坐标问题：修改比较充分
这是本轮做得比较好的地方。

上一轮我特别质疑：
\[
u=\langle |\hat h(f)|^2\rangle_R
\]

是否应该采用rFFT网格的简单平均，以及这个坐标是否会影响主要实验结论。

本轮新增Table VI，使用相同的测量数据，分别采用rFFT坐标和完整频谱坐标重新拟合。

修订稿第7页，Table VI
指标	rFFT	Full-grid
\(b_\infty\)	'-0.757860	'-0.748833
\(A\)	'-7.502125	'-7.454337
\(q\)	3.566189	3.537786
Dense log RMSE	0.018694	0.018899
Validation relative RMSE	1.466%	1.538%
Final-test relative RMSE	1.786%	1.940%
这些结果很有意义。

它们说明：
- 参数会受到频谱坐标定义的影响。
- 两种坐标得到的拟合结果总体接近。
- Full-grid坐标下预测误差略有增加。
- 原有结论并不完全依赖于某一个坐标定义。
作者还明确承认两种坐标并不具有普遍等价性，也没有宣称其天然具有分辨率不变性。

我的评价：上一轮这一条意见基本得到解决。

但建议在正文进一步说明，为什么最终仍然选择rFFT坐标作为主要研究坐标，而不是full-grid坐标。
main(20261224-021643).pdf
2. 统计检验问题：修改到位
上一轮我指出，Table VII的谱形状描述符进行了多项统计检验，却没有进行多重比较校正。

本轮作者进行了修改。

第9页Table VIII现在采用Holm校正，且明确说明：
- 共检验九个描述符；
- 采用10000次置换检验；
- 使用类别留出交叉验证；
- 将这些结果界定为探索性相关，而不是因果机制。
其中，部分主要结果为：
描述符	Spearman相关系数	Holm校正p值
Transition width	0.8681	0.0009
Width/dynamic range	0.8549	0.0016
Passband	'-0.8805	0.0016
Radial centroid	'-0.5165	0.2220
RMS anisotropy	'-0.3275	0.2599
Stopband	'-0.7626	0.0120
另外，作者主动指出Transition-centre的原始显著性在校正后不再显著。

这说明作者没有刻意保留不显著的结果。

我的评价：这一条已经解决。
main(20261224-021643).pdf
3. 盲去卷积实验：结论边界有明显改善
本轮修改最值得肯定的另一个地方，是Section VII的标题和内容。

上一版的表述容易让读者认为作者试图利用模糊偏好解释盲去卷积的算子估计偏差。

本轮改为：

Numerical observations on a blind-deconvolution surrogate

并且明确声明：
- 不提出新的盲去卷积算法；
- 不声称存在普遍的算子估计偏差；
- PnP得到的是离散网格上的数值结果；
- Adam优化尚未收敛到可以认证的解；
- 不将零模糊边界解解释为物理意义上的核估计。
特别是作者明确承认优化图像可能超出原始强度范围，图像变量可能吸收算子变化。

这一修改很重要，因为它使论文真正的研究主线回到了扩散先验的概率密度及其谱特征，而不是缺乏充分证据的盲去卷积结论。

我的评价：基本解决。
main(20261224-021643).pdf
二、本轮新增实验的审查
这是我本轮最关注的部分，也是目前仍然不建议接收的主要原因。
4. 新增BSDS和CIFAR-10真实图像曲线实验：设计有价值，但主文缺少结果
主要问题
本轮新增了两组真实图像：
- 100张BSDS测试图像；
- 100张CIFAR-10测试图像，每个类别选取10张。
作者计划将数据划分为：
- 50张拟合图像；
- 50张测试图像。
同时使用11种频谱形状及每种形状的六种算子配置。

这是一个方向正确的修改。

尤其是CIFAR-10图像对于FFHQ训练的扩散模型而言属于分布外输入，可以帮助检验谱曲线是否具有一定的跨数据域适用性。

但是，我仔细检查了第3–5页及后续实验结果部分，发现一个问题：

目前主文主要展示了实验流程图和Table II中的实验方案，并没有给出新增真实图像曲线实验的完整量化结果。

具体来说，尚未看到：
- BSDS测试图像上的实际预测曲线；
- CIFAR-10测试图像上的实际预测曲线；
- 两组数据的预测误差；
- CIFAR-10十个类别的预测误差比较；
- BSDS不同图像频谱分层的预测误差；
- 跨数据集传递指数参数后的误差；
- rFFT与full-grid坐标在真实图像上的实际比较结果。
第4页Figure 1显示了这个实验的设计，但流程图并不能代替结果。

main(20261224-021643).pdf
 main(20261224-021643).pdf

我建议作者补充
至少应该增加一张结果表：
实验数据	拟合数据	测试数据	Relative RMSE	95% CI
BSDS	50张	50张	待报告	待报告
CIFAR-10	50张	50张	待报告	待报告
BSDS→CIFAR-10	BSDS拟合	CIFAR-10测试	待报告	待报告
CIFAR-10→BSDS	CIFAR-10拟合	BSDS测试	待报告	待报告
这里特别需要明确：所谓跨数据集预测，是不是在一个数据集上估计共享指数，再直接用于另一个数据集。

如果只是分别在BSDS和CIFAR-10上拟合参数，再分别预测各自的数据，那么不能称为真正意义上的跨数据集参数迁移。

还需要明确50张拟合图像如何计算单点校准值：
- 是50张图像的算术平均值？
- 还是只使用其中一张图像？
- 测试时究竟预测单张图像密度，还是50张图像的算术平均密度？
这三种情况对应不同的统计估计对象，必须交代清楚。

另外，CIFAR-10每类选取官方测试集中的前10张图像，虽然避免了按结果选样，但仍然是一个较小的便利样本。建议增加分层随机抽样或重复划分，检查结果的稳定性。

这一条目前尚不能判定已经解决。
5. 新增直接空间PSF实验：有帮助，但实验报告不完整
主要问题
上一轮我指出，原来的频谱控制算子与真实物理模糊核并不完全相同。

本轮作者增加了直接空间域PSF实验。

第4页Table II列出了：
- Moffat；
- Anisotropic Gaussian；
- Defocus；
- Motion；
- Airy。
共八个非负空间PSF，并对每一种形状设置六种尺度。

同时采用phase-preserving circular convolution。

这是本轮非常值得肯定的新增内容，因为它能够弥补原有零相位频谱算子在物理真实性方面的不足。

但存在三个问题。

第一，缺少足够明确的PSF定义。

需要列出八个PSF具体是什么，以及：
- 核尺寸；
- 归一化方式；
- 各向异性参数；
- 运动模糊方向；
- PSF的空间支持范围；
- 周期卷积的边界处理；
- 各种核对应的频谱坐标计算方式。
现在Table II只列出了五类名称，无法让读者准确复现实验。

第二，缺少实验结果。

目前没有看到新增直接PSF实验对应的完整误差表，也没有看到具体曲线与预测值比较。

第三，需要明确23-shape category-CV的含义。

Figure 1提到了23-shape category-CV，但Table VIII仍然明确写着14种形状。

这不一定是数学上的矛盾，因为可能是两套不同分析，但必须解释：

23种形状究竟由哪些类别组成？与原来14种形状是什么关系？类别留出验证是怎样进行的？

建议单独列出形状名称和类别归属。

main(20261224-021643).pdf
 main(20261224-021643).pdf

我的判断：实验设计有进步，但目前仍不足以证明模型能推广至一般物理模糊核。
三、仍未解决的关键问题
6. 当前版本的代码和实验归档仍然没有真正解决
严重问题
这是我认为作者必须在下一轮修改中解决的问题。

本轮第11页仍然明确写道：

之前的Zenodo v1.0.1归档只对应review-2版本，并不包含当前review-4的实验。当前版本需要后续公开归档。

也就是说，作者自己已经承认目前公开的不可变版本不能完整复现本次修订稿。
main(20261224-021643).pdf
我进一步核对了作者的公开GitHub仓库。

截至2026年12月24日，该仓库README仍然指向：
- review2_repro_manifest.json
- analyze_review2.py
- validate_review2_physics.py
- review2_environment.txt
而GitHub页面目前没有展示正式发布的Release。

这与本稿当前需要复现review-4实验的要求不匹配。

GitHub

我注意到论文声称已经准备了新的review4_repro_manifest.json，其中记录了25项源代码、原始结果和环境文件。

但存在manifest不等于当前版本已经可以独立复现。

建议作者在接收之前完成：
1. 发布与当前论文完全对应的代码版本。
2. 提供新的不可变Zenodo归档。
3. 提供所有新增实验的原始测量数据。
4. 提供BSDS/CIFAR-10数据划分和PSF参数配置。
5. 提供可以直接运行的完整实验命令。
6. 对修改过的13个存在半像素误差的脚本提供独立核验记录。
作者已经做了不少数值审计工作，但还需要将这些材料真正公开。

这一点我认为不能仅通过文字说明解决。
7. 摘要和结论没有跟上本轮新增实验
这是一个容易忽略、但确实需要修改的问题。

第1页摘要目前仍然主要围绕：
- 100张BSDS图像上的密度正负性；
- EDM生成图像上的谱曲线；
- 四个最终测试形状；
- NCSN++结果；
- 盲去卷积探索性实验。
新增的CIFAR-10真实图像曲线迁移及直接空间PSF实验没有在摘要中得到充分体现。

更值得注意的是，摘要仍然写着：

cross-dataset held-out validation remain necessary.

但第4页Figure 1已经把cross-dataset exponent transfer列为本轮实验内容。

第11页结论也没有报告新增BSDS/CIFAR-10曲线迁移的具体成果。

因此，作者应当根据新增实验的真实结果修改摘要和结论。不能一方面在方法流程图中宣称完成了跨数据集验证，另一方面在结论中仍然将其全部列为未来工作。

main(20261224-021643).pdf
 main(20261224-021643).pdf

四、文献和理论部分的再审
这一部分总体没有发现需要推翻上一轮结论的新问题。

值得肯定的是，参考文献[10]已经更新为正式发表版本：

* A Morse–Bott Framework for Blind Inverse Problems: Local Recovery Guarantees and the Failure of the MAP.*

SIAM Journal on Imaging Sciences, 19(4), 2670–2700, 2026.

DOI: 10.1137/26M1856330。该信息与期刊官方记录一致。

epubs.siam.org

作者对已有工作的创新边界也进行了调整，没有再把模糊偏好现象本身作为原创发现。

理论部分仍然以score-path identity为主：
\[
\Lambda_t(x,h)
=
\int_0^1
s_t(x+s\delta)^\top\delta\,ds
\]

这一定义是有价值的。

但是，作者仍然没有从理论上推出共享指数：
\[
b(u)=b_\infty+Au^q
\]

作者也承认目前还缺乏由score geometry推导该指数的统一机制。

我认为这是可以接受的，只要作者始终将其称为经验模型，不要包装成已经建立的普遍理论。
五、本轮审稿评分
与上一轮相比，部分评分可以上调。
评价维度	上一轮	本轮	评价
研究意义	4.0	4.0	有价值
创新性	3.0	3.5	新增真实图像和PSF验证方向
理论严谨性	3.5	3.5	基本稳定
实验充分性	2.5	3.0	方案丰富，但结果报告不足
统计可靠性	3.0	3.5	多重检验和坐标敏感性有所改善
可重复性	2.0	2.0	当前版本归档问题仍在
写作质量	4.0	3.5	内容更新后，摘要和结论尚未同步
第二轮最终决定
Major Revision
总体倾向：有发表潜力，但尚未达到接收标准。

最需要解决的三个问题：
1. 将新增真实图像曲线实验和直接PSF实验的量化结果真正呈现出来。
2. 说明跨数据集预测和图像划分的准确统计协议。
3. 发布能够对应当前修订稿的完整代码和数据归档。

六、可直接提交给编辑部的第二轮英文审稿意见
以下是我建议提交的正式英文意见。
Reviewer Report – Second Round
Overall Assessment
The authors have substantially revised the manuscript in response to the previous review. Several important concerns have been addressed, particularly the sensitivity of the spectral coordinate, multiple-testing correction, the interpretation of the blind-deconvolution experiments, and the related-work discussion.

I appreciate the additional comparison between the non-redundant rFFT coordinate and the conjugate-complete full-grid coordinate. The results in Table VI indicate that the fitted parameters and prediction errors are reasonably stable under this change, although a measurable difference remains.

The authors have also introduced Holm correction for the spectral descriptor analysis in Table VIII. Furthermore, the revised Section VII now explicitly describes the blind-deconvolution experiments as numerical observations on a surrogate rather than evidence of a general kernel-estimation bias. These are appropriate improvements.

The updated reference to Nguyen et al. [10] is also appreciated.

However, I still have several concerns that prevent me from recommending acceptance at this stage.
Major Comments
1. The newly introduced real-image curve-transport experiments require quantitative results in the main manuscript.

The revised manuscript introduces BSDS and CIFAR-10 real-image experiments, with a 50/50 fitting/testing split, 11 spectral shapes, and six operators per shape.

This is a meaningful improvement over the previous version. However, the current main manuscript mainly describes the experimental protocol in Figure 1 and Table II. The actual quantitative results of the held-out-image curve prediction are not sufficiently presented.

The authors should report the prediction errors separately for BSDS and CIFAR-10, including per-class or per-stratum results, uncertainty estimates, and the results of cross-dataset exponent transfer.

In particular, the precise meaning of the single calibration anchor should be clarified. It is important to distinguish whether the anchor is estimated from one image or from the arithmetic mean over the fitting subset.

A genuine cross-dataset transfer experiment should estimate the shared exponent on one dataset and evaluate it without refitting on the other dataset.

2. The direct spatial-PSF experiments need fuller specification and results.

The addition of nonnegative spatial PSFs, including Moffat, anisotropic Gaussian, defocus, motion, and Airy profiles, is a positive development.

However, the manuscript does not provide sufficient information about the eight PSFs, their support sizes, normalization, anisotropy parameters, motion directions, and boundary conditions.

More importantly, the numerical outcomes of this new stress test are not adequately reported in the main text.

The authors should provide per-shape prediction errors, leave-one-category-out results, and a clear explanation of how the 23-shape category-level analysis relates to the 14-shape analysis in Table VIII.

3. The reproducibility of the current manuscript version remains unresolved.

The Data and Code Availability section still indicates that the existing Zenodo release corresponds to the review-2 version rather than the present experimental version.

The current public GitHub README also continues to direct users to the review-2 reproduction manifest and scripts.

The authors should release an immutable archive corresponding to the submitted revision, including the new real-image experiments, direct-PSF configurations, raw outputs, environment information, and exact reproduction commands.

This issue is particularly important because the manuscript reports several implementation corrections and extensive numerical audits.

4. The abstract and conclusion should be updated to reflect the new experiments.

The revised experimental protocol introduces real-image curve transport and direct spatial-PSF validation, but these additions are not adequately reflected in the abstract and conclusion.

The statement that cross-dataset held-out validation remains necessary should be reconciled with the newly introduced cross-dataset experiments.

The authors should summarize the actual outcomes and clearly distinguish completed validation from remaining future work.
Minor Comments
1. Please clarify the sampling and splitting protocol for the 100 CIFAR-10 test images. A repeated stratified split or an image-level uncertainty analysis would improve confidence in the results.
2. Please clarify whether the 23-shape category-level cross-validation and the 14-shape descriptor analysis use different shape collections.
3. Please explain why the rFFT coordinate is retained as the primary coordinate despite the slightly lower prediction error obtained using that coordinate only as an empirical result, rather than a general mathematical preference.
4. The supplementary material should contain complete definitions of all new PSFs and the corresponding numerical audit results.
Final Recommendation
The revised manuscript represents a meaningful improvement over the previous submission. Its central empirical characterization is more carefully qualified, and several methodological concerns have been addressed.

Nevertheless, the additional real-image and spatial-PSF experiments are not yet sufficiently documented through quantitative results in the current main manuscript, and the reproducibility package remains incomplete for the present revision.

I therefore recommend Major Revision.

I believe the manuscript has publication potential, provided that the authors fully document the new experiments and make the current version independently reproducible.




七、给编辑的最终判断
我认为本轮不应该因为作者已经做了大量修改就直接接收，也不需要因为仍然存在不足而立即拒稿。

我的判断是：

论文的科学主线已经基本站稳，剩下的核心问题是新增实验的证据是否完整，以及实验能否被独立复现。

尤其要注意一个问题：本轮论文增加了两项很有价值的实验设计，但如果这些实验只是出现在流程图、实验方案表和补充材料中，而主文没有实际预测结果，那么它们还不能作为支持核心结论的有效证据。

因此，我建议继续给作者一次大修机会。

下一轮应当是验证性修改，而不是再增加大量新的研究方向。

如果下一版本能够提供真实图像预测误差、PSF留出实验的完整数据，以及review-4对应的公开归档，我会倾向于将审稿意见调整为 Minor Revision 或 Accept。