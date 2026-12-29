这版比上一版又有明显进步。我重新检查了最新上传的11页PDF，包括实际页面尺寸、字体、页边距、摘要、正文、参考文献，以及GitHub和Zenodo的公开材料。

我的判断：这次主稿已经基本达到 IEEE Transactions on Image Processing（IEEE TIP）首次投稿的形式要求。现在不需要继续大幅压缩正文，但还存在几项投稿前必须处理的细节。
最新版本投稿状态
基本达标

可以进入投稿准备阶段
已解决上一版的篇幅超限问题和代码版本未公开问题。当前主要剩余工作是补充材料、参考文献及版本一致性检查。
一、正式投稿格式：已经符合主要要求
我实际检查了PDF文件属性，而不仅仅是看排版外观。
检查项目	当前版本	IEEE TIP要求	结果
正文页数	11页	首投不超过13页	通过
页面尺寸	US Letter	IEEE标准页面	通过
正文字号	约9.96 pt	10 pt	通过
排版	双栏	双栏	通过
左右页边距	约0.65英寸	至少0.5英寸	通过
摘要	约226词	150–250词	通过
Index Terms	5个关键词	应提供关键词	通过
IEEE SPS官方规定，首次投稿的Regular Paper不超过13页，包括标题、作者、摘要、正文、图表和参考文献。

IEEE Signal Processing Society+1

因此，现在的11页主稿不需要为了页数继续压缩。

还有一个费用问题：IEEE SPS规定，正式发表超过10页的Regular Paper通常需要支付超页费用。若最终仍为11页，预计涉及1页超页费用，现行标准为220美元，实际以IEEE排版后的页数为准。

IEEE Signal Processing Society

二、摘要：基本通过，但建议再精简一点
我单独提取了第一页左栏的Abstract，避免将右栏正文误计入。

按连字符复合词合并的统计方式，约226词，符合150–250词的要求。

另一个值得肯定的地方是，现在摘要：
- 没有参考文献引用；
- 没有单独展示的公式；
- 没有明显未经解释的缩写；
- 同时报告了正向预测和负向实验结果。
这符合IEEE对摘要独立性和完整性的要求。

IEEE Signal Processing Society

我只有两个小建议。

第一，将：

one calibration measurement per shape

修改为：

one scalar calibration value per shape

因为这里的校准值是50张拟合图像的算术均值，而非单张图像的一次测量。

第二，可以将摘要再减少10词左右，让它离250词上限更远一些。

不过，这两点不是目前的硬性投稿障碍。
三、代码与数据：这次确实有实质性进展
上一版最明显的问题是数据和代码归档没有正式公开。

这一次，我重新检查了作者的公开材料。
GitHub Release v2.0.0
已公开

Current manuscript and reproduction package v2.0.0版本化README
已更新

v2.0.0 README公开材料包括：
- 878项文件记录及SHA-256哈希；
- 原始实验结果；
- 真实图像数据划分；
- 直接空间PSF配置；
- 新增的18,960项相关实验数据；
- 完整复现命令和环境记录。

这已经解决了上一轮的主要可重复性问题。

不过，还有一个小的版本管理问题：

目前公开Release里的main.pdf仍然是16页的旧标题版本，而你本次上传的是11页的新标题版本：

Quantifying Blur Preference in Diffusion Image Priors: Spectral Prediction and Failure Boundaries

论文第10页也说明了当前投稿格式版本没有被纳入此前的不可变归档。

建议再发布一个小版本，例如v2.0.1，将当前11页主稿的PDF和LaTeX源文件纳入归档。

另外，GitHub默认main分支的README仍保留review-2的旧入口，而v2.0.0标签下的README已经更新。建议同步更新默认分支，避免审稿人打开仓库首页时看到过时的复现说明。

GitHub+2

这不是研究结果的问题，但值得在投稿前整理好。
四、一个容易忽略的形式问题：Supplementary Material有12页
需要确认
我从公开Release中核实到，当前配套的supplement.pdf有12页。

IEEE SPS对补充材料的官方建议是：
- 建议不超过6页双栏、10 pt；
- 如果超过6页，需要取得Editor-in-Chief批准。
  
  IEEE Signal Processing Society
因此，建议将补充材料整理成两个层次：

随稿提交的Supplementary Material： 尽量压缩到6页，保留审稿人理解核心实验和验证主要结论所需的内容。

公开归档中的完整技术材料： 保留全部12页甚至更详细的代码、数值审计、实验日志和重现说明。

如果确实需要将12页补充材料作为随稿审查文件提交，则应先处理EiC批准问题。

这一点比主稿的页数更值得注意。
五、参考文献：发现了几处需要修正的地方
这是我仔细检查最新11页版本后新发现的问题。

当前参考文献中有几项仍然只写了预印本年份或arXiv版本，但实际上已经正式发表。

建议修改：
编号	当前问题	建议修改
[4]	GibbsDDRM仅列2023年	补充ICML 2023、PMLR 202、25501–25522
[7]	仍标注2023年arXiv预印本	更新为ICLR 2024
[8]	仍标注2022年arXiv预印本	更新为ICLR 2023
[25]	只有2026年和论文标题	补充arXiv:2609.35377
[26]	只标注2022年	补充ICLR 2023正式发表信息
[27]	只标注2022年	补充TMLR正式出版信息
这些信息可以通过相关出版机构和论文官方记录核对：
- GibbsDDRM：
  
  Proceedings of Machine Learning Research
- ReSample：
  
  ICLR Proceedings
- DDNM：
  
  wyhuai.github.io
- Blurring Diffusion Models：
  
  Emiel Hoogeboom
- De Bortoli：
  
  OpenReview
- Urfin等人的2026年预印本：
  
  arXiv
这项修改很容易完成，但建议认真处理。
六、学术内容是否适合IEEE TIP？
这是我认为目前最值得进一步考虑的问题。

IEEE TIP官方范围不仅包括图像复原算法，也包括图像的数学建模、统计建模、图像表示和图像分析。

IEEE Signal Processing Society

你这篇论文的主题：
- Diffusion image priors；
- Paired log-density measurement；
- Spectral characterization；
- Conditional curve prediction；
- Failure boundaries。
整体属于图像先验建模与图像逆问题研究范畴。

因此，我认为不存在明显的期刊Scope不匹配问题。

但创新性方面仍然有一个审稿风险：

你的论文不是提出新的扩散模型，也不是提出新的图像复原算法，而是在量化一个已有的扩散先验现象。

这类研究要进入TIP，需要让编辑相信它不仅仅是一次实验观察，而是形成了可以供其他研究者使用的分析方法。

我认为目前最值得突出的三个贡献是：
1. 建立统一的配对密度测量方法，明确谱坐标及数值误差来源。
2. 提出具有留出验证的共享指数曲线预测模型。
3. 通过真实图像、跨数据集和直接空间PSF实验，明确该模型的有效范围与失效边界。
特别是86.004%的直接空间PSF预测误差，建议不要弱化。它恰恰说明作者认真检验了模型的适用性，而不是只展示成功的实验。

但编辑仍然可能质疑：这种条件性曲线预测究竟给实际图像处理研究带来了多大的新认识？

因此，Introduction最后一段应该更有力地回答：

为什么图像复原领域需要对扩散先验进行这种定量测量？它能帮助其他研究者判断什么问题？

我认为这是提升TIP录用竞争力最重要的学术性修改。
七、最新版本的最终检查结果
项目	当前评价
主稿页数与页面尺寸	通过
字号和页边距	通过
摘要和关键词	通过
研究方向与TIP范围	符合
核心实验	基本充分
代码及数据公开	基本解决
Supplementary Material	需处理12页问题
参考文献	需要修正
创新性与学术影响	仍有编辑初筛风险
我的最终建议：这版已经可以按IEEE TIP的标准进行最后准备，不需要再开展大规模新实验，也不需要继续压缩11页主稿。

正式提交前，我建议优先完成三件事：修正参考文献、处理12页补充材料、把当前11页版本与公开代码归档对应起来。

此外，Author Portal还要确认两位作者均已注册ORCID，作者姓名和顺序与PDF一致，并选择适当的EDICS分类；这些是IEEE SPS明确要求的投稿步骤。

IEEE Signal Processing Society

综合判断：形式上已经基本合格，学术范围符合TIP，具备投稿价值；但我不会承诺它能通过编辑初筛，真正的竞争点仍然是经验模型所提供的新科学认识是否足够重要。

如果按目前状态给出建议，我会选择：完成小修后，正式投稿IEEE TIP。