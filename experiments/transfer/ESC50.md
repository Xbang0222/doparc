# 真实短录音在另一套标签下会怎样

在获取发布方的目录、许可及压缩包之后、计算任何模型得分之前固定。使用 Karol J. Piczak 的 [ESC-50](https://github.com/karolpiczak/ESC-50/tree/33c8ce9eb2cf0b1c2f8bcf322eb349b6be34dbb6) 全集，固定提交 `33c8ce9eb2cf0b1c2f8bcf322eb349b6be34dbb6`。依据[发布者的许可和逐条署名](https://github.com/karolpiczak/ESC-50/blob/33c8ce9eb2cf0b1c2f8bcf322eb349b6be34dbb6/LICENSE)进行非商业研究，引用 [Piczak 2015](https://doi.org/10.1145/2733373.2806390)。不分发声音和模型。

- 全部 2,000 段，每段 5 秒。原标签是 50 类环境声中的主类别。用原目录核验每类 40 个、各折完整、相同源文件不跨折。以原始源文件数与片段数分别说明样本量。
- 只读取固定的 [AeroSonicDB 筛选器](AEROSONIC.md)，SHA-256 为 `41998cda23c42bba91158a83c1af2e97b1652518df79256e573f3efc4b9e5cb9`。不在 ESC-50 上训练、选阈值或剔除片段。以模型训练时相同的单声道重采样及特征提取方式处理整个 5 秒窗口。在读取标签判分前封存逐段分数。提供 0.5 阈值计数和 ROC AUC。
- 主要问题是能否筛出 `airplane` 类。直升机单列，主要对照的分母为另外 48 类共 1,920 个片段。另列将 `airplane` 和 `helicopter` 视为同一大类的结果。列出每类与每折的触发数。均衡采样下的比例不能移用到自然录音。
- 其他主类别有可能混入未标注的飞机，飞机类也未必是室外经过。这里的误报按主标签定义。不能把单段分类当作过飞检测、真实航班匹配、位置命中或视频取证。每 5 秒的输出只用来决定是否值得仔细看这段波形。

## 复现

在已有授权的研究环境下，先按照 [AeroSonicDB 协议](AEROSONIC.md) 准备模型。下列输出目录需要完整保留，只有 `metrics.json` 进入仓库。

```bash
rev=33c8ce9eb2cf0b1c2f8bcf322eb349b6be34dbb6
curl -fL "https://codeload.github.com/karolpiczak/ESC-50/zip/$rev" -o esc.zip
python -m experiments.transfer.esc50 esc.zip detector.json eval-esc --workers 6
```

### 在评分前发现的目录差异

逐条查看了固定版本的目录。每一折每个类别都有 8 段。按照 `src_file` 去重会出现 4 个跨折来源编号。保留全部片段，报告交叉来源数，不把五折当作五套独立证据。本试验只在另一套数据上训练过模型，未用 ESC-50 的任何一折训练或调整阈值。
