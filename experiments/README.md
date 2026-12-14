# 实验目录

所有命令都从仓库根目录执行，使用已安装研究依赖的虚拟环境。普通用户直接调用 [dopgeo.api](../src/dopgeo/api.py) 即可。实验模块单独管理数据准备、盲测和判分。

```bash
make setup-locked
. .venv/bin/activate
python -m experiments
python -m experiments paired
python -m experiments.overview results artifacts/review
```

前两条 Python 命令只列出可用入口。最后一条在新目录中从已有汇总重建报告，不读取原始媒体或访问飞行服务。

| 目录 | 主要问题 | 先读的协议 |
|---|---|---|
| [us50](us50/) | 手机录音，已知时间或只知道日期 | [原始协议](us50/PROTOCOL.md) · [扩展](us50/EXTENSION.md) · [波形检索](us50/RETRIEVAL.md) |
| [field](field/) | 普通连续环境声与时间窗索引 | [野外录音](field/PROTOCOL.md) |
| [forest](forest/) | 换到东北部公园，处理分钟精度的时间 | [切片和判分](forest/PROTOCOL.md) |
| [regional](regional/) | 选择不同站点、日期及近飞条件 | [芝加哥](regional/PROTOCOL.md) · [换日复测](regional/HOLDOUT.md) · [四次过飞](regional/QUARTETS.md) |
| [transfer](transfer/) | 识别飞机声，处理有损压缩和信号迁移 | [声音标签](transfer/TRANSFER.md) · [直接导入](transfer/PASSAGES.md) · [来源与署名](transfer/ATTRIBUTION.md) |
| [stress](stress/) | 截短、混音、电话频带与错时 | [干扰与负例](stress/PROTOCOL.md) |
| [paired](paired/) | 固定相同输入对比两套实现 | [工具对照](paired/PROTOCOL.md) · [CPU 计时](paired/runtime_bench.py) |

## 新实验如何进入仓库

1. 在运行前写明研究问题、样本来源、日期、去重方式、排除条件、时钟误差、对照与分母。记录已用于开发的站点。
2. 只把匿名波形、必要时间和允许的区域提示交给预测程序。判分端单独持有参考点和航班标签。保留无预测、错时、缺失航迹和背景触发的记录。
3. 固定预测后再判分。独立报告信号是否检出、真实航迹是否覆盖、飞机身份是否相符、位置误差、内部通过和错误通过。
4. 复核许可和输出字段。把最少的汇总及说明放入 [results](../results/README.md)，保留来源、版本和完整性摘要。重建总览后运行 `make check-overview`。改变汇总口径时同步更新对应测试。

完整命令和资源需求见[计算与复现](../docs/11-计算与复现.md)。[性能记录](../docs/13-性能复测.md)中重复跑的同一批 WAV 只计一次实验样本。
