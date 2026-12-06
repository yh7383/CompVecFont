# 来源、授权与发布范围

本文件记录源码来源；不构成对尚未明确资产的再授权。

| 文件/依赖 | 来源 | 处理方式 |
| --- | --- | --- |
| `janus/` | 当前研究项目中修改过的 DeepSeek Janus 实现 | 保留版权头及根目录 `LICENSE-CODE`（MIT）和 `LICENSE-MODEL`；无权重 |
| `font_components/decoding.py` | 本研究项目的 `inference_imgcomponentsvg.py` 中抽取的生成函数 | 去除实验路径、GPU 设置、训练数据加载和旧入口；需作者确认研究修改部分归属 |
| `font_components/path_order.py` | 本研究项目的 `uni_svgstart.py` 有效规范化函数 | 仅函数，不执行原文件硬编码数据转换 |
| `vendor/font_segment/` | 项目现有分割与原矢量曲线重建代码 | 收到的源码包没有单独 LICENSE，授权声明仍需作者补充其来源与再分发条件 |
| `vendor/yolo_new/` | 项目现有模板恢复与概率场匹配代码 | 同上，不擅自附加 MIT |
| `vendor/yolo_new/data/component_single/templates.json` | 项目现有 6763 字部件几何模板统计数据 | 不含字体文件及模型权重，但需作者确认来源与再分发权利 |
| Ultralytics | 安装依赖，不随包复制其源码 | 按所安装软件的许可使用；具体条款见安装包 LICENSE |
| FontTools、CairoSVG、PyTorch、Transformers 等 | 安装依赖 | 各依赖维持其各自许可 |

代码包不包含分割权重、生成权重、SigLIP 权重、概率场 NPZ、字体 TTF/OTF/TTC、私有训练数据或账号信息。
`LICENSE-MODEL` 的保留不表示任何未打包权重已获重新分发许可。测试只在服务器读取已有模型，测试用系统字体和生成结果未打入源码包。

发布者仍需确定自己拥有的新增/修改代码的总体许可证，并对上表未明确的源码与模板补充声明。代码已发布于 CompVecFont 仓库；待确认条目的授权状态仍未因公开托管而改变。论文图示来自作者提供的 CompVecFont 稿件，仅用于介绍本项目。
