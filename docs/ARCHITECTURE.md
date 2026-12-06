# 实现协议

[论文方法与当前发布范围（英文）](METHOD.md) · [中文使用说明](../README_zh-CN.md)


## 部件拆分

1. `export-font`：由字体轮廓生成 PNG 和 SVG；两者使用同一缩放、翻转、居中矩阵。
2. `segment`：YOLO 匿名 mask → 原模板/可选概率场恢复 ID → 保存二值 PNG、boxes、classes、assignments。
3. `vectorize`：仅使用上一步 manifest 和 mask，不需要重新加载 YOLO 权重。射线/投票分配原曲线，必要时采用 boxes/最近点回退。
4. 规范化在训练坐标量化后执行。每条曲线起点为最小 `(x,y)` 锚点；保留原遍历方向。子路径按包含 C 控制点在内的最小 `(x,y)` 排序。
5. 所有新输出目录禁止覆盖；每条记录单独记录错误。错误率并非固定为零，调用方应筛选 `error == null`。

## 生成

输入仅包含图片与生成参数。采用与原训练一致的用户提示词、196 个内容槽位、196 个风格槽位、576 个图像槽位。
将风格参考图片逐张输入 SigLIP，并保持原模型的均值聚合方式。内容/风格的实际预处理从本地 SigLIP 配置读取。
图像阶段使用 temperature/top-k；图像生成的 KV cache 接续两个后缀 tag 后开始 SVG beam search。不使用目标 SVG 或目标字图作为输入；占位图仅供原 processor 的图像插槽构造。
SVG beam=1 即贪心，此时 length penalty 不影响路径选择。没有增加原代码不支持的 CFG 参数。

保存 tokenizer.json 的 ByteLevel 规则必须与输入、解码一致。加载后比较 tokenizer 后端、普通文本编码解码和全部 special token ID，禁止静默扩充词表。
模型路径中的编码器绝对路径在运行时用用户指定 SigLIP 架构配置替换；编码器权重从完整生成 checkpoint 内恢复。

已有模型的输入预处理必须一致。TTF 导出使用独立可复现的 tight-bbox 规范；它不保证与所有历史内容图片完全相同，视觉质量需在目标权重上另行评估。

## 与论文表述的对应

论文以部件实例组织 Component-SVG；本发布适配器按类别 ID 合并同类 mask，并以字典保存路径，不能单独寻址同类别的重复实例。论文的类别预测在当前适配器中通过单类 YOLO 输出与模板恢复实现。完整训练、数据集及论文评估未随此推理版本发布。详细差异见 METHOD.md。
