# CompVecFont · 中文使用说明

**CompVecFont: Component-aware Autoregressive Generation for Vector Fonts**

**AAAI 2027 已录取** · [English](README.md) · [方法与发布范围](docs/METHOD.md) · [引用](CITATION.bib)

Hao Yuan · Cheng Xu · Xing Chen · Zhouhui Lian

本仓库发布论文相关的部件拆分与生成推理代码；当前不包含权重、完整训练流程和论文数据集。

![CompVecFont 方法总览](assets/framework.png)

本项目分为两个可独立使用的部分，不包含任何神经网络权重、字体文件和训练数据。

## 1. 字形部件拆分

```text
TTF / OTF / TTC → 同坐标系的 PNG + SVG
PNG → YOLO 实例分割 → 模板恢复部件 ID → 部件 mask PNG
原始 SVG + 部件 mask → 原曲线分配 → 规范化部件 SVG
```

矢量结果来自原字体的 L/C 曲线，不是对 mask 轮廓简单描边。原算法可能按交点划分曲线并使用整条子路径回退；失败样本显式记录，不保证任意字体/字符都能成功。

## 2. 部件矢量字生成

```text
风格 TTF → 风格 PNG 目录
内容字 PNG 目录 + 风格 PNG 目录 + JSON 参数 → Janus → 生成字图与部件 SVG
```

推理不需要目标字 SVG、部件标签或训练 JSONL。每个目标随机选固定种子的 10 张风格参考图，排除同名目标字。当前模型输入/输出协议继承已有 component checkpoint。

## 安装

建议 Linux + NVIDIA CUDA，Python 3.12。仅导出字体可以使用 CPU。系统先安装 Cairo：

```bash
# Ubuntu / Debian
sudo apt-get install libcairo2 libgl1 pkg-config
conda env create -f environment.yml
conda activate font-components
# 选择与你的驱动兼容的 PyTorch 包；以下为已验证服务器版本组合。
pip install torch==2.6.0 torchvision==0.21.0 --index-url https://download.pytorch.org/whl/cu124
pip install -r requirements-runtime.txt
pip install -e . --no-deps
python -m unittest discover -s tests -v
python -m font_components --help
```

`requirements-runtime.txt` 记录验证环境的版本组合。完整全新依赖环境的下载/安装验证情况见 `docs/VALIDATION.md`，不要将源码实测等同于所有操作系统安装成功。

## 模型与辅助资产目录

```text
models/                              # 用户自行提供，不在代码包中
  segmentation.pt                    # one-class YOLO segmentation checkpoint
  component-generator/
    config.json
    model.safetensors                # 或 Hugging Face 分片及索引
    tokenizer.json
    tokenizer_config.json
    processor_config.json
  siglip-config/
    config.json                      # 与生成 checkpoint 编码器架构一致
    preprocessor_config.json
  prob_fields/                       # 可选，原流程的字符部件概率场
    字.npz
```

生成 checkpoint 必须包含内容/风格编码器及 VQ 相关完整权重，并包含保存的 ByteLevel tokenizer；普通 Janus 官方权重不能替代任务微调权重。SigLIP 配置目录仅需架构和预处理 JSON，不需要第二份 SigLIP 权重。加载时覆盖 checkpoint 中旧机器的编码器路径，不修改用户的权重文件。

代码包包含约 7.3MB 的字符部件模板 JSON；它不是模型权重。概率场未打包；默认只用几何模板匹配，指定 `--prob-fields` 可恢复原来概率场辅助匹配。没有模板的字符会报告错误，不静默分配到任意部件。

## 字体导出：拆分与风格图片共用

准备 UTF-8 字符文本 `characters.txt`（直接写字符，可换行）或单字符 JSON 列表。

```bash
python -m font_components export-font \
  --font /path/to/content.ttf --characters characters.txt --output inputs/content
python -m font_components export-font \
  --font /path/to/style.ttf --characters characters.txt --output inputs/style
```

输出 `images/<字>.png`、`svg/<字>.svg`、`glyphs.jsonl`、缺字报告 `export.json`。
TTF 的二次贝塞尔曲线转换为三次曲线。TTC 可用 `--font-index` 指定子字体。每字包围盒保持宽高比居中，默认留白 16，坐标 0–511；PNG 为 512×512，使用与分割入口一致的黑色填充和 1 像素描边。
不同的裁切/留白会影响生成风格；应尽量与权重训练时的图片预处理一致。

## mask 与部件矢量

```bash
CUDA_VISIBLE_DEVICES=0 python -m font_components segment \
  --input inputs/content/glyphs.jsonl --output outputs/masks \
  --model models/segmentation.pt --device cuda:0
# 可选：追加 --prob-fields models/prob_fields
python -m font_components vectorize \
  --masks outputs/masks/masks.jsonl --output outputs/components
```

mask 白色=部件区域、黑色=背景，512×512，与输入 PNG/SVG 对齐。`masks.jsonl` 存相对路径、部件 ID、boxes 和匹配记录；用户也可以编辑 mask 后重新运行 `vectorize`。目录结构要保持不变。
最终 `components.jsonl` 包含原始 `svg_paths` 和统一坐标取整、闭合曲线起点及曲线排序后的 `norm_svg_paths`；同时保存各部件 SVG/PNG。错误见记录中的 `error`。输入字体/原字形不会作为包的示例文件重新分发。

## 模型生成

复制并修改 `configs/generate.example.json`，里面所有相对路径均相对于该 JSON 的目录。内容/风格目录是上一步的 `images/`。

```bash
CUDA_VISIBLE_DEVICES=0 python -m font_components generate --config configs/generate.example.json
```

`generation` 可配置设备、精度、随机种子、参考张数、图像 temperature/top_k、SVG beam/length_penalty、最大 token 数。JSON 顶层指定 checkpoint、SigLIP 配置、输入输出目录及目标字符列表。

输出：

```text
outputs/generated/
  resolved_config.json
  results.jsonl                      # 参考文件名、随机种子、错误等
  U8BCD/                             # Unicode 字符码目录
    image.png                        # 模型生成的字图
    tokens.txt                       # 原始 SVG token 文本
    components.svg                   # 带部件 ID 和颜色的 SVG
    components.png
```

模型输出先验证指令、闭合、部件标签、EOS，再交给 CairoSVG，防止不完整输出使渲染器卡住；失败时保留图像和 token 文本。所有命令都要求新输出目录，避免覆盖已有结果。

## 包结构

- `font_components/fonts.py`：字体→对齐 PNG/SVG。
- `font_components/splitting.py`：mask 保存、加载和部件曲线重建。
- `font_components/generation.py`：无目标标签的目录式推理。
- `font_components/decoding.py`：从原推理脚本提取的图像采样、cache、SVG beam 逻辑。
- `font_components/tokenizer.py`：校验保存的 tokenizer 后端、token ID 和文本往返一致。
- `font_components/normalization.py`、`path_order.py`：闭合与排序、逐段几何检查。
- `janus/`：本项目实际使用的 Janus 模型实现，保留上游版权。
- `vendor/`：原部件拆分算法与模板；来源和授权状态见 `docs/THIRD_PARTY.md`。
- `tests/`：无权重的字体和路径测试。

训练实验、历史结果、服务器路径、账号、私有字体和权重均不包含在包中。本次交付范围是你指定的两条推理工作流。

## 来源与许可证

请阅读 `docs/THIRD_PARTY.md`。本仓库已经公开；拆分代码/模板的授权声明仍待项目作者补充，不能将整个仓库视为已统一采用 MIT。Janus 上游声明已保留。
