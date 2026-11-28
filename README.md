# LEGION + UI 图像真伪检测项目

本项目在 [LEGION 官方代码](https://github.com/opendatalab/LEGION)基础上增加了 CLIP 整图分类头、XMU 小样本 Demo 微调和无需登录的 Web UI。当前稳定版本提供整图真假分类；`mask` 分支提供分类后按 2×2 重叠图块做实验性定位。模型权重、数据集、环境和运行结果不包含在仓库中。

## 模式与结果

| 模式 | 入口 | 输出 | 状态 |
| --- | --- | --- | --- |
| `classification` | 冻结 CLIP ViT-L/14-336 + MLP 头 | `classification.json`：`real` / `synthetic` / `uncertain` 与合成分数 | 当前 Demo 默认 |
| `localization` | LEGION-LE | `mask.png`、`explanation.json` | 原始定位实验 |
| `tiled`（仅 `mask` 分支） | 先分类，合成图再按图块运行 LEGION-LE | 分类结果、拼接 mask、解释 | 实验性；尚待 GPU 实测 |

`score_synthetic` 是模型分数，未经过概率校准；mask 覆盖率不是“图片由 AI 生成的比例”。当前 XMU Demo 阈值 `0.5619306862354279` 来自训练图，不应视作跨数据集通用阈值。`mask` 分支将 `LEGION_INFER_MODE=tiled` 后，先对全部输入做整图分类；只有 `synthetic` 才依次送入四个相互重叠 20% 的图块定位，按像素并集合成整图 mask。`real` 和 `uncertain` 不显示 mask。分类和定位分别运行，避免双模型同时占显存，GPU 推理仍需实测。

## 当前 AutoDL 实例启动

项目目录为 `/root/autodl-tmp/LEGION`。先在 AutoDL 控制台开启 GPU，并确认存在：

- 推理环境：`/root/autodl-tmp/conda/envs/legion`
- UI 环境：`/root/autodl-tmp/venvs/legion-ui`
- CLIP 模型：`/root/autodl-tmp/models/clip-vit-large-patch14-336`
- 当前分类头：`training_runs/xmu_demo_head_20261111_v2/best_head.pt`（在本地数据盘，Git 不包含）
- 定位模式另需 `/root/autodl-tmp/models/legion_LE`

配置参考 [ui/.env.example](ui/.env.example)。当前实例若已有 `ui/.env`，保留其权重路径；设置 `LEGION_INFER_MODE=classification` 并重启 UI。可执行：

```bash
cd /root/autodl-tmp/LEGION
tmux new-session -d -s legion_ui "bash -lc '/root/autodl-tmp/LEGION/ui/start.sh 2>&1 | tee -a /root/autodl-tmp/logs/legion_ui.log'"
tmux attach -t legion_ui
```

按 `Ctrl+B`、`D` 退出 tmux 查看而不中止服务。浏览器打开 AutoDL 映射的 8000 端口即可使用，**无需用户名和密码**。检查服务：`curl http://127.0.0.1:8000/api/health`。`inference_available=true` 才能进行新推理；无 GPU 时仍可打开网页及查看历史结果。

## 使用方式与文件位置

上传 JPG、JPEG、PNG、BMP 或 WebP，点击检测后在页面查看类别、分数及可用的定位结果。一次最多 20 张，每张最多 20 MiB、5000 万像素。同名图需先删除旧图。上传和推理运行期间的删除操作互斥。

- 原图：`inference_data/`
- 结果：`outputs/inference/<原图文件名>/classification.json`，定位模式另有 `mask.png`、`explanation.json`、`generation_meta.json`
- UI 日志：`/root/autodl-tmp/logs/legion_ui.log`
- 推理日志：`/root/autodl-tmp/logs/legion_ui_inference.log`
- 接口：`/api/health`、`/api/images`、`/api/upload`、`/api/infer`、`/api/infer/status`、`/api/results`

若页面可打开却不能推理，先查 `/api/health` 的 `message`，再核对 GPU、环境、检查点与配置。切换模式或权重后需重启 UI。定位脚本入口为 [scripts/loc_exp/infer.sh](scripts/loc_exp/infer.sh)，当前保守配置为 256 生成 token、batch 1、worker 0、单进程 CUDA 分配上限 90%。

## final 分支新版界面

`final` 基于 `mask` 分支，采用定稿 UI：正式页面的 HTML、CSS 与交付压缩包中的 `static/` 原文件逐字节一致，JavaScript 仅适配原有接口、分类结果及错误处理。启动方式和后端配置沿用上文，直接打开网页使用，**没有用户名、密码或登录步骤**。

点击“开始检测”会调用原有推理流程；实际模式仍由 `ui/.env` 的 `LEGION_INFER_MODE` 决定。如需先分类再分块定位，设置 `tiled` 后重启服务。此次前端替换没有更改本机环境文件、模型、阈值或生成 token 参数。

页面“AI 生成 / 非 AI / 不确定”取自整图分类结果。白色 mask 表示疑似 AI 痕迹，覆盖率只说明定位区域大小；空 mask 不会改变整图分类结论。没有 mask 时显示“暂无 Mask”，缺少分类结果时显示“未知”。

解释文本保留定稿的 Google 在线翻译（英语到简体中文），需要浏览器能够访问该接口；失败时回退原文。轮询间隔仍为 2000ms。压缩包中的 `preview.html` 是预览样例，不作为服务入口；其中的后端、依赖和启动脚本也未替换现有实现。

本次验收仅执行静态检查：JavaScript 语法、HTML/CSS 与交付版本一致性、DOM/资源/API 引用、后端 Python 语法及差异审查；未启动服务或执行 GPU 推理。静态检查记录见 [ui/STATIC_CHECKS.md](ui/STATIC_CHECKS.md)。

## 实验结果及解释

| 实验 | 结果 | 可说明的范围 |
| --- | --- | --- |
| ProGAN 同源去重测试 | 7802/7967，97.93% | 仅同源分类 |
| ProGAN 头直接测试 XMU | 45/100 | 跨数据集下降明显 |
| XMU100 Demo 微调后同批复核 | 100/100 | 训练图回测，非独立测试 |
| 10 张独立实拍图 | 9/10 判为真实，1 张误报 | 样本很少 |
| SynthScars 官方定位 Test-500，64-token | 369/500 空 mask | 旧生成长度设置 |
| SynthScars 分层抽样 50 张，256-token | 空 mask 25→1；前景 macro F1 12.08%→33.45% | 50 张配置复测，非全 500 指标 |

因此当前分类头适合固定素材 Demo，但未证明对新拍实景或不同生成器有可靠泛化能力。定位模型亦未达到高精度分割要求。不要把 XMU 训练图回测写成独立测试准确率。

## 代码结构与复现

- `ui/`：FastAPI 服务、静态前端及 UI 测试；依赖见 [ui/requirements.lock.txt](ui/requirements.lock.txt)。
- `scripts/cls/`：整图分类、ProGAN 训练和 XMU Demo 微调；批量分类入口为 [classify_directory.py](scripts/cls/classify_directory.py)。
- `scripts/loc_exp/`、`model/`、`eval/`：LEGION 定位推理、模型与评估。
- `mmdet/`、`third_party/mmcv/`：项目使用的兼容代码；需按 LEGION 上游环境要求安装其依赖。
- `requirements/`：上游依赖文件。数据集、CLIP 与 LEGION 权重须按 [上游仓库](https://github.com/opendatalab/LEGION)说明和本机配置另行准备。迁移机器时还需修改 `ui/start.sh`、`ui/.env`、定位脚本中的 AutoDL 绝对路径。

UI 测试：

```bash
cd /root/autodl-tmp/LEGION
PYTHONPATH=ui /root/autodl-tmp/venvs/legion-ui/bin/python -m pytest -q ui/tests
```

本仓库不提交 `.env`、成员图片、模型权重、原始日志与运行目录。历史实验记录仍保留在当前机器数据盘；上表是随版本发布的摘要。原作者与论文请参见 [LEGION 官方仓库](https://github.com/opendatalab/LEGION)及 [论文](https://arxiv.org/abs/2503.15264)。
