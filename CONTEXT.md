# SkillRL SFT 训练

这是 SkillRL 的 SFT（监督微调）训练工程：用公开的 SkillRL-SFT-Data 数据集，把 Qwen2.5-3B-Instruct 与 Qwen3-1.7B 微调成能执行 ALFWorld / WebShop / Search 三类交互任务的 agent 策略。

## Language

**Cold-start SFT（冷启动 SFT）**:
RL 之前，用教师模型生成的技能增强示范数据对基座模型做监督微调，赋予其「理解并运用技能」的基础能力。
_Avoid_: 预训练、RLHF、指令微调（泛指）

**SKILLBANK（技能库）**:
由成功轨迹蒸馏出的分层技能库，分 general skills（通用策略）与 task-specific skills（任务级启发）。
_Avoid_: 记忆库、经验池、知识库

**skill（技能）**:
从轨迹中抽象出的、可复用的高层行为模式，含 title / principle / when_to_apply。
_Avoid_: 轨迹、示范、规则

**instruction / output**:
SFT 一条样本的两列（alpaca 格式）：instruction 是注入技能后的任务提示 + 观察 + 可行动作；output 是期望的思考 + 动作。
_Avoid_: prompt / completion、question / answer

**`<think>` / `<action>` 标签**:
output 中用 `<think>…</think>` 包推理、`<action>…</action>` 包动作的标记约定。
_Avoid_: CoT 块、推理标签

**ALFWorld / WebShop / Search**:
三个交互式决策环境：具身家务（ALFWorld）、电商购物导航（WebShop）、多跳网页搜索问答（Search）。
_Avoid_: 任务、场景（泛指）

**teacher model（教师模型）**:
用于生成 SFT 示范数据的强模型（论文用 OpenAI o3）。
_Avoid_: 基座模型、参考模型
