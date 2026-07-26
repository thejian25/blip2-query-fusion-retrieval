# BLIP-2 Query–Fusion Multimodal Retrieval

基于 Salesforce LAVIS / BLIP-2 第一阶段检索框架的多模态检索改造项目。

## Overview

标准 BLIP-2 Retrieval 主要处理：

`Image ↔ Text`

本项目将任务重构为更接近真实搜索的：

`Short Business Query ↔ Image + Caption Fusion`

用户侧输入短 Query，候选侧同时利用图像与描述文本，通过 Q-Former 构造多模态 Fusion 表征。

## Core Design

```text
Business Query
   │
   └── Q-Former text branch
          ↓
      Query Feature [B, 256]

Image ── Frozen CLIP ViT-L
   │
Caption
   │
32 Learnable Query Tokens
   └── Q-Former multimodal branch
          ↓
      Fusion Feature [B, 32, 256]

Query ↔ Fusion
   ↓
Max-Sim ITC Retrieval
   ↓
Top-K Candidate Reranking
```

### 1. Query / Fusion asymmetric modeling

- Business Query：真实用户短文本查询。
- Learnable Query Tokens：BLIP-2 内部可训练查询向量，两者不是同一个概念。
- 候选端使用 Image + Caption + 32 Query Tokens 获得多向量 Fusion Representation。

### 2. Max-Sim contrastive retrieval

Query 为单向量，Fusion 保留 32 个 token 级向量。

相似度采用：

```python
score(q, f) = max_j cosine(q, f_j)
```

相比直接平均 32 个 Fusion Token，Max-Sim 更接近 late-interaction retrieval，可让 Query 与最相关的局部多模态语义进行匹配。

### 3. Multi-positive supervision

同一图像对应多条描述，因此训练时基于 `image_id` 处理多正样本，而不是把同图不同描述错误当成 negative。

### 4. Retrieval engineering

项目记录的主要工程配置包括：

- Frozen CLIP ViT-L
- image size: 364
- 32 learnable query tokens
- embedding dim: 256
- DDP multi-GPU training
- AMP
- Gradient Accumulation
- Top-128 candidate reranking

## Data Pipeline

数据结构统一为：

```json
{
  "image": "path/to/image.jpg",
  "query": "short business query",
  "text_input": [
    "description 1",
    "description 2",
    "description 3",
    "description 4",
    "description 5"
  ],
  "image_id": 123
}
```

项目中围绕 Query / Description 做了多来源数据扩充、清洗、去重、模糊图过滤以及独立 Val/Test 排除。

历史记录中训练数据由约 7 万扩充至约 12.4 万。

## Evaluation

评估不再是传统 5k Image ↔ 25k Caption，而是：

- 5,000 Business Queries
- 25,000 Image+Caption Fusion candidates
- 每个 Query 对应 5 个正确 Fusion

记录的最终指标：

| Direction | Recall Mean |
|---|---:|
| Query → Fusion | 67.90 |
| Fusion → Query | 84.37 |
| Mean | 76.14 |

> 该仓库用于展示任务重构、Fusion Representation 与 Retrieval Pipeline。原项目基于 LAVIS 修改，完整上游框架请使用 Salesforce LAVIS。

## Public Repository Scope

这里公开的是**脱敏后的核心方法与可运行数学 Demo**，不包含：

- 原始训练数据
- 商业/内部数据
- 完整 checkpoint
- 内部文件路径

## Resume Summary

> 基于 Salesforce LAVIS 重构 BLIP-2 检索链路，将标准 Image↔Text Retrieval 改造为 Short Query↔Image+Caption Fusion Retrieval；设计 Q-Former 多模态 Fusion 表征与 Max-Sim ITC，对多描述候选进行 Multi-positive 对比学习，并完成 DDP/AMP 训练与 Top-K 检索评估。
