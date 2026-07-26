# Architecture Notes

## Tensor Flow

```text
Image
[B, 3, 364, 364]
   ↓
Frozen CLIP ViT-L
   ↓
Visual Tokens

Caption Tokens + 32 Learnable Query Tokens
   ↓
Q-Former Cross-Attention
   ↓
Fusion Hidden States
[B, 32, hidden]
   ↓
vision_proj + L2 norm
   ↓
Fusion Features
[B, 32, 256]
```

Business Query:

```text
Query text
   ↓
Q-Former text branch
   ↓
CLS hidden state
   ↓
text_proj + L2 norm
   ↓
[B, 256]
```

Retrieval:

```text
Query [B,256]
    ×
Fusion [N,32,256]
    ↓
32 token similarities
    ↓
max over 32
    ↓
Query–Fusion score
```

## Project Boundary

本项目没有重新设计 Q-Former 底层 Transformer。

主要修改集中在：

- 输入数据流
- Query / Fusion 表征
- ITC 目标
- Multi-positive label
- Retrieval evaluation
- Dataset schema
