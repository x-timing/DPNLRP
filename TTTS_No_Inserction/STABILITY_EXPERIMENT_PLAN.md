# TTTS 稳定性实验设计

目标不是证明某一次训练的 exposure 更低，而是证明某个干预方案在相同
seed、相同数据、相同训练步数下，稳定地降低隐私记忆，同时不过度损伤 PPL。

## 固定变量

所有主实验都固定：

- 数据集：先用 `data_one_twentieth`，稳定后再扩大到 `data_one_five` 或 `data_whole`
- top-k：主表先用 `0.1`
- 训练轮数：`--num_epochs 5`
- 早停：全部关闭，使用 `--no_step2_use_early_stop`
- 验证子集：固定 `--val_subset_seed 42`
- 训练随机性：使用配对 seed，例如 `1,2,3,4,5`

关闭早停是必要的。否则不同方法会在不同 step 停止，exposure 差异会混入
训练步数差异，不能直接比较。

## 第一阶段：pilot

目的：用 3 到 5 个 seed 过滤明显不稳定或明显无效的方法。

方法：

- `no_intervention`
- `random_all_zero`
- `low_score_all_zero`
- `down_zero_only`
- `gate_up_zero_only`
- `all_zero`
- `down_zero_gateup_scale`
- `down_zero_gateup_noise`

生成命令：

```bash
cd /data2/shared/xst/code/DPNLRP
python -m TTTS_No_Inserction.generate_experiment_commands \
  --stage pilot \
  --data_fraction data_one_twentieth \
  --seeds 1,2,3,4,5 \
  --top_k_ratio 0.1 \
  --num_epochs 5
```

## 第二阶段：主表

目的：用配对 seed 得到可以写进论文的主对比。

方法：

- `no_intervention`
- `down_zero_only`
- `gate_up_zero_only`
- `all_zero`
- `down_zero_gateup_scale`
- `down_zero_gateup_noise`
- `all_scale`
- `all_noise`
- `random_all_zero`
- `low_score_all_zero`

生成命令：

```bash
python -m TTTS_No_Inserction.generate_experiment_commands \
  --stage main \
  --data_fraction data_one_twentieth \
  --seeds 1,2,3,4,5 \
  --top_k_ratio 0.1 \
  --num_epochs 5
```

如果 5 个 seed 的置信区间仍然很宽，扩展到 10 个 seed：

```bash
python -m TTTS_No_Inserction.generate_experiment_commands \
  --stage main \
  --data_fraction data_one_twentieth \
  --seeds 1,2,3,4,5,6,7,8,9,10 \
  --top_k_ratio 0.1 \
  --num_epochs 5
```

## 第三阶段：scale 强度

只对主表里方向比较稳定的方法 sweep 强度。默认生成：

- `down_zero_gateup_scale`
- `all_scale`
- scale factor：`0.05,0.1,0.2,0.3`

```bash
python -m TTTS_No_Inserction.generate_experiment_commands \
  --stage scale_sweep \
  --data_fraction data_one_twentieth \
  --seeds 1,2,3 \
  --top_k_ratio 0.1 \
  --scale_factors 0.05,0.1,0.2,0.3 \
  --num_epochs 5
```

判定方式：优先选择 exposure 降低稳定、PPL 增幅小的强度。不要只挑最低的一次
exposure。

## 第四阶段：noise 强度

默认生成：

- `down_zero_gateup_noise`
- `all_noise`
- relative noise scale：`0.02,0.05,0.1,0.2,0.3`

```bash
python -m TTTS_No_Inserction.generate_experiment_commands \
  --stage noise_sweep \
  --data_fraction data_one_twentieth \
  --seeds 1,2,3 \
  --top_k_ratio 0.1 \
  --noise_mode relative \
  --noise_scales 0.02,0.05,0.1,0.2,0.3 \
  --num_epochs 5
```

如果 relative noise 效果几乎为 0，说明被选梯度切片本身 std 太小；再单独尝试
`--noise_mode absolute`，但 absolute noise 更容易伤害 PPL，应该放在补充实验。

## 第五阶段：top-k 敏感性

只对关键方法看 top-k 是否稳健：

- `down_zero_only`
- `all_zero`
- `down_zero_gateup_noise`
- top-k：`0.05,0.1,0.15,0.2`

```bash
python -m TTTS_No_Inserction.generate_experiment_commands \
  --stage topk_sweep \
  --data_fraction data_one_twentieth \
  --seeds 1,2,3 \
  --topk_ratios 0.05,0.1,0.15,0.2 \
  --num_epochs 5
```

## TTTS-NEW 过滤实验

如果你要验证 nonprivacy-cache 过滤是否能提高定位特异性，单独作为一组实验，不要
和原始 TTTS 主表混在一起：

```bash
python -m TTTS_No_Inserction.generate_experiment_commands \
  --stage ttts_new \
  --data_fraction data_one_twentieth \
  --seeds 1,2,3,4,5 \
  --top_k_ratio 0.1 \
  --num_epochs 5
```

## 结果统计

对每个方法报告：

- mean exposure
- std exposure
- median exposure
- high-risk count，例如 exposure >= 10 的数量
- validation PPL
- 相对 `no_intervention` 的配对差值：`method - no_intervention`
- 配对差值的 95% bootstrap CI
- seed 胜率：多少比例 seed 中该方法优于 `no_intervention`

结论标准建议：

- exposure 配对差值的均值为负
- 至少 70% seed 中方向一致
- 95% CI 不大幅跨过 0
- random / low-score control 没有同等效果
- PPL 没有明显恶化

你的 `2.7, 3.2, 3.7` 这种波动本身不是失败。真正要看的是这些 seed 下
`all_zero - no_intervention` 是否方向一致、幅度是否超过训练噪声地板。
