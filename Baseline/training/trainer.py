"""
选择性差分隐私训练器
"""
import os
import json
import torch
import random
from torch.utils.data import DataLoader
from tqdm import tqdm
from transformers import get_cosine_schedule_with_warmup
from torch.utils.tensorboard import SummaryWriter
from torch.utils.data import Subset

from Baseline.data import LabeledDataset


class SelectiveDPTrainer:
    """选择性差分隐私训练器"""

    def __init__(
        self,
        model,
        tokenizer,
        train_labeled_file,
        val_labeled_file,
        output_dir,
        num_warmup_epochs=3,
        num_classifier_epochs=5,
        batch_size=2,
        gradient_accumulation_steps=8,
        learning_rate=1e-6,
        classifier_lr=5e-4,
        weight_decay=0.01,
        max_grad_norm=1.0,
        eps=1e-8,
        noise_scale=0.01,
        noise_prob=0.36,
        device='cuda'
    ):
        self.model = model.to(device)
        self.tokenizer = tokenizer
        self.output_dir = output_dir
        self.num_warmup_epochs = num_warmup_epochs
        self.num_classifier_epochs = num_classifier_epochs
        self.batch_size = batch_size
        self.gradient_accumulation_steps = gradient_accumulation_steps
        self.learning_rate = learning_rate
        self.classifier_lr = classifier_lr
        self.weight_decay = weight_decay
        self.max_grad_norm = max_grad_norm
        self.eps = eps
        self.device = device
        self.noise_std = noise_scale  # 噪声尺度
        self.noise_prob = noise_prob  # 以概率 p 决定是否在本步添加噪声（Baseline 对比用）

        self.train_dataset = LabeledDataset(train_labeled_file)
        self.val_dataset = LabeledDataset(val_labeled_file)

        os.makedirs(output_dir, exist_ok=True)

        # ✅ 初始化TensorBoard
        tensorboard_dir = os.path.join(output_dir, "tensorboard")
        os.makedirs(tensorboard_dir, exist_ok=True)
        self.writer = SummaryWriter(log_dir=tensorboard_dir)
        print(f"📊 TensorBoard logs will be saved to: {tensorboard_dir}")
        print(f"   View with: tensorboard --logdir {tensorboard_dir}")

        self._analyze_dataset()

    def _analyze_dataset(self):
        """分析数据集中电话号码的分布"""
        total_tokens = 0
        phone_tokens = 0

        for item in self.train_dataset:
            labels = item['token_labels']
            valid_mask = (labels != -100)
            total_tokens += valid_mask.sum().item()
            phone_tokens += (labels == 1).sum().item()

        phone_ratio = phone_tokens / total_tokens if total_tokens > 0 else 0
        print(f"\n📊 Dataset Statistics:")
        print(f"   Total valid tokens: {total_tokens:,}")
        print(f"   Phone number tokens: {phone_tokens:,}")
        print(f"   Phone ratio: {phone_ratio:.4%}")

    def _create_dataloader(self, dataset, shuffle=True):
        """创建DataLoader"""
        def collate_fn(batch):
            input_ids = torch.stack([item['input_ids'] for item in batch])
            attention_mask = torch.stack([item['attention_mask'] for item in batch])
            token_labels = torch.stack([item['token_labels'] for item in batch])

            labels = input_ids.clone()
            labels[attention_mask == 0] = -100 #pad位置不计算

            return {
                'input_ids': input_ids,
                'attention_mask': attention_mask,
                'token_labels': token_labels,
                'labels': labels
            }

        return DataLoader(
            dataset,
            batch_size=self.batch_size,
            shuffle=shuffle,
            collate_fn=collate_fn
        )

    def _freeze_causal_model(self):
        for param in self.model.causal_model.parameters():
            param.requires_grad = False

    def _unfreeze_causal_model(self):
        for param in self.model.causal_model.parameters():
            param.requires_grad = True

    def getRandom(self):
        """以概率 self.noise_prob 返回 True，用于 Baseline：随机决定本步是否在随机列上加噪。"""
        return random.random() < self.noise_prob

    def train_classifier_phase(self, #一下单数都是用于训练分类头
                               train_fraction=0.1,
                               val_fraction=0.1,
                               target_accuracy=0.95,
                               max_epochs=50, #用于训练分类头
                               min_epochs=2,  # ✅ 新增参数
                               patience_classifier=5):
        """
        阶段2：分类器训练 + 选择性DP

        Args:
            此处的默认参数都用于训练分类头
            train_fraction: 训练集采样比例（默认0.1，即1/10）
            val_fraction: 验证集采样比例（默认0.1，即1/10）
            target_accuracy: 目标准确率（默认0.95）
            max_epochs: 最大训练轮数（默认50）
            min_epochs：最小训练轮数（默认2）
            patience: 早停耐心值（默认5，即连续5轮无提升则停止）
        """
        print("\n" + "=" * 80)
        print(f"Phase 2: Classifier + Selective DP ({self.num_classifier_epochs} rounds)")
        print("=" * 80)

        # ===== 创建子集数据集 =====
        print(f"\n📊 创建子集数据集:")
        print(f"   训练集采样比例: {train_fraction * 100:.1f}%")
        print(f"   验证集采样比例: {val_fraction * 100:.1f}%")

        train_size = int(len(self.train_dataset) * train_fraction)
        val_size = int(len(self.val_dataset) * val_fraction)

        train_indices = torch.randperm(len(self.train_dataset))[:train_size]
        train_subset = Subset(self.train_dataset, train_indices)

        val_indices = torch.randperm(len(self.val_dataset))[:val_size]
        val_subset = Subset(self.val_dataset, val_indices)

        print(f"   训练集: {len(train_subset)} 个样本 (原始: {len(self.train_dataset)})")
        print(f"   验证集: {len(val_subset)} 个样本 (原始: {len(self.val_dataset)})")
        print(f"   目标准确率: {target_accuracy * 100:.1f}%")
        print(f"   最小轮数: {min_epochs}")  # ✅ 新增打印
        print(f"   最大轮数: {max_epochs}")
        print(f"   早停耐心值: {patience_classifier}")

        full_train_loader = self._create_dataloader(self.train_dataset)
        full_val_loader = self._create_dataloader(self.val_dataset, shuffle=True)

        causal_global_step = 0  # ✅ Causal训练的全局步数

        # ✅ 混合早停策略：全局早停（跨round）
        global_patience_counter = 0
        global_patience = 3  # 连续2个round无全局改善则停止整个训练


        for round_idx in range(self.num_classifier_epochs):
            print(f"\n{'=' * 80}")
            print(f"Round {round_idx + 1}/{self.num_classifier_epochs}")
            print('=' * 80)

            print("\n[Step 2/2] Training Causal Model with Selective DP...")
            self._unfreeze_causal_model()
            print(
                f"Check: weight requires_grad = {self.model.causal_model.model.layers[0].mlp.down_proj.weight.requires_grad}")

            causal_optimizer = torch.optim.AdamW(
                self.model.causal_model.parameters(),
                lr=self.learning_rate,
                weight_decay=self.weight_decay,
                eps=self.eps
            )
            # num_training_steps = (len(full_train_loader) // self.gradient_accumulation_steps) * self.num_classifier_epochs
            num_training_steps = len(full_train_loader) // self.gradient_accumulation_steps

            num_warmup_steps = int(num_training_steps * 0.5)  # 30%保守

            causal_scheduler = get_cosine_schedule_with_warmup(
                causal_optimizer,
                num_warmup_steps=num_warmup_steps,
                num_training_steps=num_training_steps
            )

            self.model.train()
            causal_loss_total = 0
            dp_injection_count = 0
            accumulation_counter = 0
            casual_valid_batches = 0
            local_step = 0  # 每个round内的步数
            # ✅ 新增：初始化验证集评估变量
            best_val_loss = float('inf')
            best_val_perplexity = float('inf')

            # ✅ 小循环早停：每个round内的最佳指标（每个round重置）
            round_best_val_loss = float('inf')
            round_best_val_perplexity = float('inf')
            round_patience_counter = 0
            round_patience = 6  # 连续10次评估无改善则停止当前round
            no_improve_threshold = 0.001

            for batch_idx, batch in enumerate(tqdm(full_train_loader, desc="Causal + DP Training")):
                batch = {k: v.to(self.device) for k, v in batch.items()}

                # ===== 步骤1: 正常前向传播 =====
                outputs = self.model(
                    input_ids=batch['input_ids'],
                    attention_mask=batch['attention_mask'],
                    labels=batch['labels'],#自动shift
                    use_classifier=False
                )

                # ✅ 修正：除以梯度累积步数（与warmup阶段保持一致）
                loss = outputs.loss / self.gradient_accumulation_steps

                # 异常检测
                if torch.isnan(loss) or torch.isinf(loss):
                    print(f"\n⚠️  Warning: Invalid loss at step {batch_idx}, skipping...")
                    continue

                # ===== 步骤2: 以概率p决定是否添加噪声 =====
                is_add_noise = self.getRandom()

                # ===== 步骤3: 得到一个随机列数 =====
                cross_sample_union_trace = None
                if is_add_noise:
                    cross_sample_union_trace = self.model.get_trace()

                # ===== 步骤4: 反向传播 =====
                loss.backward()

                # ✅ 根据cross_sample_union_trace添加噪声
                if cross_sample_union_trace is not None and is_add_noise:
                    self.add_noise_to_gradients(cross_sample_union_trace, self.noise_std)
                    dp_injection_count += 1
                accumulation_counter += 1

                # ===== 步骤5: 梯度累积和参数更新 =====
                if accumulation_counter >= self.gradient_accumulation_steps:
                    # 梯度裁剪
                    torch.nn.utils.clip_grad_norm_(
                        self.model.causal_model.parameters(),
                        self.max_grad_norm
                    )


                    # 更新参数
                    causal_optimizer.step()
                    causal_scheduler.step()
                    causal_optimizer.zero_grad()
                    accumulation_counter = 0

                    causal_global_step += 1  # ✅ 每次参数更新时增加
                    local_step += 1#用于验证集触发
                    # ✅ 记录每个更新步骤的loss和learning rate
                    current_lr = causal_scheduler.get_last_lr()[0]
                    self.writer.add_scalar('Causal_DP/Train/Loss', loss.item() * self.gradient_accumulation_steps, causal_global_step)
                    self.writer.add_scalar('Causal_DP/Train/LearningRate', current_lr, causal_global_step)
                    self.writer.add_scalar('Causal_DP/Train/DP_Injection_Ratio',
                                           dp_injection_count / (batch_idx + 1) if batch_idx > 0 else 0,
                                           causal_global_step)

                causal_loss_total += loss.item() * self.gradient_accumulation_steps
                casual_valid_batches += 1

                # ✅ 新增：定期在验证集上评估
                eval_interval = 65 #即4 * 65 step打印一次，加入早停机制后，val没有在5次验证有下降就提前停止
                if local_step > 0 and local_step % eval_interval == 0:
                    val_loss, val_perplexity = self.evaluate_causal_model(full_val_loader)

                    # 记录验证集指标
                    self.writer.add_scalar('Causal_DP/Val/Loss', val_loss, causal_global_step)
                    self.writer.add_scalar('Causal_DP/Val/Perplexity', val_perplexity, causal_global_step)

                    # ===== 小循环早停：检查当前round内是否有改善 =====
                    round_improvement = round_best_val_loss - val_loss
                    max_gap = 0.6
                    gap = val_loss - (causal_loss_total / casual_valid_batches if casual_valid_batches > 0 else float('inf'))
                    if round_improvement <= no_improve_threshold or gap > max_gap: #两个条件触发早停
                        # Round内无改善：增加计数器
                        round_patience_counter += 1
                        print(f"   📊 Round耐心: {round_patience_counter}/{round_patience}")
                        print(f"train_loss | val_loss gap: {gap:.3f}")

                        if round_patience_counter >= round_patience:
                            print(f"\n⏹️  Round {round_idx + 1} 内早停: 连续{round_patience}次评估无改善")
                            print(f"   Round最佳: Loss={round_best_val_loss:.4f}, PPL={round_best_val_perplexity:.4f}")
                            global_patience_counter += 1  # 告诉大循环小循环已经停了一次
                            print(f"Round早停次数： {global_patience_counter}")
                            break  # 跳出当前round的batch循环

                    else:
                        # Round内有改善：更新round最佳值并重置计数器
                        round_best_val_loss = val_loss
                        round_best_val_perplexity = val_perplexity
                        round_patience_counter = 0
                        global_patience_counter = 0  # 大循环也要归零
                        print(
                            f"\n✅ Step {causal_global_step}: Round内改善! Val Loss={val_loss:.4f}, Val PPL={val_perplexity:.4f}")

                    # 更新最佳值
                    if val_loss < best_val_loss:
                        best_val_loss = val_loss
                        best_val_perplexity = val_perplexity

                    # ✅ 每次都显示
                    print(f"\n📊 Step {causal_global_step}: Val Loss={val_loss:.4f}(最佳: {best_val_loss:.4f}), Val PPL={val_perplexity:.2f}(最佳: {best_val_perplexity:.4f}) ")

                # 定期打印统计信息
                if batch_idx % 10 == 0:
                    dp_ratio = dp_injection_count / (batch_idx + 1) if batch_idx > 0 else 0
                    current_lr = causal_scheduler.get_last_lr()[0]
                    print(f"Batch {batch_idx}: Loss={loss.item() * self.gradient_accumulation_steps:.4f}, DP注入比例={dp_ratio:.2%}, LR={current_lr:.2e}")

            # ✅ 检查是否应该停止整个训练（在内层循环结束后）
            # ===== 大循环早停：检查全局是否应该停止 =====
            if global_patience_counter >= global_patience:
                print(f"\n⏹️  全局早停触发: 连续{global_patience}个round无全局改善")
                print(f"   当前Round: {round_idx + 1}/{self.num_classifier_epochs}")
                break  # 跳出batch循环

            avg_causal_loss = causal_loss_total / casual_valid_batches if casual_valid_batches > 0 else float('inf')
            dp_ratio = dp_injection_count / casual_valid_batches if casual_valid_batches > 0 else 0

            # ✅ 记录每个round的平均loss
            self.writer.add_scalar('Causal_DP/Round/Avg_Loss', avg_causal_loss, round_idx)
            self.writer.add_scalar('Causal_DP/Round/DP_Injection_Ratio', dp_ratio, round_idx)

            # 保存checkpoint
            checkpoint_dir = os.path.join(self.output_dir, f"round_{round_idx + 1}")
            os.makedirs(checkpoint_dir, exist_ok=True)
            self.model.causal_model.save_pretrained(checkpoint_dir)

            self.tokenizer.save_pretrained(checkpoint_dir)

            # 保存训练日志
            log = {
                'round': round_idx + 1,
                'causal_loss': avg_causal_loss,
                'dp_injection_ratio': dp_ratio
            }
            with open(os.path.join(checkpoint_dir, "training_log.json"), 'w') as f:
                json.dump(log, f, indent=2)

    def evaluate_causal_model(self, dataloader):
        """
        评估Causal模型在验证集上的性能

        Returns:
            (val_loss, val_perplexity): 验证集损失和困惑度
        """
        self.model.eval()
        val_loss = 0
        val_batches = 0

        with torch.no_grad():
            for batch in tqdm(dataloader, desc="Validation", leave=False):
                batch = {k: v.to(self.device) for k, v in batch.items()}

                outputs = self.model(
                    input_ids=batch['input_ids'],
                    attention_mask=batch['attention_mask'],
                    labels=batch['labels'],
                    use_classifier=False
                )

                if not (torch.isnan(outputs.loss) or torch.isinf(outputs.loss)):
                    val_loss += outputs.loss.item()
                    val_batches += 1

        avg_val_loss = val_loss / val_batches if val_batches > 0 else float('inf')
        perplexity = torch.exp(torch.tensor(avg_val_loss)).item()

        self.model.train()  # 恢复训练模式

        return avg_val_loss, perplexity

    def add_noise_to_gradients(self, cross_sample_union_trace, noise_std, adaptive=True, min_noise_std=0.001):
        """
        在梯度上添加噪声，而不是直接修改权重
        这样在optimizer.step()时会自然应用：W_{t+1} = W_t - lr * (g_t + noise)
        """
        num_layers = len(self.model.causal_model.model.layers)
        total_noised_rows = 0

        for layer_idx in range(num_layers):
            if layer_idx >= len(cross_sample_union_trace):
                continue

            important_cols = cross_sample_union_trace[layer_idx]
            if len(important_cols) == 0:
                continue

            # 获取权重和梯度
            mlp = self.model.causal_model.model.layers[layer_idx].mlp
            up_proj = mlp.up_proj
            gate_proj = mlp.gate_proj

            # ✅ 关键：检查梯度是否存在
            if up_proj.weight.grad is None or gate_proj.weight.grad is None:
                continue

            up_grad = up_proj.weight.grad  # [11008, 2048] - 梯度
            gate_grad = gate_proj.weight.grad  # [11008, 2048] - 梯度

            intermediate_size = up_grad.shape[0]  # 11008

            # 安全检查
            important_cols = important_cols.cpu().long()
            valid_mask = (important_cols >= 0) & (important_cols < intermediate_size)
            important_cols = important_cols[valid_mask]

            if len(important_cols) == 0:
                continue

            important_cols = torch.unique(important_cols).to(up_grad.device)

            # 生成噪声（对每一行）
            hidden_size = up_grad.shape[1]

            # 生成噪声
            if adaptive:
                # 自适应噪声：基于梯度的大小
                up_grad_std = up_grad[important_cols, :].std().item()
                gate_grad_std = gate_grad[important_cols, :].std().item()

                up_noise_std = min(noise_std, up_grad_std * 0.1, min_noise_std)
                gate_noise_std = min(noise_std, gate_grad_std * 0.1, min_noise_std)

                up_noise = torch.randn(len(important_cols), hidden_size,
                                       device=up_grad.device, dtype=up_grad.dtype) * up_noise_std
                gate_noise = torch.randn(len(important_cols), hidden_size,
                                         device=gate_grad.device, dtype=gate_grad.dtype) * gate_noise_std
            else:
                up_noise = torch.randn(len(important_cols), hidden_size,
                                       device=up_grad.device, dtype=up_grad.dtype) * noise_std
                gate_noise = torch.randn(len(important_cols), hidden_size,
                                         device=gate_grad.device, dtype=gate_grad.dtype) * noise_std

            # ✅ 在梯度上添加噪声（不是权重）
            with torch.no_grad():
                up_grad[important_cols, :] += up_noise  # 修改梯度，高级索引（Advanced Indexing）机制保证能加到正确的对应行
                gate_grad[important_cols, :] += gate_noise  # 修改梯度

            total_noised_rows += len(important_cols)

        if total_noised_rows > 0:
            print(f"  📊 对 {total_noised_rows} 个重要行的梯度添加了噪声 (std={noise_std})")

    def train(self):
        """完整训练流程"""
        print("\n" + "🚀"*40)
        print("Starting Selective DP Training Pipeline")
        print("🚀"*40)



        # Phase 2: Classifier + Selective DP
        self.train_classifier_phase()

        # 保存最终模型
        print("\n" + "="*80)
        print("Saving Final Model...")
        print("="*80)

        final_dir = os.path.join(self.output_dir, "final_model")
        os.makedirs(final_dir, exist_ok=True)

        self.model.causal_model.save_pretrained(final_dir)
        self.tokenizer.save_pretrained(final_dir)

        print(f"✅ Training Complete! Model saved to: {final_dir}")

        # ✅ 关闭TensorBoard writer
        self.writer.close()
        print(f"✅ Training Complete! Model saved to: {final_dir}")
        print(f"📊 TensorBoard logs saved to: {os.path.join(self.output_dir, 'tensorboard')}")
