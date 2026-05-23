"""
选择性差分隐私训练器
"""
import os
import json
import torch
from torch.utils.data import DataLoader
from tqdm import tqdm
from transformers import get_cosine_schedule_with_warmup
from torch.utils.tensorboard import SummaryWriter
from torch.utils.data import Subset

from OurMethod.data import LabeledDataset
from test import input_ids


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

    def _freeze_classifier(self):
        for param in self.model.token_classifier.parameters():
            param.requires_grad = False

    def _unfreeze_classifier(self):
        for param in self.model.token_classifier.parameters():
            param.requires_grad = True

    def evaluate_classifier(self, dataloader):
        """评估分类头性能"""
        self.model.eval()
        total_correct = 0
        total_tokens = 0
        total_phone_correct = 0
        total_phone_tokens = 0

        with torch.no_grad():
            for batch in dataloader:
                batch = {k: v.to(self.device) for k, v in batch.items()}

                outputs = self.model(
                    input_ids=batch['input_ids'],
                    attention_mask=batch['attention_mask'],
                    token_labels=batch['token_labels'],
                    use_classifier=True
                )

                predictions = torch.argmax(outputs.logits, dim=-1)
                labels = batch['token_labels']

                valid_mask = (labels != -100)
                correct = (predictions == labels) & valid_mask

                total_correct += correct.sum().item()
                total_tokens += valid_mask.sum().item()

                phone_mask = (labels == 1)
                phone_correct = (predictions == labels) & phone_mask
                total_phone_correct += phone_correct.sum().item()
                total_phone_tokens += phone_mask.sum().item()

        accuracy = total_correct / total_tokens if total_tokens > 0 else 0
        phone_accuracy = total_phone_correct / total_phone_tokens if total_phone_tokens > 0 else 0

        return {
            'accuracy': accuracy,
            'phone_accuracy': phone_accuracy,
            'total_tokens': total_tokens,
            'phone_tokens': total_phone_tokens
        }

    def train_warmup_phase(self):
        """阶段1：Warmup训练"""
        print("\n" + "="*80)
        print(f"Phase 1: Warmup Training ({self.num_warmup_epochs} epochs)")
        print("="*80)

        self._freeze_classifier()
        self._unfreeze_causal_model()

        train_loader = self._create_dataloader(self.train_dataset)
        val_loader = self._create_dataloader(self.val_dataset, shuffle=False)

        optimizer = torch.optim.AdamW(
            self.model.causal_model.parameters(),
            lr=self.learning_rate,
            weight_decay=self.weight_decay,
            eps=self.eps
        )

        num_training_steps = (len(train_loader) // self.gradient_accumulation_steps) * self.num_warmup_epochs
        # num_warmup_steps = num_training_steps // 10  # 10% warmup 抖动有点大
        num_warmup_steps = int(num_training_steps * 0.3) #30%

        scheduler = get_cosine_schedule_with_warmup(
            optimizer,
            num_warmup_steps=num_warmup_steps,
            num_training_steps=num_training_steps
        )

        global_step = 0  # ✅ 用于TensorBoard的全局步数

        for epoch in range(self.num_warmup_epochs):
            print(f"\n--- Warmup Epoch {epoch + 1}/{self.num_warmup_epochs} ---")

            # 训练
            self.model.train()
            epoch_loss = 0
            valid_batches = 0
            accumulation_counter = 0  # ✅ 新增：独立的累积计数器
            progress_bar = tqdm(train_loader, desc=f"Training")

            for step, batch in enumerate(progress_bar):
                batch = {k: v.to(self.device) for k, v in batch.items()} #确保数据和模型在同一设备上，k={'input_ids', 'attention_mask', 'labels'}

                # ✅ 标准float32前向传播
                outputs = self.model(
                    input_ids=batch['input_ids'],
                    attention_mask=batch['attention_mask'],
                    labels=batch['labels'],
                    use_classifier=False
                )

                loss = outputs.loss / self.gradient_accumulation_steps #要得到的累积梯度

                if torch.isnan(loss) or torch.isinf(loss):
                    print(f"\n⚠️  Warning: Invalid loss at step {step}, skipping...")
                    print(self.tokenizer.decode(batch['input_ids'][0])) #查看数据集:没什么问题
                    print(self.tokenizer.decode(batch['input_ids'][0]))
                    # optimizer.zero_grad() #放弃了之前的梯度
                    # accumulation_counter = 0
                    continue

                # ✅ 标准反向传播
                loss.backward()
                accumulation_counter += 1

                if accumulation_counter >= self.gradient_accumulation_steps:
                    # ✅ 梯度裁剪
                    torch.nn.utils.clip_grad_norm_(
                        self.model.causal_model.parameters(),
                        self.max_grad_norm
                    )

                    # ✅ 更新参数
                    optimizer.step()
                    scheduler.step()  # 每步更新
                    optimizer.zero_grad()
                    accumulation_counter = 0
                    global_step += 1  # ✅ 每次参数更新时增加

                epoch_loss += loss.item() * self.gradient_accumulation_steps
                valid_batches += 1

                # ✅ 记录每个batch的训练loss（如果更新了参数）
                if accumulation_counter == 0:  # 刚更新完参数
                    current_lr = scheduler.get_last_lr()[0]
                    self.writer.add_scalar('Warmup/Train/Loss', loss.item() * self.gradient_accumulation_steps,
                                           global_step)
                    self.writer.add_scalar('Warmup/Train/LearningRate', current_lr, global_step)

                # 获取当前学习率
                current_lr = scheduler.get_last_lr()[0]
                progress_bar.set_postfix({
                    'loss': f'{loss.item() * self.gradient_accumulation_steps:.4f}', #这个才对
                    'lr': f'{current_lr:.2e}'  # 科学计数法显示
                })

            avg_loss = epoch_loss / valid_batches if valid_batches > 0 else float('inf')

            # 验证
            self.model.eval()
            val_loss = 0
            val_batches = 0
            with torch.no_grad():
                for batch in tqdm(val_loader, desc="Validation"):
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

            # ✅ 记录每个epoch的平均loss
            self.writer.add_scalar('Warmup/Epoch/Train_Loss', avg_loss, epoch)
            self.writer.add_scalar('Warmup/Epoch/Val_Loss', avg_val_loss, epoch)

            print(f"Epoch {epoch+1} - Train Loss: {avg_loss:.4f}, Val Loss: {avg_val_loss:.4f}")

            # 保存checkpoint
            checkpoint_dir = os.path.join(self.output_dir, f"warmup_epoch_{epoch+1}")
            os.makedirs(checkpoint_dir, exist_ok=True)
            self.model.causal_model.save_pretrained(checkpoint_dir)
            self.tokenizer.save_pretrained(checkpoint_dir)

    def hidden_relevance_hook(self, module, input, output):
        if isinstance(input, tuple):
            input = input[0]
        module.hidden_relevance = input.detach().cpu()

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

        train_loader = self._create_dataloader(train_subset)
        val_loader = self._create_dataloader(val_subset, shuffle=True)
        full_train_loader = self._create_dataloader(self.train_dataset)
        full_val_loader = self._create_dataloader(self.val_dataset, shuffle=True)

        classifier_global_step = 0  # ✅ 分类器训练的全局步数
        causal_global_step = 0  # ✅ Causal训练的全局步数

        # ✅ 混合早停策略：全局早停（跨round）
        global_patience_counter = 0
        global_patience = 2  # 连续2个round无全局改善则停止整个训练


        for round_idx in range(self.num_classifier_epochs):
            print(f"\n{'=' * 80}")
            print(f"Round {round_idx + 1}/{self.num_classifier_epochs}")
            print('=' * 80)

            # ===== Step 1: 训练分类器（使用子集，达到目标准确率后停止）=====
            print("\n[Step 1/2] Training Token Classifier (Subset Training)...")
            self._freeze_causal_model()
            self._unfreeze_classifier()

            classifier_optimizer = torch.optim.AdamW(
                self.model.token_classifier.parameters(),
                lr=self.classifier_lr,
                weight_decay=self.weight_decay,
                eps=self.eps
            )

            # ✅ 添加学习率调度器（Cosine Annealing with Warmup）
            # 计算总训练步数（基于最大epoch数）
            num_training_steps = len(train_loader) * max_epochs
            num_warmup_steps = int(num_training_steps * 0.1)  # 10% warmup

            classifier_scheduler = get_cosine_schedule_with_warmup(
                classifier_optimizer,
                num_warmup_steps=num_warmup_steps,
                num_training_steps=num_training_steps
            )

            print(f"   学习率调度: Cosine Annealing with Warmup")
            print(f"   总训练步数: {num_training_steps}")
            print(f"   Warmup步数: {num_warmup_steps} ({num_warmup_steps / num_training_steps * 100:.1f}%)")

            # 训练分类器直到达到目标准确率
            best_val_accuracy = 0.0
            patience_counter = 0
            epoch = 0
            global_step = 0  # ✅ 用于学习率调度

            while epoch < max_epochs:
                epoch += 1
                self.model.train()
                classifier_loss_total = 0
                classifier_valid_batches = 0

                for batch in tqdm(train_loader, desc=f"Classifier Epoch {epoch}"):
                    batch = {k: v.to(self.device) for k, v in batch.items()}

                    outputs = self.model(
                        input_ids=batch['input_ids'],
                        attention_mask=batch['attention_mask'],
                        token_labels=batch['token_labels'],
                        use_classifier=True
                    )

                    loss = outputs.loss

                    if torch.isnan(loss) or torch.isinf(loss):
                        classifier_optimizer.zero_grad()
                        continue

                    loss.backward()

                    torch.nn.utils.clip_grad_norm_(
                        self.model.token_classifier.parameters(),
                        self.max_grad_norm
                    )

                    # ✅ 更新优化器和学习率调度器
                    classifier_optimizer.step()
                    classifier_scheduler.step()  # ✅ 每步更新学习率
                    classifier_optimizer.zero_grad()

                    global_step += 1
                    classifier_loss_total += loss.item()
                    classifier_valid_batches += 1

                    # ✅ 记录每个batch的训练loss和learning rate
                    current_lr = classifier_scheduler.get_last_lr()[0]
                    self.writer.add_scalar('Classifier/Train/Loss', loss.item(), classifier_global_step)
                    self.writer.add_scalar('Classifier/Train/LearningRate', current_lr, classifier_global_step)

                avg_classifier_loss = classifier_loss_total / classifier_valid_batches if classifier_valid_batches > 0 else float('inf')

                # ✅ 获取当前学习率用于显示
                current_lr = classifier_scheduler.get_last_lr()[0]

                # 评估分类器（在验证集子集上）
                metrics = self.evaluate_classifier(val_loader)
                val_accuracy = metrics['accuracy']
                phone_accuracy = metrics['phone_accuracy']

                # ✅ 记录每个epoch的验证指标
                self.writer.add_scalar('Classifier/Epoch/Train_Loss', avg_classifier_loss, epoch)
                self.writer.add_scalar('Classifier/Epoch/Val_Accuracy', val_accuracy, epoch)
                self.writer.add_scalar('Classifier/Epoch/Val_Phone_Accuracy', phone_accuracy, epoch)
                self.writer.add_scalar('Classifier/Epoch/LearningRate', current_lr, epoch)

                print(f"Epoch {epoch} - Loss: {avg_classifier_loss:.4f}, "
                      f"Acc: {val_accuracy:.4f}, "
                      f"Phone Acc: {phone_accuracy:.4f}, "
                      f"LR: {current_lr:.2e}")  # ✅ 显示当前学习率

                # 检查是否达到目标准确率
                if val_accuracy >= target_accuracy:
                    if epoch >= min_epochs:  # ✅ 使用参数
                        print(f"\n✅ 达到目标准确率 {target_accuracy * 100:.1f}%! (当前: {val_accuracy * 100:.2f}%)")
                        print(f"   停止分类器训练，共训练 {epoch} 轮")
                        break
                    else:
                        print(f"\n📊 已达目标准确率，但继续训练至最小轮数 (当前:{epoch}/{min_epochs})")

                # 早停机制
                if val_accuracy > best_val_accuracy:
                    best_val_accuracy = val_accuracy
                    patience_counter = 0
                else:
                    patience_counter += 1
                    if patience_counter >= patience_classifier:
                        if epoch >= min_epochs:  # ✅ 使用参数
                            print(f"\n⏹️  早停触发: {patience_classifier} 轮无提升")
                            print(f"   最佳准确率: {best_val_accuracy * 100:.2f}%")
                            print(f"   停止分类器训练，共训练 {epoch} 轮")
                            break
                        else:
                            print(f"\n📊 早停触发但未达最小轮数，继续训练 (当前:{epoch}/{min_epochs})")
                            patience_counter = 0  # 重置计数器，继续训练

            # # 最终评估（在完整验证集上）
            # print(f"\n📊 最终评估 (完整验证集):")
            # full_val_loader = self._create_dataloader(self.val_dataset, shuffle=False)
            # final_metrics = self.evaluate_classifier(full_val_loader)
            # print(f"   准确率: {final_metrics['accuracy']:.4f}")
            # print(f"   电话号码准确率: {final_metrics['phone_accuracy']:.4f}")
            # # ✅ 记录最终评估结果
            # self.writer.add_scalar('Classifier/Final/Val_Accuracy', final_metrics['accuracy'], round_idx)
            # self.writer.add_scalar('Classifier/Final/Val_Phone_Accuracy', final_metrics['phone_accuracy'], round_idx)

            # ===== Step 2: 带选择性DP的Causal训练（使用完整数据集）=====
            print("\n[Step 2/2] Training Causal Model with Selective DP...")
            self._freeze_classifier()
            self._unfreeze_causal_model()
            print(
                f"Check: weight requires_grad = {self.model.causal_model.model.layers[0].mlp.down_proj.weight.requires_grad}")

            causal_optimizer = torch.optim.AdamW(
                self.model.causal_model.parameters(),
                lr=self.learning_rate,
                weight_decay=self.weight_decay,
                eps=self.eps
            )
            num_training_steps = (len(full_train_loader) // self.gradient_accumulation_steps) * self.num_warmup_epochs
            # num_warmup_steps = num_training_steps // 10
            num_warmup_steps = int(num_training_steps * 0.3)  # 30%保守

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
            round_patience = 5  # 连续3次评估无改善则停止当前round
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

                # ===== 步骤2: 使用分类器预测电话token =====
                phone_mask = self.model.get_phone_token_mask(outputs)
                del outputs
                torch.cuda.empty_cache()

                # ===== 步骤3: LRP分析（如果存在电话token） =====
                cross_sample_union_trace = None
                if phone_mask.sum() > 0:
                    cross_sample_union_trace = self.model.analyze_with_lrp(
                        input_ids=batch['input_ids'],
                        selected_mask=phone_mask,
                        top_k_ratio=0.01
                    )

                # ===== 步骤4: 反向传播 =====
                loss.backward()

                # ✅ 根据cross_sample_union_trace添加噪声
                if cross_sample_union_trace is not None and phone_mask.sum() > 0:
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

                    # # ✅ 根据cross_sample_union_trace添加噪声，个人认为加噪的步骤应该放在loss.backward()后立即执行
                    # if cross_sample_union_trace is not None and phone_mask.sum() > 0:
                    #     self._add_noise_to_important_weights(cross_sample_union_trace, self.noise_std)
                    #     dp_injection_count += 1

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

                        if round_patience_counter >= round_patience:
                            print(f"\n⏹️  Round {round_idx + 1} 内早停: 连续{round_patience}次评估无改善")
                            print(f"   Round最佳: Loss={round_best_val_loss:.4f}, PPL={round_best_val_perplexity:.4f}")
                            global_patience_counter += 1  # 告诉大循环小循环已经停了一次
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
            torch.save(
                self.model.token_classifier.state_dict(),
                os.path.join(checkpoint_dir, "token_classifier.pt")
            )
            self.tokenizer.save_pretrained(checkpoint_dir)

            # 保存训练日志
            log = {
                'round': round_idx + 1,
                'classifier_loss': avg_classifier_loss,
                # 'classifier_metrics': final_metrics,
                'classifier_epochs': epoch,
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

    # def _add_noise_to_important_weights(self, cross_sample_union_trace, noise_std, adaptive=True, min_noise_std=0.001):
    #     """
    #     根据cross_sample_union_trace对重要  《《《权重位置》》》  添加噪声
    #
    #     权重结构说明：
    #     - down_proj.weight: [hidden_size, intermediate_size] = [2048, 11008]
    #     - up_proj.weight:   [intermediate_size, hidden_size] = [11008, 2048]
    #     - gate_proj.weight: [intermediate_size, hidden_size] = [11008, 2048]
    #
    #     important_cols 是 intermediate_size 维度的索引，对应 up_proj 和 gate_proj 的行索引
    #     """
    #     num_layers = len(self.model.causal_model.model.layers)
    #     total_noised_rows = 0
    #
    #     for layer_idx in range(num_layers):
    #         if layer_idx >= len(cross_sample_union_trace):
    #             continue
    #
    #         important_cols = cross_sample_union_trace[layer_idx]
    #
    #         if len(important_cols) == 0:
    #             continue
    #
    #         # 获取权重
    #         mlp = self.model.causal_model.model.layers[layer_idx].mlp
    #         up_proj = mlp.up_proj
    #         gate_proj = mlp.gate_proj
    #
    #         up_weight = up_proj.weight  # [11008, 2048]
    #         gate_weight = gate_proj.weight  # [11008, 2048]
    #         intermediate_size = up_weight.shape[0]  # 11008
    #
    #         # 安全检查
    #         important_cols = important_cols.cpu().long()
    #         valid_mask = (important_cols >= 0) & (important_cols < intermediate_size)
    #         important_cols = important_cols[valid_mask]
    #
    #         if len(important_cols) == 0:
    #             continue
    #
    #         important_cols = torch.unique(important_cols).to(up_weight.device)
    #
    #         # 生成噪声（对每一行）
    #         hidden_size = up_weight.shape[1]
    #
    #         # 生成噪声
    #         if adaptive:
    #             # ✅ 自适应噪声：基于权重的大小
    #             up_weight_std = up_weight[important_cols, :].std().item()
    #             gate_weight_std = gate_weight[important_cols, :].std().item()
    #
    #             # 噪声尺度 = min(noise_std, weight_std * 0.1)
    #             up_noise_std = min(noise_std, up_weight_std * 0.1, min_noise_std)
    #             gate_noise_std = min(noise_std, gate_weight_std * 0.1, min_noise_std)
    #
    #             up_noise = torch.randn(len(important_cols), hidden_size,
    #                                    device=up_weight.device, dtype=up_weight.dtype) * up_noise_std
    #             gate_noise = torch.randn(len(important_cols), hidden_size,
    #                                      device=gate_weight.device, dtype=gate_weight.dtype) * gate_noise_std
    #         else:
    #             # 原始方法
    #             up_noise = torch.randn(len(important_cols), hidden_size,
    #                                    device=up_weight.device, dtype=up_weight.dtype) * noise_std
    #             gate_noise = torch.randn(len(important_cols), hidden_size,
    #                                      device=gate_weight.device, dtype=gate_weight.dtype) * noise_std
    #
    #         # 在对应行上添加噪声
    #         with torch.no_grad():
    #             up_weight[important_cols, :] += up_noise  # ✅ 行索引
    #             gate_weight[important_cols, :] += gate_noise  # ✅ 行索引
    #
    #         total_noised_rows += len(important_cols)
    #
    #     if total_noised_rows > 0:
    #         print(f"  📊 对 {total_noised_rows} 个重要行添加了噪声 (std={noise_std})")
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

        # # Phase 1: Warmup
        # self.train_warmup_phase()
        #
        # warmup_end_dir = os.path.join(self.output_dir, "warmup_end_model")
        # os.makedirs(warmup_end_dir, exist_ok=True)
        #
        # self.model.causal_model.save_pretrained(warmup_end_dir)
        # torch.save(
        #     self.model.token_classifier.state_dict(),
        #     os.path.join(warmup_end_dir, "token_classifier.pt")
        # )
        # self.tokenizer.save_pretrained(warmup_end_dir)
        # print(f"✅ Warm up Phase Training Complete! Model saved to: {warmup_end_dir}")



        # Phase 2: Classifier + Selective DP
        self.train_classifier_phase()

        # 保存最终模型
        print("\n" + "="*80)
        print("Saving Final Model...")
        print("="*80)

        final_dir = os.path.join(self.output_dir, "final_model")
        os.makedirs(final_dir, exist_ok=True)

        self.model.causal_model.save_pretrained(final_dir)
        torch.save(
            self.model.token_classifier.state_dict(),
            os.path.join(final_dir, "token_classifier.pt")
        )
        self.tokenizer.save_pretrained(final_dir)

        print(f"✅ Training Complete! Model saved to: {final_dir}")

        # ✅ 关闭TensorBoard writer
        self.writer.close()
        print(f"✅ Training Complete! Model saved to: {final_dir}")
        print(f"📊 TensorBoard logs saved to: {os.path.join(self.output_dir, 'tensorboard')}")
