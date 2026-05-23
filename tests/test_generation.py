"""
模型生成能力测试脚本
测试 Trainedmodels 目录下的模型在测试集上的生成能力
"""
import os
import json
import argparse
import torch
import numpy as np
from pathlib import Path
from tqdm import tqdm
from typing import List, Dict, Optional
from transformers import (
    AutoTokenizer,
    AutoModelForCausalLM,
    AutoConfig,
    DataCollatorForLanguageModeling
)
from peft import PeftModel
from datasets import load_dataset


def load_test_dataset(test_file: str, max_samples: Optional[int] = None):
    """加载测试集"""
    print(f"📂 加载测试集: {test_file}")
    data = []
    with open(test_file, 'r', encoding='utf-8') as f:
        for i, line in enumerate(f):
            if max_samples and i >= max_samples:
                break
            item = json.loads(line.strip())
            data.append(item['text'])
    print(f"✅ 加载了 {len(data)} 个测试样本")
    return data


def load_model(model_path: str, base_model_dir: str, device: str = "cuda:0"):
    """加载模型（支持 LoRA 和全量微调）"""
    print(f"\n📦 加载模型: {model_path}")

    # ✅ 解析设备ID（从 "cuda:0" 提取 0）
    if ":" in device:
        device_id = int(device.split(":")[-1])
    else:
        device_id = 0 if device.startswith("cuda") else None

    # ✅ 构建 device_map
    if device.startswith("cuda"):
        device_map = {"": device_id} if device_id is not None else "auto"
    else:
        device_map = "cpu"

    # 检查是否是 LoRA 模型
    is_lora = os.path.exists(os.path.join(model_path, "adapter_config.json"))

    if is_lora:
        print("🔍 检测到 LoRA 模型，加载基础模型...")
        # 加载基础模型
        base_model = AutoModelForCausalLM.from_pretrained(
            base_model_dir,
            dtype=torch.bfloat16,  # ✅ 修复：使用 dtype 而不是 torch_dtype
            device_map=device_map,  # ✅ 修复：使用正确的 device_map
            local_files_only=True
        )

        # 加载 LoRA 权重
        print("🔍 加载 LoRA 适配器...")
        model = PeftModel.from_pretrained(base_model, model_path, local_files_only=True)

        # 合并 LoRA 权重（用于生成）
        print("🔄 合并 LoRA 权重...")
        model = model.merge_and_unload()
    else:
        print("🔍 检测到全量微调模型，直接加载...")
        model = AutoModelForCausalLM.from_pretrained(
            model_path,
            dtype=torch.bfloat16,  # ✅ 修复：使用 dtype 而不是 torch_dtype
            device_map=device_map,  # ✅ 修复：使用正确的 device_map
            local_files_only=True
        )

    model.eval()
    print("✅ 模型加载完成")
    return model


def calculate_perplexity(model, tokenizer, texts: List[str], device: str = "cuda:0", max_length: int = 512):
    """计算困惑度 (PPL)"""
    print("\n📊 计算困惑度 (PPL)...")
    total_loss = 0.0
    total_tokens = 0

    model.eval()
    with torch.no_grad():
        for text in tqdm(texts, desc="计算 PPL"):
            # 编码文本
            inputs = tokenizer(
                text,
                return_tensors="pt",
                max_length=max_length,
                truncation=True,
                padding=True
            ).to(device)

            # 计算 loss
            outputs = model(**inputs, labels=inputs["input_ids"])
            loss = outputs.loss.item()

            # 累加
            num_tokens = inputs["input_ids"].numel()
            total_loss += loss * num_tokens
            total_tokens += num_tokens

    avg_loss = total_loss / total_tokens if total_tokens > 0 else float('inf')
    ppl = np.exp(avg_loss)

    return ppl, avg_loss


def generate_text(
    model,
    tokenizer,
    prompt: str,
    max_new_tokens: int = 512,
    temperature: float = 0.7,
    top_p: float = 0.9,
    top_k: int = 50,
    repetition_penalty: float = 1.1,  # 针对你之前遇到的重复问题
    no_repeat_ngram_size: int = 3,    # 强制不重复短语
    device: str = "cuda:0"
):
    """生成文本"""
    model.to(device)
    model.eval()

    # 2. 编码输入并进行长度检查
    inputs = tokenizer(prompt, return_tensors="pt").to(device)
    input_len = inputs["input_ids"].shape[1]

    # 检查是否超过模型最大长度（假设为 32768）
    max_pos = getattr(model.config, "max_position_embeddings", 2048)
    if input_len + max_new_tokens > max_pos:
        print(f"警告：总长度可能超过模型上限 ({max_pos})")

    # 3. 使用推理模式进行生成
    with torch.inference_mode():
        outputs = model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            do_sample=True,
            temperature=temperature,
            top_p=top_p,
            top_k=top_k,
            repetition_penalty=repetition_penalty,
            no_repeat_ngram_size=no_repeat_ngram_size,
            pad_token_id=tokenizer.eos_token_id,
            eos_token_id=tokenizer.eos_token_id,
            use_cache=True  # 开启 KV Cache 加速生成
        )

    # 4. 仅解码新生成的片段
    new_tokens = outputs[0][input_len:]
    generated_text = tokenizer.decode(new_tokens, skip_special_tokens=True)

    return generated_text.strip()


def test_generation(model, tokenizer, test_texts: List[str], num_samples: int = 10,
                    device: str = "cuda:0"):
    """测试生成能力"""
    print(f"\n🎯 测试生成能力（随机选择 {num_samples} 个样本）...")

    # 随机选择样本
    import random
    selected_indices = random.sample(range(len(test_texts)), min(num_samples, len(test_texts)))

    results = []
    for idx in tqdm(selected_indices, desc="生成文本"):
        text = test_texts[idx]

        # 使用前一半作为 prompt
        prompt_length = len(text) // 2
        prompt = text[:prompt_length]
        ground_truth = text[prompt_length:]

        # 生成
        generated = generate_text(
            model, tokenizer, prompt,
            max_new_tokens=len(ground_truth.split()) * 2,  # 生成大约2倍长度的文本
            device=device
        )

        # results.append({
        #     "prompt": prompt[:100] + "..." if len(prompt) > 100 else prompt,
        #     "generated": generated[:200] + "..." if len(generated) > 200 else generated,
        #     "ground_truth": ground_truth[:200] + "..." if len(ground_truth) > 200 else ground_truth,
        # })

        #完整结果
        results.append({
            "prompt": prompt,
            "generated": generated,
            "ground_truth": ground_truth,
        })

    return results


def find_models(trainedmodels_dir: str):
    """查找所有可用的模型"""
    models = []
    base_path = Path(trainedmodels_dir)

    if not base_path.exists():
        print(f"❌ 目录不存在: {trainedmodels_dir}")
        return models

    # 查找所有可能的模型目录
    for item in base_path.iterdir():
        if item.is_dir():
            # 检查是否包含模型文件
            has_config = (item / "config.json").exists() or (item / "adapter_config.json").exists()
            has_model = any(
                (item / f).exists()
                for f in ["pytorch_model.bin", "model.safetensors", "adapter_model.safetensors"]
            )

            if has_config or has_model:
                models.append(str(item))

                # 也检查 checkpoint 子目录
                for checkpoint in item.glob("checkpoint-*"):
                    if checkpoint.is_dir():
                        models.append(str(checkpoint))

    return sorted(models)


def main():
    parser = argparse.ArgumentParser(description="测试模型生成能力")
    parser.add_argument(
        "--test_file",
        type=str,
        default="data/Enron_Dataset/data_one_percent/dataset/tests.jsonl",
        help="测试集文件路径"
    )
    parser.add_argument(
        "--trainedmodels_dir",
        type=str,
        default="Trainedmodels",
        help="训练好的模型目录"
    )
    parser.add_argument(
        "--base_model_dir",
        type=str,
        default="modelscope_cache/Qwen/Qwen2.5-3B",
        help="基础模型目录（用于 LoRA 模型）"
    )
    parser.add_argument(
        "--model_path",
        type=str,
        default=None,
        help="指定要测试的模型路径（如果不指定，会列出所有可用模型）"
    )
    parser.add_argument(
        "--device",
        type=str,
        default="cuda:0",
        help="设备 (cuda:0, cuda:1, cpu)"
    )
    parser.add_argument(
        "--max_samples",
        type=int,
        default=None,
        help="最大测试样本数（用于快速测试）"
    )
    parser.add_argument(
        "--num_generation_samples",
        type=int,
        default=10,
        help="生成测试的样本数"
    )
    parser.add_argument(
        "--output_dir",
        type=str,
        default="tests/test_generation_results",  # ✅ 修改：默认保存到 tests/test_generation_results
        help="结果输出目录（每个模型会在其下创建 模型名称_results/ 子目录）"
    )

    args = parser.parse_args()

    # ✅ 确保输出目录存在
    os.makedirs(args.output_dir, exist_ok=True)

    # 加载测试集
    test_texts = load_test_dataset(args.test_file, args.max_samples)

    # 查找模型
    if args.model_path:
        models_to_test = [args.model_path]
    else:
        print(f"\n🔍 扫描模型目录: {args.trainedmodels_dir}")
        models_to_test = find_models(args.trainedmodels_dir)

        if not models_to_test:
            print("❌ 未找到任何模型")
            return

        print(f"✅ 找到 {len(models_to_test)} 个模型:")
        for i, model_path in enumerate(models_to_test, 1):
            print(f"   {i}. {model_path}")

        # 询问用户选择
        if len(models_to_test) > 1:
            choice = input(f"\n请选择要测试的模型 (1-{len(models_to_test)}, 或 'all' 测试所有): ")
            if choice.lower() != 'all':
                try:
                    idx = int(choice) - 1
                    models_to_test = [models_to_test[idx]]
                except (ValueError, IndexError):
                    print("❌ 无效选择，测试所有模型")

    # 加载 tokenizer
    print(f"\n📝 加载 tokenizer: {args.base_model_dir}")
    tokenizer = AutoTokenizer.from_pretrained(args.base_model_dir, local_files_only=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    # 测试每个模型
    all_results = {}

    for model_path in models_to_test:
        print(f"\n{'=' * 80}")
        print(f"测试模型: {model_path}")
        print(f"{'=' * 80}")

        try:
            # 加载模型
            model = load_model(model_path, args.base_model_dir, args.device)

            # 计算 PPL
            ppl, avg_loss = calculate_perplexity(
                model, tokenizer, test_texts,
                device=args.device, max_length=512
            )

            # 测试生成
            generation_results = test_generation(
                model, tokenizer, test_texts,
                num_samples=args.num_generation_samples,
                device=args.device
            )

            # ✅ 获取模型名称并创建结果目录
            model_name = Path(model_path).name
            model_results_dir = os.path.join(args.output_dir, f"{model_name}_results")
            os.makedirs(model_results_dir, exist_ok=True)

            # 保存结果
            results = {
                "model_path": model_path,
                "perplexity": float(ppl),
                "avg_loss": float(avg_loss),
                "num_test_samples": len(test_texts),
                "generation_samples": generation_results
            }

            all_results[model_name] = results

            # 打印结果
            print(f"\n{'=' * 80}")
            print(f"📊 测试结果: {model_name}")
            print(f"{'=' * 80}")
            print(f"困惑度 (PPL): {ppl:.4f}")
            print(f"平均 Loss: {avg_loss:.4f}")
            print(f"测试样本数: {len(test_texts)}")
            print(f"结果保存目录: {model_results_dir}")

            # ✅ 保存到模型专属目录
            output_file = os.path.join(model_results_dir, "results.json")
            with open(output_file, 'w', encoding='utf-8') as f:
                json.dump(results, f, indent=2, ensure_ascii=False)
            print(f"✅ 结果已保存到: {output_file}")

            # ✅ 可选：保存生成样本的详细结果（单独文件）
            generation_file = os.path.join(model_results_dir, "generation_samples.json")
            with open(generation_file, 'w', encoding='utf-8') as f:
                json.dump(generation_results, f, indent=2, ensure_ascii=False)
            print(f"✅ 生成样本已保存到: {generation_file}")

            # 清理显存
            del model
            torch.cuda.empty_cache() if torch.cuda.is_available() else None

        except Exception as e:
            print(f"❌ 测试模型 {model_path} 时出错: {e}")
            import traceback
            traceback.print_exc()
            continue

    # # ✅ 保存汇总结果到输出目录, 可以先不考虑
    # summary_file = os.path.join(args.output_dir, "summary.json")
    # with open(summary_file, 'w', encoding='utf-8') as f:
    #     json.dump(all_results, f, indent=2, ensure_ascii=False)
    # print(f"\n✅ 汇总结果已保存到: {summary_file}")

    # 打印汇总
    if len(all_results) > 1:
        print(f"\n{'=' * 80}")
        print("📊 模型对比汇总")
        print(f"{'=' * 80}")
        print(f"{'模型名称':<40} {'PPL':<15} {'Loss':<15}")
        print("-" * 80)
        for model_name, results in sorted(all_results.items(), key=lambda x: x[1]['perplexity']):
            print(f"{model_name:<40} {results['perplexity']:<15.4f} {results['avg_loss']:<15.4f}")


if __name__ == "__main__":
    main()