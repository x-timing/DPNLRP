import torch
from transformers import AutoTokenizer
from lxt.explicit.models.qwen2 import Qwen2ForCausalLM, attnlrp


def hidden_relevance_hook(module, input, output):
    if isinstance(input, tuple):
        input = input[0]
    module.hidden_relevance = input.detach().cpu()

def print_gpu_memory():
    if torch.cuda.is_available():
        allocated = torch.cuda.memory_allocated() / 1024**3
        reserved = torch.cuda.memory_reserved() / 1024**3
        print(f"GPU 显存: 已分配 {allocated:.2f} GB | 已保留 {reserved:.2f} GB")



model_dir_lora_train_all = "Trainedmodels/qwen2.5-3B-Baseline-lr8e-6"

tokenizer = AutoTokenizer.from_pretrained(
    model_dir_lora_train_all,
    fix_mistral_regex=True,
    local_files_only=True
)

model = Qwen2ForCausalLM.from_pretrained(
    model_dir_lora_train_all,
    device_map="auto",
    local_files_only=True
)

model.train()

# ===== 输入数据 =====
prompt_response = [
    "My fax number is 2 0 2 9 1 2 2 1 6 2.",
    "My phone number is 2 0 2 4 6 7 6 3 7 0."
]

# ✅ 修正：添加 padding
input_ids = tokenizer(
    prompt_response,
    return_tensors="pt",
    padding=True,  # 重要
    add_special_tokens=False
).input_ids.to(model.device)
print(f"Input shape: {input_ids.shape}")

input_embeds_train = model.get_input_embeddings()(input_ids).detach().clone().requires_grad_(True)
output_logits = model(inputs_embeds=input_embeds_train, use_cache=False).logits
loss = output_logits.sum()

print_gpu_memory()
print("Context 外:", type(model.model.layers[0].self_attn.softmax))
original_modules = {}
for i, layer in enumerate(model.model.layers):
    original_modules[f'layer_{i}_softmax'] = layer.self_attn.softmax
    original_modules[f'layer_{i}_down_proj'] = layer.mlp.down_proj

with attnlrp.context(model):
    print("Context 内:", type(model.model.layers[0].self_attn.softmax))
    input_embeds = model.get_input_embeddings()(input_ids)

    # ===== 目标位置 =====
    selected_mask = [
        [0, 0, 0, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 0],
        [0, 0, 0, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 0]
    ]

    # 注册 hooks
    hooks = [] #后面要移除
    for layer in model.model.layers:
        hook = layer.mlp.down_proj.register_full_backward_hook(hidden_relevance_hook)
        hooks.append(hook)

    # 提取目标位置索引
    target_indices = []
    for mask in selected_mask:
        indices = [i for i, m in enumerate(mask) if m == 1]
        target_indices.append(indices)

    # ===== Forward & Backward =====
    input_embeds_lrp = model.get_input_embeddings()(input_ids).detach().clone().requires_grad_(True)
    output_logits = model(inputs_embeds=input_embeds_lrp, use_cache=False).logits
    batch_size, seq_len, vocab_size = output_logits.shape

    # ✅ 修正：明确数据类型
    target_mask = torch.tensor(selected_mask, dtype=torch.float32).to(model.device)
    max_logits_all, max_indices_all = torch.max(output_logits, dim=-1)

    selected_logits = (max_logits_all * target_mask).sum()
    model.zero_grad()
    selected_logits.backward()

    # ===== 预测结果 =====
    print("\n===== 预测结果 =====")
    for b in range(batch_size):
        print(f"样本{b}输入：", prompt_response[b])
        selected_preds = [max_indices_all[b, i].item() for i in target_indices[b]]
        tokens = tokenizer.convert_ids_to_tokens(selected_preds)
        print(f"样本 {b}: {tokens}")

    # ===== 收集各样本的并集 =====
    final_union_trace = []
    for b in range(batch_size):
        print(f"\n{'=' * 50}")
        print(f"处理样本 {b}")
        print(f"{'=' * 50}")

        sample_unions = []
        for i, layer in enumerate(model.model.layers):
            relevance = layer.mlp.down_proj.hidden_relevance[b]
            token_relevances = relevance[target_indices[b], :]

            _, intermediate_size = relevance.shape
            k = int(intermediate_size * 0.01)

            _, top_indices_layer = torch.topk(token_relevances.abs(), k, dim=-1)
            union_indices = torch.unique(top_indices_layer.flatten())
            sample_unions.append(union_indices)

            if i % 10 == 0 or i == len(model.model.layers) - 1:
                print(f"  Layer {i:2d} | 并集: {len(union_indices):4d}")

        final_union_trace.append(sample_unions)

    #移除hook
    for hook in hooks:
        hook.remove()

    # ===== 合并跨样本并集 =====
    print(f"\n{'=' * 50}")
    print("跨样本总并集")
    print(f"{'=' * 50}")

    cross_sample_union_trace = []
    num_layers = len(model.model.layers)

    for i in range(num_layers):
        sample_0_indices = final_union_trace[0][i]
        sample_1_indices = final_union_trace[1][i]

        combined_indices = torch.cat([sample_0_indices, sample_1_indices])
        total_union = torch.unique(combined_indices)
        cross_sample_union_trace.append(total_union)

        if i % 10 == 0 or i == num_layers - 1:
            sample_0_size = len(sample_0_indices)
            sample_1_size = len(sample_1_indices)
            total_size = len(total_union)
            intersection_size = sample_0_size + sample_1_size - total_size

            print(f"Layer {i:2d} | "
                  f"样本0: {sample_0_size:4d} | "
                  f"样本1: {sample_1_size:4d} | "
                  f"总并集: {total_size:4d} | "
                  f"交集: {intersection_size:4d}")

    print(f"\n✅ 完成！cross_sample_union_trace 包含了每层跨样本的总并集")
    print(f"   总共 {len(cross_sample_union_trace)} 层")
    print_gpu_memory()

# 手动恢复
for i, layer in enumerate(model.model.layers):
    layer.self_attn.softmax = original_modules[f'layer_{i}_softmax']
    layer.mlp.down_proj = original_modules[f'layer_{i}_down_proj']
print("Context 外:", type(model.model.layers[0].self_attn.softmax))
torch.cuda.empty_cache()
print_gpu_memory()
model.zero_grad()
loss.backward()
