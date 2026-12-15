"""
CS336 Assignment 1 — Text Generation

加载训练完成的 TinyStories Transformer，
使用 BPE Tokenizer 编码 Prompt，
调用现有 Decoder 进行自回归文本生成。

最终输出：
1. 至少 256 个生成 Token（或直到 EOS）。
2. 完整生成文本。
3. 生成文本及其解码参数。
"""

import argparse
from pathlib import Path

import torch

from cs336_basics.nn import TransformerLM, generate
from cs336_basics.tokenizer import Tokenizer


# ==================================================
# 1. 实验配置
# ==================================================

CHECKPOINT_PATH = "checkpoints/lr-1e-3-327m.pt"

VOCAB_PATH = "data/tinystories_bpe_10000/vocab.pkl"
MERGES_PATH = "data/tinystories_bpe_10000/merges.pkl"

OUTPUT_PATH = "outputs/generated_text.txt"

VOCAB_SIZE = 10000
CONTEXT_LENGTH = 256
NUM_LAYERS = 4
D_MODEL = 512
NUM_HEADS = 16
D_FF = 1344
ROPE_THETA = 10000.0

EOS_TOKEN = "<|endoftext|>"

# Decoder 参数
MAX_NEW_TOKENS = 256
TEMPERATURE = 0.8
TOP_P = 0.9

SEED = 42


# ==================================================
# 2. 初始化模型
# ==================================================

def load_model(device: str) -> TransformerLM:

    model = TransformerLM(
        vocab_size=VOCAB_SIZE,
        context_length=CONTEXT_LENGTH,
        num_layers=NUM_LAYERS,
        d_model=D_MODEL,
        num_heads=NUM_HEADS,
        d_ff=D_FF,
        rope_theta=ROPE_THETA,
        device=device,
        use_rmsnorm=True,
        norm_position="pre",
        use_rope=True,
        ffn_type="swiglu",
    )

    # 加载 Checkpoint
    checkpoint = torch.load(
        CHECKPOINT_PATH,
        map_location="cpu",
        weights_only=True,
    )

    model.load_state_dict(
        checkpoint["model_state_dict"]
    )

    iteration = checkpoint["iteration"]

    del checkpoint

    model.eval()

    print(f"Checkpoint: {CHECKPOINT_PATH}")
    print(f"Training Iterations: {iteration}")

    num_parameters = sum(
        p.numel()
        for p in model.parameters()
    )

    print(f"Model Parameters: {num_parameters:,}")

    return model


# ==================================================
# 3. 加载 Tokenizer
# ==================================================

def load_tokenizer() -> Tokenizer:

    tokenizer = Tokenizer.from_files(
        vocab_filepath=VOCAB_PATH,
        merges_filepath=MERGES_PATH,
        special_tokens=[EOS_TOKEN],
    )

    eos_token_id = tokenizer.token_to_id[
        EOS_TOKEN.encode("utf-8")
    ]

    if not 0 <= eos_token_id < VOCAB_SIZE:
        raise ValueError(
            f"EOS Token ID {eos_token_id} "
            f"is outside model vocabulary."
        )

    print(f"Tokenizer Vocabulary: {len(tokenizer.vocab)}")
    print(f"EOS Token ID: {eos_token_id}")

    return tokenizer


# ==================================================
# 4. 文本生成
# ==================================================

def main() -> None:

    # --------------------------------------------------
    # 4.1 设置随机种子
    # --------------------------------------------------

    torch.manual_seed(SEED)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(SEED)

    # --------------------------------------------------
    # 4.2 选择设备
    # --------------------------------------------------

    device = (
        "cuda"
        if torch.cuda.is_available()
        else "cpu"
    )

    print(f"\nDevice: {device}")

    # --------------------------------------------------
    # 4.3 加载模型和 Tokenizer
    # --------------------------------------------------

    model = load_model(device)

    tokenizer = load_tokenizer()

    eos_token_id = tokenizer.token_to_id[
        EOS_TOKEN.encode("utf-8")
    ]

    # --------------------------------------------------
    # 4.4 设置 Prompt
    # --------------------------------------------------

    prompt = "Once upon a time,"

    prompt_ids = torch.tensor(
        tokenizer.encode(prompt),
        dtype=torch.long,
        device=device,
    )

    print(f"\nPrompt: {prompt}")
    print(f"Prompt Tokens: {prompt_ids.numel()}")

    # --------------------------------------------------
    # 4.5 调用 Decoder
    # --------------------------------------------------

    print("\nGenerating text...\n")

    generated_ids = generate(
        model=model,
        prompt_ids=prompt_ids,
        max_new_tokens=MAX_NEW_TOKENS,
        eos_token_id=eos_token_id,
        context_length=CONTEXT_LENGTH,
        temperature=TEMPERATURE,
        top_p=TOP_P,
    )

    # --------------------------------------------------
    # 4.6 处理 EOS Token
    # --------------------------------------------------

    generated_tokens = generated_ids[
        prompt_ids.numel():
    ].tolist()

    stopped_by_eos = eos_token_id in generated_tokens

    if stopped_by_eos:

        eos_position = generated_tokens.index(
            eos_token_id
        )

        generated_tokens = generated_tokens[
            :eos_position
        ]

    # --------------------------------------------------
    # 4.7 解码生成文本
    # --------------------------------------------------

    output_ids = (
        prompt_ids.tolist()
        + generated_tokens
    )

    generated_text = tokenizer.decode(
        output_ids
    )

    print("=" * 70)
    print("Generated Text")
    print("=" * 70)

    print(generated_text)

    print("\n" + "=" * 70)
    print("Generation Information")
    print("=" * 70)

    print(f"Generated Tokens: {len(generated_tokens)}")
    print(f"Stopped by EOS: {stopped_by_eos}")
    print(f"Temperature: {TEMPERATURE}")
    print(f"Top-p: {TOP_P}")

    # --------------------------------------------------
    # 4.8 保存生成结果
    # --------------------------------------------------

    output_path = Path(OUTPUT_PATH)

    output_path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    with open(
        output_path,
        "w",
        encoding="utf-8",
    ) as f:

        f.write(f"Checkpoint: {CHECKPOINT_PATH}\n")
        f.write(f"Prompt: {prompt}\n")
        f.write(f"Generated Tokens: {len(generated_tokens)}\n")
        f.write(f"Temperature: {TEMPERATURE}\n")
        f.write(f"Top-p: {TOP_P}\n")
        f.write(f"Stopped by EOS: {stopped_by_eos}\n\n")

        f.write(generated_text)

    print(f"\nGeneration saved to: {output_path}")


# ==================================================
# 5. 程序入口
# ==================================================

if __name__ == "__main__":
    main()