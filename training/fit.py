"""Assistant-only loss. Run in the PyTorch environment."""

import json
import os
import random
from pathlib import Path

import torch
from peft import LoraConfig, get_peft_model
from transformers import AutoModelForCausalLM, AutoTokenizer, set_seed

root = Path(os.getenv("STOCKPILOT_HOME", ".runtime"))
base = os.getenv("BASE_MODEL", str(root / "qwen-base"))
set_seed(42)
torch.set_num_threads(3)
tokenizer = AutoTokenizer.from_pretrained(base)
model = AutoModelForCausalLM.from_pretrained(
    base, dtype=torch.bfloat16, device_map={"": 0}, attn_implementation="sdpa"
)
model = get_peft_model(
    model,
    LoraConfig(
        r=8, lora_alpha=16, target_modules=["q_proj", "v_proj"], task_type="CAUSAL_LM", lora_dropout=0.05
    ),
)
model.config.use_cache = False
model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
model.enable_input_require_grads()
model.train()
model.print_trainable_parameters()
rows = []
for line in (root / "train.jsonl").read_text().splitlines():
    r = json.loads(line)

    toolset = r.get("tools")

    def render(msgs, prompt, functions=toolset):
        return tokenizer.apply_chat_template(
            msgs,
            tools=functions,
            add_generation_prompt=prompt,
            tokenize=True,
            enable_thinking=False,
        )

    prompt = render(r["messages"][:-1], True)
    ids = render(r["messages"], False)
    if ids[: len(prompt)] != prompt or len(ids) > 1536:
        raise ValueError("training template mismatch")
    rows.append((ids, [-100] * len(prompt) + ids[len(prompt) :]))
batch = 2
accum = 4
epochs = int(os.getenv("EPOCHS", "1"))
optim = torch.optim.AdamW((p for p in model.parameters() if p.requires_grad), lr=1e-4)
scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
    optim, epochs * ((len(rows) + batch * accum - 1) // (batch * accum)), eta_min=1e-5
)
for epoch in range(epochs):
    rows.sort(key=lambda x: len(x[0]))
    batches = [rows[i : i + batch] for i in range(0, len(rows), batch)]
    random.shuffle(batches)
    for step, group in enumerate(batches, 1):
        n = max(len(x[0]) for x in group)
        x = torch.tensor([a + [tokenizer.pad_token_id] * (n - len(a)) for a, b in group], device="cuda")
        y = torch.tensor([b + [-100] * (n - len(b)) for a, b in group], device="cuda")
        loss = model(input_ids=x, attention_mask=x.ne(tokenizer.pad_token_id), labels=y).loss
        (loss / accum).backward()
        if step % accum == 0 or step == len(batches):
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optim.step()
            optim.zero_grad()
            scheduler.step()
        if step % 8 == 0:
            print(epoch, step, len(batches), float(loss.detach()), flush=True)
    model.save_pretrained(root / "adapter")
print("complete", torch.cuda.max_memory_allocated(), flush=True)
