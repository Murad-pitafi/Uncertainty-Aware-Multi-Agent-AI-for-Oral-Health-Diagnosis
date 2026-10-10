"""
Runs Qwen2.5-VL-7B on an intraoral image + patient history to generate a
structured clinical report — matches proposal Section 11.5 (Module 4).

Pipeline: segmentation output (optionally overlaid on the image) + patient
history text -> Qwen2.5-VL-7B -> treatment plan + explanation.

24GB VRAM: drop --load-in-4bit for full precision, matching the proposal's
"24GB tested on NVIDIA A10G" figure.
12-16GB (Kaggle/Colab free tier): keep --load-in-4bit, matches the proposal's
"~12GB with 4-bit quantization" figure.

Usage:
    python src/vllm_agent/inference_qwen_vl.py \\
        --image path/to/intraoral.jpg \\
        --history "32yo male, no known allergies, smoker, reports lower-left molar pain for 2 weeks" \\
        --load-in-4bit
"""
import argparse

import torch
from transformers import (
    Qwen2VLForConditionalGeneration,
    AutoProcessor,
    BitsAndBytesConfig,
)
from qwen_vl_utils import process_vision_info


REPORT_PROMPT = (
    "You are an AI dental diagnostic assistant. You are shown an intraoral "
    "photograph and the patient's history below. Produce a structured clinical "
    "report with these sections:\n"
    "1. Findings (what you observe in the image)\n"
    "2. Confidence (state how confident you are, and why)\n"
    "3. Treatment recommendations\n"
    "4. Patient-friendly summary (plain language, one short paragraph)\n\n"
    "Patient history: {history}"
)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--image", required=True)
    ap.add_argument("--history", required=True)
    ap.add_argument("--model", default="Qwen/Qwen2.5-VL-7B-Instruct")
    ap.add_argument("--load-in-4bit", action="store_true")
    ap.add_argument("--max-new-tokens", type=int, default=512)
    args = ap.parse_args()

    quant_config = None
    if args.load_in_4bit:
        quant_config = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=torch.bfloat16,
            bnb_4bit_use_double_quant=True,
        )
        print("Loading in 4-bit (GPTQ-style NF4 quantization) — targets ~12GB VRAM.")
    else:
        print("Loading in full precision — needs ~24GB VRAM.")

    print(f"Loading {args.model} ...")
    model = Qwen2VLForConditionalGeneration.from_pretrained(
        args.model,
        quantization_config=quant_config,
        torch_dtype=torch.bfloat16 if not args.load_in_4bit else None,
        device_map="auto",
    )
    processor = AutoProcessor.from_pretrained(args.model)

    messages = [
        {
            "role": "user",
            "content": [
                {"type": "image", "image": args.image},
                {"type": "text", "text": REPORT_PROMPT.format(history=args.history)},
            ],
        }
    ]

    text = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    image_inputs, video_inputs = process_vision_info(messages)
    inputs = processor(
        text=[text],
        images=image_inputs,
        videos=video_inputs,
        padding=True,
        return_tensors="pt",
    ).to(model.device)

    print("Generating report...")
    generated_ids = model.generate(**inputs, max_new_tokens=args.max_new_tokens)
    generated_ids_trimmed = [
        out_ids[len(in_ids):] for in_ids, out_ids in zip(inputs.input_ids, generated_ids)
    ]
    output_text = processor.batch_decode(
        generated_ids_trimmed, skip_special_tokens=True, clean_up_tokenization_spaces=False
    )[0]

    print("\n=== Clinical Report ===\n")
    print(output_text)


if __name__ == "__main__":
    main()
