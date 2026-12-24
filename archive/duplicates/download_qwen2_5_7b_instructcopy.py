# #!/usr/bin/env python3
# """Download Qwen2.5-7B-Instruct to a local checkpoint directory.

# Default target:
#   /home/zy/mywork/Emotion-LLaMA-main/Emotion-LLaMA-main/checkpoints/Qwen2.5-7B-Instruct



from modelscope import snapshot_download

snapshot_download(
    'Qwen/Qwen2.5-0.5B-Instruct',
    cache_dir='/home/zy/mywork/Emotion-LLaMA-main/Emotion-LLaMA-main/checkpoints'
)


# Examples:
#   python download_qwen2_5_7b_instruct.py
#   python download_qwen2_5_7b_instruct.py --endpoint https://hf-mirror.com
#   python download_qwen2_5_7b_instruct.py --endpoint https://huggingface.co
# """

# import argparse
# import os
# from pathlib import Path

# from huggingface_hub import snapshot_download


# def parse_args():
#     parser = argparse.ArgumentParser()
#     parser.add_argument(
#         "--repo-id",
#         default="Qwen/Qwen2.5-7B-Instruct",
#         help="HuggingFace model repo id.",
#     )
#     parser.add_argument(
#         "--local-dir",
#         type=Path,
#         default=Path(
#             "/home/zy/mywork/Emotion-LLaMA-main/Emotion-LLaMA-main/checkpoints/Qwen2.5-7B-Instruct"
#         ),
#         help="Directory to save the model files.",
#     )
#     parser.add_argument(
#         "--endpoint",
#         default=os.environ.get("HF_ENDPOINT", "https://hf-mirror.com"),
#         help="HuggingFace endpoint. Default uses hf-mirror.com for China access.",
#     )
#     parser.add_argument(
#         "--token",
#         default=os.environ.get("HF_TOKEN"),
#         help="Optional HuggingFace access token. Usually not needed for Qwen2.5-7B-Instruct.",
#     )
#     return parser.parse_args()


# def main():
#     args = parse_args()
#     args.local_dir.mkdir(parents=True, exist_ok=True)

#     if args.endpoint:
#         os.environ["HF_ENDPOINT"] = args.endpoint

#     print(f"Downloading {args.repo_id}")
#     print(f"Target: {args.local_dir}")
#     print(f"Endpoint: {os.environ.get('HF_ENDPOINT', 'https://huggingface.co')}")

#     path = snapshot_download(
#         repo_id=args.repo_id,
#         local_dir=str(args.local_dir),
#         token=args.token,
#         max_workers=4,
#     )

#     print(f"Done: {path}")


# if __name__ == "__main__":
#     main()
