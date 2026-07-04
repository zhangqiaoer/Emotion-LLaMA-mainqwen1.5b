# SIMS Affective Description Pilot

This folder contains scripts for building and annotating a 100-sample SIMS
pilot set with higher-level affective descriptions.

## 1. Build pilot input

```bash
cd /home/zy/mywork/Emotion-LLaMA-mainqwen
python description/build_sims_affective_pilot.py
```

Output:

```text
/home/zy/mywork/SIMS/pilot/sims_affective_pilot_input.jsonl
```

## 2. Annotate with Qwen3-Max

Set credentials in the shell. Do not write the key into scripts.

```bash
export ALIYUN_ACCESS_KEY_SECRET='sk-9b53e0047215461b89d95f4d3a8462c1'
export ALIYUN_BASE_URL='https://dashscope.aliyuncs.com/compatible-mode/v1'

python description/annotate_sims_affective_qwen.py --model qwen3-max --limit 5
```

After checking the first 5 samples:

```bash
python description/annotate_sims_affective_qwen.py --model qwen3-max
```

Output:

```text
/home/zy/mywork/SIMS/pilot/sims_affective_pilot_qwen3max.jsonl
```

## 3. Check annotations

```bash
python description/check_sims_affective_annotations.py
```

