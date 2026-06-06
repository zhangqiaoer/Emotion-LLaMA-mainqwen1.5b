import json
import uuid

def prepare_meld(input_json, output_jsonl):
    data = json.load(open(input_json, "r", encoding="utf-8"))
    out = open(output_jsonl, "w", encoding="utf-8")

    for conv in data:
        conv_id = conv["conversation_id"]
        for turn in conv["turns"]:
            sample = {
                "sample_id": f"meld_{uuid.uuid4().hex[:8]}",
                "conversation_id": conv_id,
                "turn_id": turn["turn_id"],

                "semantic": {
                    "text": turn["utterance"],
                    "audio_desc": turn["chain_of_empathy"]["audio_description"],
                    "vision_desc": turn["chain_of_empathy"]["facial_action_description"],
                },

                "emotion": {
                    "emotion_7": turn["chain_of_empathy"]["emotion_7"],
                    "emotion_32": turn["chain_of_empathy"]["emotion_32"],
                }
            }

            out.write(json.dumps(sample, ensure_ascii=False) + "\n")

    out.close()


prepare_meld("/home/zy/mywork/Emotion-LLaMA-main/Emotion-LLaMA-main/val.json","/home/zy/mywork/Emotion-LLaMA-main/Emotion-LLaMA-main/validsample.json")