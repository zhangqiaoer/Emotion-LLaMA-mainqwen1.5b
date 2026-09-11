#!/usr/bin/env python3
"""为 MOSI 音频描述同源审计提取原始 OpenSMILE 六维监督信号。"""

import argparse
import json
import math
from pathlib import Path

import opensmile


FEATURES = {
    "pitch_mean": "F0final_sma_amean",
    "pitch_std": "F0final_sma_stddevNorm",
    "loudness_mean": "Loudness_sma3_amean",
    "loudness_std": "Loudness_sma3_stddevNorm",
    "hnr": "HNRdBACF_sma3nz_amean",
    "spectral_flux": "spectralFlux_sma3_amean",
}


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--json", required=True)
    parser.add_argument("--wav-root", required=True)
    parser.add_argument("--output", required=True)
    return parser.parse_args()


def main():
    args = parse_args()
    records = json.loads(Path(args.json).read_text(encoding="utf-8"))
    smile = opensmile.Smile(
        feature_set=opensmile.FeatureSet.ComParE_2016,
        feature_level=opensmile.FeatureLevel.Functionals,
    )
    output = []
    failures = []
    for index, record in enumerate(records, start=1):
        video_id, utterance_id = record["id"].rsplit("_", 1)
        wav_path = Path(args.wav_root) / video_id / f"{utterance_id}.wav"
        try:
            row = smile.process_file(str(wav_path)).iloc[0]
            values = {name: float(row[source]) for name, source in FEATURES.items()}
            if not all(math.isfinite(value) for value in values.values()):
                raise ValueError("包含非有限声学特征")
            output.append(
                {
                    "id": record["id"],
                    "audio_description": record["audio_description"],
                    "features": values,
                }
            )
        except Exception as error:
            failures.append({"id": record["id"], "error": str(error)})
        if index % 100 == 0:
            print(f"processed={index}/{len(records)} valid={len(output)} failed={len(failures)}", flush=True)
    result = {"feature_names": list(FEATURES), "records": output, "failures": failures}
    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    Path(args.output).write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({"total": len(records), "valid": len(output), "failed": len(failures)}, ensure_ascii=False))


if __name__ == "__main__":
    main()
