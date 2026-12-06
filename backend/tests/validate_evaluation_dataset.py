import json
import re
from pathlib import Path

# Project paths
ROOT_DIR = Path(__file__).resolve().parents[1]

DATASET_PATH = ROOT_DIR / "evaluation_dataset.json"
TRANSCRIPT_DIR = ROOT_DIR / "data" / "jsons"


# Load evaluation dataset
with open(DATASET_PATH, "r", encoding="utf-8") as f:
    dataset = json.load(f)


# Load transcript files
transcripts = {}

for file_path in TRANSCRIPT_DIR.glob("*.json"):

    # Extract video number from filename
    match = re.match(r"(\d+)_", file_path.name)

    if not match:
        continue

    video_number = match.group(1).zfill(3)

    with open(file_path, "r", encoding="utf-8") as f:
        data = json.load(f)

    transcripts[video_number] = data.get("chunks", [])


# Validate every source
for item in dataset:

    print("\n" + "=" * 80)
    print(f"Question ID: {item['id']}")
    print(f"Question: {item['question']}")

    sources = item.get("relevant_sources", [])

    if not sources:
        print("No relevant source — check out-of-context handling.")
        continue

    for source in sources:

        video_number = str(source["video_number"]).zfill(3)

        start = float(source["start"])
        end = float(source["end"])

        chunks = transcripts.get(video_number, [])

        print(f"\nVideo: {video_number} | " f"Expected interval: {start} - {end}")

        matching_chunks = []

        for chunk in chunks:

            chunk_start = float(chunk["start"])
            chunk_end = float(chunk["end"])

            # Check whether intervals overlap
            if chunk_start <= end and chunk_end >= start:
                matching_chunks.append(chunk)

        if not matching_chunks:
            print("WARNING: No matching transcript chunks found.")
            continue

        for chunk in matching_chunks:

            print(f"\nChunk: {chunk['start']} - {chunk['end']}")

            print(chunk["text"])
