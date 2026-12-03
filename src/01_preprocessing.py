import subprocess
from pathlib import Path

import whisper
import json

root_dir = Path(__file__).resolve().parent.parent

video_dir = root_dir / "data" / "videos"
audio_dir = root_dir / "data" / "audios"
video_files = list(video_dir.glob("*"))
print(video_files)


# Video to Audio Conversion
def extract_audio():
    audio_dir.mkdir(parents=True, exist_ok=True)

    for video in video_files:
        if not video.is_file():
            continue

        if "#" in video.stem:
            video_number = video.stem.split("#")[-1].strip()
        else:
            video_number = video.stem

        if "｜" in video.stem:
            title = video.stem.split("｜")[0].strip()
        else:
            title = video.stem

        output_file = audio_dir / f"{video_number}_{title}.mp3"

        command = [
            "ffmpeg",
            "-y",
            "-i",
            str(video),
            "-vn",
            "-acodec",
            "libmp3lame",
            str(output_file),
        ]

        print(f"Extracting audio: {video.name}")
        subprocess.run(command, check=True)
        print(f"Saved: {output_file.name}")


# Speech to text conversion

json_dir = root_dir / "data" / "jsons"


def transcribe_audio():
    json_dir.mkdir(parents=True, exist_ok=True)

    model = whisper.load_model("large-v2")

    audio_files = list(audio_dir.glob("*.mp3"))

    for audio in audio_files:

        result = model.transcribe(
            audio=str(audio), language="hi", task="translate", word_timestamps=False
        )

        number, title = audio.stem.split("_", 1)

        chunks = []

        for segment in result["segment"]:
            chunks.append(
                {
                    "number": number,
                    "title": title,
                    "start": segment["start"],
                    "end": segment["end"],
                    "text": segment["text"],
                }
            )

        chunks_with_metadata = {"chunks": chunks, "text": result["text"]}

        output_file = json_dir / f"{audio.name}.json"

        with open(output_file, "w", encoding="utf-8") as f:

            json.dump(chunks_with_metadata, f, indent=4, ensure_ascii=False)

        print(f"Saved transcription: {output_file.name}")


if __name__ == "__main__":
    extract_audio()
    # transcribe_audio()
