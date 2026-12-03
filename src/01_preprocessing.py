import subprocess
from pathlib import Path

root_dir = Path(__file__).resolve().parent.parent

video_dir = root_dir / "data" / "videos"
audio_dir = root_dir / "data" / "audios"
video_files = list(video_dir.glob("*"))
print(video_files)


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


if __name__ == "__main__":
    extract_audio()
