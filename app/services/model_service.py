
import json
import io
from pathlib import Path
from typing import Any

import librosa
import numpy as np
import onnxruntime as ort
from huggingface_hub import hf_hub_download


BASE_DIR = Path(__file__).resolve().parents[2]

MODEL_PATH = BASE_DIR / "model_int8.onnx"
VOCAB_PATH = BASE_DIR / "vocab.json"

MODEL_REPO_ID = "AhmedHabashi/islami-quran-onnx"
MODEL_FILENAME = "model_int8.onnx"

SAMPLE_RATE = 16000


class QuranModelService:
    def __init__(self) -> None:
        if not VOCAB_PATH.exists():
            raise FileNotFoundError(f"Vocabulary not found: {VOCAB_PATH}")

        # Use the local model if it exists.
        # Otherwise, download it from Hugging Face.
        if MODEL_PATH.exists():
            model_file_path = MODEL_PATH
        else:
            print("Downloading Quran AI model from Hugging Face...")

            model_file_path = Path(
                hf_hub_download(
                    repo_id=MODEL_REPO_ID,
                    filename=MODEL_FILENAME,
                )
            )

            print(f"Model downloaded successfully: {model_file_path}")

        with VOCAB_PATH.open("r", encoding="utf-8") as file:
            self.vocab: dict[str, int] = json.load(file)

        self.id_to_token = {
            token_id: token
            for token, token_id in self.vocab.items()
        }

        self.blank_id = self.vocab.get("<pad>", 0)
        self.space_id = self.vocab.get("|", 4)

        self.session = ort.InferenceSession(
            str(model_file_path),
            providers=["CPUExecutionProvider"],
        )

        self.input_name = self.session.get_inputs()[0].name
        self.output_name = self.session.get_outputs()[0].name

    def preprocess_audio(
        self,
        audio_bytes: bytes,
    ) -> tuple[np.ndarray, float]:

        waveform, _ = librosa.load(
            io.BytesIO(audio_bytes),
            sr=SAMPLE_RATE,
            mono=True,
        )

        if waveform.size == 0:
            raise ValueError("Audio file is empty.")

        waveform = waveform.astype(np.float32)

        audio_duration = len(waveform) / SAMPLE_RATE

        mean = np.mean(waveform)
        std = np.std(waveform)

        if std > 1e-6:
            waveform = (waveform - mean) / std
        else:
            waveform = waveform - mean

        input_values = waveform[np.newaxis, :].astype(np.float32)

        return input_values, float(audio_duration)

    def decode_logits(self, logits: np.ndarray) -> str:
        predicted_ids = np.argmax(logits[0], axis=-1)

        collapsed_ids: list[int] = []
        previous_id = None

        for raw_id in predicted_ids:
            token_id = int(raw_id)

            if token_id != previous_id:
                if token_id != self.blank_id:
                    collapsed_ids.append(token_id)

            previous_id = token_id

        tokens = [
            self.id_to_token.get(token_id, "")
            for token_id in collapsed_ids
        ]

        text = "".join(tokens)

        for special_token in ("<s>", "</s>", "<unk>"):
            text = text.replace(special_token, "")

        text = text.replace("|", " ").strip()

        return " ".join(text.split())

    def decode_logits_with_frames(
        self,
        logits: np.ndarray,
    ) -> list[tuple[str, int, int]]:

        frame_ids = np.argmax(logits[0], axis=-1)

        events: list[tuple[int, int, int]] = []

        previous_id = None
        active_id = None
        active_start = 0

        for frame_index, raw_id in enumerate(frame_ids):
            token_id = int(raw_id)

            if token_id == previous_id:
                continue

            if active_id is not None:
                events.append(
                    (active_id, active_start, frame_index)
                )
                active_id = None

            if token_id != self.blank_id:
                active_id = token_id
                active_start = frame_index

            previous_id = token_id

        if active_id is not None:
            events.append(
                (active_id, active_start, len(frame_ids))
            )

        words: list[tuple[str, int, int]] = []

        current_chars: list[str] = []
        word_start = None
        word_end = 0

        for token_id, start_frame, end_frame in events:
            token = self.id_to_token.get(token_id, "")

            if token_id == self.space_id or token == "|":
                if current_chars and word_start is not None:
                    words.append(
                        (
                            "".join(current_chars),
                            word_start,
                            word_end,
                        )
                    )

                current_chars = []
                word_start = None
                continue

            if token in ("<s>", "</s>", "<unk>", ""):
                continue

            if word_start is None:
                word_start = start_frame

            word_end = end_frame
            current_chars.append(token)

        if current_chars and word_start is not None:
            words.append(
                (
                    "".join(current_chars),
                    word_start,
                    word_end,
                )
            )

        return words

    def transcribe_with_timestamps(
        self,
        audio_bytes: bytes,
    ) -> dict[str, Any]:

        input_values, audio_duration = self.preprocess_audio(
            audio_bytes
        )

        logits = self.session.run(
            [self.output_name],
            {self.input_name: input_values},
        )[0]

        frame_words = self.decode_logits_with_frames(logits)

        seq_len = logits.shape[1]

        if seq_len <= 0:
            raise ValueError("Model returned empty logits.")

        seconds_per_frame = audio_duration / seq_len

        word_timestamps = []

        for word, start_frame, end_frame in frame_words:
            start = round(
                start_frame * seconds_per_frame,
                3,
            )

            end = round(
                min(
                    audio_duration,
                    end_frame * seconds_per_frame,
                ),
                3,
            )

            word_timestamps.append({
                "word": word,
                "start": start,
                "end": end,
            })

        spoken_text = " ".join(
            item["word"] for item in word_timestamps
        )

        return {
            "spoken_text": spoken_text,
            "audio_duration": round(audio_duration, 3),
            "word_timestamps": word_timestamps,
        }

    def transcribe(self, audio_bytes: bytes) -> str:
        input_values, _ = self.preprocess_audio(audio_bytes)

        logits = self.session.run(
            [self.output_name],
            {self.input_name: input_values},
        )[0]

        return self.decode_logits(logits)


quran_model = QuranModelService()
