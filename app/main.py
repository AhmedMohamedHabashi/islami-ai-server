
import re
import unicodedata
from typing import Any

from fastapi import FastAPI, File, HTTPException, UploadFile

from app.services.model_service import quran_model


app = FastAPI(
    title="Islami Quran Recitation API",
    description="Full Surah Al-Fatiha recitation evaluation.",
    version="2.0.0",
)


# Surah Al-Fatiha: 7 Ayahs
SURAH_AL_FATIHA = [
    ["بسم", "الله", "الرحمن", "الرحيم"],
    ["الحمد", "لله", "رب", "العالمين"],
    ["الرحمن", "الرحيم"],
    ["مالك", "يوم", "الدين"],
    ["إياك", "نعبد", "وإياك", "نستعين"],
    ["اهدنا", "الصراط", "المستقيم"],
    [
        "صراط", "الذين", "أنعمت", "عليهم",
        "غير", "المغضوب", "عليهم", "ولا", "الضالين"
    ],
]



def normalize_word(word: str) -> str:
    """Normalize Arabic text for word comparison."""

    word = unicodedata.normalize("NFKD", word)

    ignored_categories = {"Mn", "Me", "Cf"}

    word = "".join(
        char for char in word
        if unicodedata.category(char) not in ignored_categories
    )

    replacements = {
        "أ": "ا",
        "إ": "ا",
        "آ": "ا",
        "ٱ": "ا",
        "ى": "ي",
        "ؤ": "و",
        "ئ": "ي",
        "ـ": "",
    }

    for old, new in replacements.items():
        word = word.replace(old, new)

    return word.strip()



def prepare_spoken_words(spoken_text: str) -> list[str]:
    """Remove the pre-recitation phrase before Bismillah."""

    words = spoken_text.split()

    # The model may join the end of Isti'adhah with Bismillah.
    for index, word in enumerate(words):
        position = word.find("بسم")

        if position != -1:
            words = [word[position:]] + words[index + 1:]
            break

    return words


def align_words(
    expected_words: list[str],
    spoken_words: list[str],
) -> list[dict[str, Any]]:
    """Align expected and spoken words using edit distance."""

    n = len(expected_words)
    m = len(spoken_words)

    dp = [[0] * (m + 1) for _ in range(n + 1)]
    actions = [[None] * (m + 1) for _ in range(n + 1)]

    for i in range(1, n + 1):
        dp[i][0] = i
        actions[i][0] = "missing"

    for j in range(1, m + 1):
        dp[0][j] = j
        actions[0][j] = "extra"

    for i in range(1, n + 1):
        for j in range(1, m + 1):

            same = (
                normalize_word(expected_words[i - 1])
                == normalize_word(spoken_words[j - 1])
            )

            candidates = [
                (
                    dp[i - 1][j - 1] + (0 if same else 1),
                    0,
                    "match" if same else "incorrect",
                ),
                (dp[i - 1][j] + 1, 1, "missing"),
                (dp[i][j - 1] + 1, 2, "extra"),
            ]

            cost, _, action = min(candidates)

            dp[i][j] = cost
            actions[i][j] = action

    result = []

    i, j = n, m

    while i > 0 or j > 0:
        action = actions[i][j]

        if action in ("match", "incorrect"):
            result.append({
                "expected_index": i - 1,
                "expected": expected_words[i - 1],
                "spoken": spoken_words[j - 1],
                "type": "correct" if action == "match" else "incorrect",
            })
            i -= 1
            j -= 1

        elif action == "missing":
            result.append({
                "expected_index": i - 1,
                "expected": expected_words[i - 1],
                "spoken": None,
                "type": "missing",
            })
            i -= 1

        elif action == "extra":
            result.append({
                "expected_index": i,
                "expected": None,
                "spoken": spoken_words[j - 1],
                "type": "incorrect",
            })
            j -= 1

    result.reverse()

    return result


@app.get("/")
async def root():
    return {
        "message": "Islami Quran Recitation API is running",
        "status": "ok",
    }


@app.post("/api/v1/recitation/check")
async def check_recitation(
    audio: UploadFile = File(...),
) -> dict[str, Any]:

    audio_bytes = await audio.read()

    if not audio_bytes:
        raise HTTPException(
            status_code=400,
            detail="Audio file is empty.",
        )

    try:
        spoken_text = quran_model.transcribe(audio_bytes)

        spoken_words = prepare_spoken_words(spoken_text)

        expected_words = [
            word
            for ayah in SURAH_AL_FATIHA
            for word in ayah
        ]

        aligned_words = align_words(
            expected_words,
            spoken_words,
        )

        verses = []
        start_index = 0

        for ayah_number, ayah_words in enumerate(
            SURAH_AL_FATIHA,
            start=1,
        ):
            end_index = start_index + len(ayah_words)

            ayah_evaluation = [
                item
                for item in aligned_words
                if start_index <= item["expected_index"] < end_index
            ]

            verses.append({
                "ayah_number": ayah_number,
                "expected_verse": " ".join(ayah_words),
                "words": [
                    {
                        "expected": item["expected"],
                        "spoken": item["spoken"],
                        "type": item["type"],
                    }
                    for item in ayah_evaluation
                ],
            })

            start_index = end_index

        has_errors = any(
            item["type"] != "correct"
            for item in aligned_words
        )

        return {
            "spoken_text": spoken_text,
            "has_errors": has_errors,
            "verses": verses,
        }

    except ValueError as error:
        raise HTTPException(
            status_code=400,
            detail=str(error),
        ) from error

    except Exception as error:
        raise HTTPException(
            status_code=500,
            detail="An error occurred while processing the audio.",
        ) from error
