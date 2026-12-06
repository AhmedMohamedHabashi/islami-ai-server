
import numpy as np


class CTCAligner:
    """Align a known transcript with CTC model logits."""

    def __init__(self, vocab: dict[str, int], blank_id: int = 0):
        self.vocab = vocab
        self.blank_id = blank_id
        self.id_to_token = {
            token_id: token
            for token, token_id in vocab.items()
        }

        self.space_id = vocab["|"]

    def _build_target(self, text: str) -> list[int]:
        target_ids = []

        for char in text:
            if char == " ":
                target_ids.append(self.space_id)
                continue

            if char not in self.vocab:
                raise ValueError(
                    f"Character not found in vocabulary: {char!r}"
                )

            target_ids.append(self.vocab[char])

        return target_ids

    def align(
        self,
        logits: np.ndarray,
        text: str,
        audio_duration: float,
    ) -> list[dict]:
        """
        Align transcript characters with model output frames.

        logits shape: (time_steps, vocab_size)
        """

        if logits.ndim != 2:
            raise ValueError("Logits must have shape (time_steps, vocab_size).")

        target_ids = self._build_target(text)

        if not target_ids:
            return []

        log_probs = logits - np.logaddexp.reduce(
            logits,
            axis=-1,
            keepdims=True,
        )

        # Insert blank tokens between transcript characters.
        extended = [self.blank_id]

        for token_id in target_ids:
            extended.append(token_id)
            extended.append(self.blank_id)

        num_frames = log_probs.shape[0]
        num_states = len(extended)

        if num_frames < len(target_ids):
            raise ValueError("Not enough audio frames to align transcript.")

        dp = np.full((num_frames, num_states), -np.inf)
        back = np.full((num_frames, num_states), -1, dtype=np.int32)

        dp[0, 0] = log_probs[0, self.blank_id]
        dp[0, 1] = log_probs[0, extended[1]]

        for t in range(1, num_frames):
            for s in range(num_states):
                best_score = dp[t - 1, s]
                best_state = s

                if s >= 1 and dp[t - 1, s - 1] > best_score:
                    best_score = dp[t - 1, s - 1]
                    best_state = s - 1

                if (
                    s >= 2
                    and extended[s] != self.blank_id
                    and extended[s] != extended[s - 2]
                    and dp[t - 1, s - 2] > best_score
                ):
                    best_score = dp[t - 1, s - 2]
                    best_state = s - 2

                dp[t, s] = (
                    best_score + log_probs[t, extended[s]]
                )
                back[t, s] = best_state

        # The final path may end at the last character or final blank.
        final_state = num_states - 1

        if dp[-1, num_states - 2] > dp[-1, final_state]:
            final_state = num_states - 2

        if not np.isfinite(dp[-1, final_state]):
            raise ValueError("Could not align transcript with audio.")

        path = np.zeros(num_frames, dtype=np.int32)
        state = final_state

        for t in range(num_frames - 1, -1, -1):
            path[t] = state

            if t > 0:
                state = back[t, state]

        seconds_per_frame = audio_duration / num_frames

        character_frames = {}

        for frame, state_index in enumerate(path):
            if state_index % 2 == 0:
                continue

            target_index = state_index // 2
            character_frames.setdefault(target_index, []).append(frame)

        words = []
        current_word = []

        for index, char in enumerate(text):
            if char == " ":
                if current_word:
                    words.append(current_word)
                    current_word = []
                continue

            current_word.append(index)

        if current_word:
            words.append(current_word)

        aligned_words = []

        for word_indices in words:
            frames = []

            for char_index in word_indices:
                frames.extend(character_frames.get(char_index, []))

            if not frames:
                aligned_words.append({
                    "word": "".join(text[i] for i in word_indices),
                    "start": None,
                    "end": None,
                })
                continue

            aligned_words.append({
                "word": "".join(text[i] for i in word_indices),
                "start": round(min(frames) * seconds_per_frame, 3),
                "end": round((max(frames) + 1) * seconds_per_frame, 3),
            })

        return aligned_words
