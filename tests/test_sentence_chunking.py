import re
import sys
import unittest
from pathlib import Path
from unittest.mock import patch


sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

import semantic_search


class WhitespaceTokenizer:
    def encode(self, text, add_special_tokens=False, verbose=False):
        tokens = re.findall(r"\S+", text)
        if add_special_tokens:
            return ["<s>"] + tokens + ["</s>"]
        return tokens

    def decode(self, tokens, skip_special_tokens=True):
        return " ".join(tokens)

    def num_special_tokens_to_add(self, pair=False):
        return 2


class SentenceChunkingTests(unittest.TestCase):
    def test_sentence_splitter_respects_german_abbreviations(self):
        self.assertEqual(
            semantic_search.split_sentences(
                "Dr. Müller wohnt z. B. in Wien. Das gefällt ihm."
            ),
            [
                "Dr. Müller wohnt z. B. in Wien.",
                "Das gefällt ihm.",
            ],
        )

    def test_chunks_overlap_by_one_sentence(self):
        tokenizer = WhitespaceTokenizer()
        with patch.object(semantic_search, "CHUNK_SIZE_TOKENS", 5):
            chunks = semantic_search.build_sentence_chunks(
                "Eins zwei. Drei vier. Fünf sechs. Sieben acht.",
                tokenizer,
                max_content_tokens=10,
            )

        self.assertEqual(
            chunks,
            [
                "Eins zwei. Drei vier.",
                "Drei vier. Fünf sechs. Sieben acht.",
            ],
        )

    def test_long_sentence_is_split_without_exceeding_limit(self):
        tokenizer = WhitespaceTokenizer()
        with patch.object(semantic_search, "CHUNK_OVERLAP_TOKENS", 2):
            chunks = semantic_search.build_sentence_chunks(
                "Eins zwei drei vier fünf sechs sieben acht neun zehn.",
                tokenizer,
                max_content_tokens=6,
            )

        self.assertGreater(len(chunks), 1)
        for chunk in chunks:
            self.assertLessEqual(
                len(tokenizer.encode(chunk, add_special_tokens=False)),
                6,
            )


if __name__ == "__main__":
    unittest.main()
