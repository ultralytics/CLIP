# Ultralytics 🚀 AGPL-3.0 License - https://ultralytics.com/license

from __future__ import annotations

import gzip
import html
import os
import re
import unicodedata
from functools import lru_cache

import torch

# Straight quotes for curly ones, and plain characters for Latin ligatures and full-width or half-width forms
_LIGATURES = (0x132, 0x133, *range(0x1C4, 0x1CD), *range(0x1F1, 0x1F4), *range(0xFB00, 0xFB07))
_PLAIN = {c: unicodedata.normalize("NFKC", chr(c)) for c in (*_LIGATURES, 0x3000, *range(0xFF01, 0xFFF0))}
_PLAIN.update({ord(c): "'" for c in "\u02bc\u2018\u2019\u201a\u201b"})
_PLAIN.update({ord(c): '"' for c in "\u201c\u201d\u201e\u201f"})


@lru_cache
def default_bpe():
    """Returns the file path to the default BPE vocabulary file 'bpe_simple_vocab_16e6.txt.gz'."""
    return os.path.join(os.path.dirname(os.path.abspath(__file__)), "bpe_simple_vocab_16e6.txt.gz")


@lru_cache
def bytes_to_unicode():
    """Returns list of utf-8 byte and a corresponding list of unicode strings.

    The reversible bpe codes work on unicode strings. This means you need a large # of unicode characters in your vocab
    if you want to avoid UNKs. When you're at something like a 10B token dataset you end up needing around 5K for decent
    coverage. This is a significant percentage of your normal, say, 32K bpe vocab. To avoid that, we want lookup tables
    between utf-8 bytes and unicode strings. And avoids mapping to whitespace/control characters the bpe code barfs on.
    """
    bs = list(range(ord("!"), ord("~") + 1)) + list(range(ord("¡"), ord("¬") + 1)) + list(range(ord("®"), ord("ÿ") + 1))
    cs = bs[:]
    n = 0
    for b in range(2**8):
        if b not in bs:
            bs.append(b)
            cs.append(2**8 + n)
            n += 1
    cs = [chr(n) for n in cs]
    return dict(zip(bs, cs))


def get_pairs(word):
    """Return set of symbol pairs in a word.

    Word is represented as tuple of symbols (symbols being variable-length strings).
    """
    pairs = set()
    prev_char = word[0]
    for char in word[1:]:
        pairs.add((prev_char, char))
        prev_char = char
    return pairs


def basic_clean(text):
    """Clean text by fixing encoding issues and unescaping HTML entities, then stripping extraneous whitespace."""
    text = html.unescape(html.unescape(text))
    try:
        text = text.encode("cp1252").decode("utf-8")  # UTF-8 that was read as Windows-1252, i.e. "cafÃ©"
    except UnicodeError:
        pass
    return unicodedata.normalize("NFC", text.translate(_PLAIN)).strip()


def whitespace_clean(text):
    """Clean text by collapsing multiple whitespace characters into a single space and trimming leading/trailing
    whitespace.
    """
    text = re.sub(r"\s+", " ", text)
    text = text.strip()
    return text


class SimpleTokenizer:
    """Tokenizes text using byte pair encoding (BPE) and predefined tokenization rules for efficient text processing."""

    def __init__(self, bpe_path: str = default_bpe()):
        """Initialize the SimpleTokenizer object with byte pair encoding (BPE) paths and set up encoders, decoders, and
        patterns.
        """
        self.byte_encoder = bytes_to_unicode()
        self.byte_decoder = {v: k for k, v in self.byte_encoder.items()}
        merges = gzip.open(bpe_path).read().decode("utf-8").split("\n")
        merges = merges[1 : 49152 - 256 - 2 + 1]
        merges = [tuple(merge.split()) for merge in merges]
        vocab = list(bytes_to_unicode().values())
        vocab += [f"{v}</w>" for v in vocab]
        vocab.extend("".join(merge) for merge in merges)
        vocab.extend(["<|startoftext|>", "<|endoftext|>"])
        self.encoder = dict(zip(vocab, range(len(vocab))))
        self.decoder = {v: k for k, v in self.encoder.items()}
        self.bpe_ranks = dict(zip(merges, range(len(merges))))
        self.cache = {"<|startoftext|>": "<|startoftext|>", "<|endoftext|>": "<|endoftext|>"}
        self.pat = re.compile(
            r"""<\|startoftext\|>|<\|endoftext\|>|'s|'t|'re|'ve|'m|'ll|'d|[a-z]+|[0-9]|[^\sa-z0-9]+"""
        )
        self.sot_token_id = self.encoder["<|startoftext|>"]
        self.eot_token_id = self.encoder["<|endoftext|>"]
        self.context_length = 77

    def bpe(self, token):
        """Apply byte pair encoding (BPE) to a given token and cache the result."""
        if token in self.cache:
            return self.cache[token]
        word = (*tuple(token[:-1]), f"{token[-1]}</w>")
        pairs = get_pairs(word)

        if not pairs:
            return f"{token}</w>"

        while True:
            bigram = min(pairs, key=lambda pair: self.bpe_ranks.get(pair, float("inf")))
            if bigram not in self.bpe_ranks:
                break
            first, second = bigram
            new_word = []
            i = 0
            while i < len(word):
                try:
                    j = word.index(first, i)
                    new_word.extend(word[i:j])
                    i = j
                except Exception:
                    new_word.extend(word[i:])
                    break

                if word[i] == first and i < len(word) - 1 and word[i + 1] == second:
                    new_word.append(first + second)
                    i += 2
                else:
                    new_word.append(word[i])
                    i += 1
            new_word = tuple(new_word)
            word = new_word
            if len(word) == 1:
                break
            else:
                pairs = get_pairs(word)
        word = " ".join(word)
        self.cache[token] = word
        return word

    def encode(self, text):
        """Converts input text to BPE tokens using byte-pair encoding and pre-defined tokenization rules."""
        bpe_tokens = []
        text = whitespace_clean(basic_clean(text)).lower()
        # Match on a same-length ASCII copy, where "a" stands for any other letter, "0" for a number, "!" for a symbol
        kinds = "".join(
            c if c.isascii() or c.isspace() else {"L": "a", "N": "0"}.get(unicodedata.category(c)[0], "!") for c in text
        )
        for match in self.pat.finditer(kinds):
            token = "".join(self.byte_encoder[b] for b in text[slice(*match.span())].encode("utf-8"))
            bpe_tokens.extend(self.encoder[bpe_token] for bpe_token in self.bpe(token).split(" "))
        return bpe_tokens

    def decode(self, tokens):
        """Decodes a list of BPE tokens into a UTF-8 string, replacing '</w>' with a space."""
        text = "".join([self.decoder[token] for token in tokens])
        return bytearray([self.byte_decoder[c] for c in text]).decode("utf-8", errors="replace").replace("</w>", " ")

    def __call__(self, texts: str | list[str], context_length: int | None = None) -> torch.LongTensor:
        """Returns the tokenized representation of given input string(s).

        Args:
            texts (Union[str, list[str]]): An input string or a list of input strings to tokenize.
            context_length (int): The context length to use.

        Returns:
            (torch.Tensor): A two-dimensional tensor containing the resulting tokens, shape = [number of input strings,
                context_length]
        """
        if isinstance(texts, str):
            texts = [texts]
        context_length = context_length or self.context_length
        assert context_length, "Please set a valid context length"
        all_tokens = [[self.sot_token_id, *self.encode(text), self.eot_token_id] for text in texts]
        result = torch.zeros(len(all_tokens), context_length, dtype=torch.long)
        for i, tokens in enumerate(all_tokens):
            if len(tokens) > context_length:
                tokens = tokens[:context_length]  # Truncate
                tokens[-1] = self.eot_token_id
            result[i, : len(tokens)] = torch.as_tensor(tokens, dtype=torch.long)
        return result
