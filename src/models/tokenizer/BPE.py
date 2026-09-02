import torch
from torch import nn

BYTE_OFFSET = 0xE000  

class BPE:
    def __init__(
        self,
        dataset,
        vocab_size,
        context_size,
        byte_mode=False,
        vocabulary=None,
    ):
        self.byte_mode = byte_mode
        self.vocab_size = vocab_size
        self.c = context_size
        self.dataset = self.prepare_text(dataset)
        self.vocabulary = (
            vocabulary if vocabulary is not None else self.make_vocabulary()
        )

    def bits_to_symbols(self, text):
        output_words = []

        for word in text.split():
            if len(word) % 8 != 0:
                raise ValueError(
                    f"Binary sequence length must be divisible by 8: {len(word)}"
                )

            byte_symbols = []

            for i in range(0, len(word), 8):
                byte_value = int(word[i:i + 8], 2)

                # One Unicode symbol represents one byte
                byte_symbols.append(chr(BYTE_OFFSET + byte_value))

            output_words.append("".join(byte_symbols))

        return " ".join(output_words)

    def mark_spaces(self, text):
        return text.replace(" ", " _")

    def prepare_text(self, text):
        if self.byte_mode:
            return self.bits_to_symbols(text)

        return self.mark_spaces(text)

    def generate_wordlist(self):
        words = self.dataset.split()

        count_words = {}
        split_words = {}

        for word in words:
            count_words[word] = count_words.get(word, 0) + 1

            if word not in split_words:
                split_words[word] = list(word)

        return count_words, split_words

    def make_vocabulary(self):
        count_words, split_words = self.generate_wordlist()

        vocabulary = list({item for word in split_words.values() for item in word})

        while(len(vocabulary) < self.vocab_size - 3):
            pairs_map = {}

            for word, tokens in split_words.items():
                for x, y in zip(tokens, tokens[1:]):
                    pair = (x, y)
                    pairs_map[pair] = (
                        pairs_map.get(pair, 0) + count_words[word]
                    )

            if not pairs_map:
                break

            max_pair = max(pairs_map, key=pairs_map.get)
            new_word = max_pair[0] + max_pair[1]

            if new_word not in vocabulary:
                vocabulary.append(new_word)

            for tokens in split_words.values():
                i = 0

                while i < len(tokens) - 1:
                    if (tokens[i], tokens[i + 1]) == max_pair:
                        tokens[i] = tokens[i] + tokens[i + 1]
                        del tokens[i + 1]
                    else:
                        i += 1

        for token in ["<begin>", "<end>", "<padding>"]:
            vocabulary.append(token)

        vocab_lookup = {}
        for i, word in enumerate(vocabulary):
            vocab_lookup[word] = i

        return vocab_lookup

    def tokenize(self, text, flag: bool):
        text = self.prepare_text(text)

        max_length = self.c if flag else self.c + 1

        begin_id = self.vocabulary["<begin>"]
        end_id = self.vocabulary["<end>"]
        padding_id = self.vocabulary["<padding>"]

        token_ids = [begin_id]

        special_tokens = {
            "<begin>",
            "<end>",
            "<padding>",
        }

        vocabulary_tokens = sorted(
            [
                token
                for token in self.vocabulary
                if token not in special_tokens
            ],
            key=len,
            reverse=True,
        )

        sentence_complete = True

        for word in text.split():
            pointer = 0

            while pointer < len(word):
                matched_token = None

                for token in vocabulary_tokens:
                    if word.startswith(token, pointer):
                        matched_token = token
                        break

                if matched_token is None:
                    raise ValueError(
                        f"No vocabulary token matches: "
                        f"{word[pointer:]}"
                    )

                if len(token_ids) >= max_length:
                    sentence_complete = False
                    break

                token_ids.append(
                    self.vocabulary[matched_token]
                )
                pointer += len(matched_token)

            if not sentence_complete:
                break


        if sentence_complete and len(token_ids) < max_length:
            token_ids.append(end_id)

            while len(token_ids) < max_length:
                token_ids.append(padding_id)

        return torch.tensor(token_ids, dtype=torch.long)







    
