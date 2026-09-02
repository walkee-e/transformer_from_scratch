import torch

from models.tokenizer.BPE import BPE

def break_list(lst, size):
    for i in range(0, len(lst), size):
        yield lst[i : i + size]

class Dataset():
    def __init__(
        self,
        context_size,
        batch_size,
        vocab_size_enc,
        vocab_size_dec,
        input_filename=None,
        output_filename=None,
        input_vocabulary=None,
        output_vocabulary=None,
        input_lines=None,
        output_lines=None,
    ):
        self.c = context_size
        self.b = batch_size
        self.ve = vocab_size_enc
        self.vd = vocab_size_dec
        self.input_vocabulary = input_vocabulary
        self.output_vocabulary = output_vocabulary

        if input_lines is None:
            if input_filename is None:
                raise ValueError("Provide input_filename or input_lines")
            input_lines = self.read_lines(input_filename)
        else:
            input_lines = list(input_lines)

        if output_lines is None:
            if output_filename is None:
                raise ValueError("Provide output_filename or output_lines")
            output_lines = self.read_lines(output_filename)
        else:
            output_lines = list(output_lines)

        if len(input_lines) != len(output_lines):
            raise ValueError(
                "Input and output datasets must have the same number of lines"
            )

        self.input_lines = input_lines
        self.output_lines = output_lines
        self.input_encoder, self.input_decoder = self.TrainTestBuilder(
            input_lines,
            output_lines,
        )

    @staticmethod
    def read_lines(filename):
        with open(filename, "r", encoding="utf-8") as file:
            return [line.rstrip("\n\r") for line in file]
        

    def TrainTestBuilder(self, input_list, output_list):
        bpe_input = BPE(
            "" if self.input_vocabulary is not None else " ".join(input_list),
            self.ve,
            self.c,
            byte_mode=True,
            vocabulary=self.input_vocabulary,
        )

        bpe_output = BPE(
            "" if self.output_vocabulary is not None else " ".join(output_list),
            self.vd,
            self.c,
            byte_mode=False,
            vocabulary=self.output_vocabulary,
        )

        self.input_bpe = bpe_input
        self.output_bpe = bpe_output

        self.input_padding_idx = bpe_input.vocabulary["<padding>"]
        self.output_padding_idx = bpe_output.vocabulary["<padding>"]

        input_encoder = [
            self.pad_tokens(
                bpe_input.tokenize(line, True),
                self.c,
                self.input_padding_idx,
            )
            for line in input_list
        ]

        input_decoder = [
            self.pad_tokens(
                bpe_output.tokenize(line, False),
                self.c + 1,
                self.output_padding_idx,
            )
            for line in output_list
        ]

        return input_encoder, input_decoder

    @staticmethod
    def pad_tokens(tokens, length, padding_id):
        """Return a fixed-size token tensor, padding or truncating as needed."""
        if tokens.numel() >= length:
            return tokens[:length]

        padding_id = tokens.new_tensor([padding_id])
        padded = torch.cat((tokens, padding_id.repeat(length - tokens.numel())))
        return padded



    

        

        




