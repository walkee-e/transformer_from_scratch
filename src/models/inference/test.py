"""Evaluate a trained model on the held-out test split."""

from collections import Counter
from math import exp, log

import torch
from tqdm import tqdm

from models.inference.inference import decode_ids


def _as_sequence(value):
    if isinstance(value, str):
        return list(value)
    return list(value)


def _as_bits(value):
    """Convert a bit string or text output to the bits being evaluated."""
    if isinstance(value, str) and value and set(value) <= {"0", "1"}:
        return value
    if isinstance(value, bytes):
        raw = value
    else:
        raw = str(value).encode("utf-8")
    return "".join(f"{byte:08b}" for byte in raw)


def bit_level_accuracy(target, prediction):
    """Return the fraction of matching bits, counting missing bits as errors."""
    target_bits = _as_bits(target)
    prediction_bits = _as_bits(prediction)
    compared_bits = max(len(target_bits), len(prediction_bits))
    if compared_bits == 0:
        return 1.0
    matches = sum(
        left == right
        for left, right in zip(target_bits, prediction_bits)
    )
    return matches / compared_bits


def sequence_accuracy(targets, predictions):
    """Return the proportion of target/prediction sequences that match exactly."""
    if not targets:
        return 0.0
    return sum(target == prediction for target, prediction in zip(targets, predictions)) / len(targets)


def levenshtein_distance(target, prediction):
    """Compute character-level Levenshtein edit distance."""
    target = _as_sequence(target)
    prediction = _as_sequence(prediction)
    previous = list(range(len(prediction) + 1))

    for row, target_item in enumerate(target, start=1):
        current = [row]
        for column, prediction_item in enumerate(prediction, start=1):
            insertion = current[column - 1] + 1
            deletion = previous[column] + 1
            substitution = previous[column - 1] + (target_item != prediction_item)
            current.append(min(insertion, deletion, substitution))
        previous = current

    return previous[-1]


def _ngram_counts(tokens, n):
    return Counter(tuple(tokens[index:index + n]) for index in range(len(tokens) - n + 1))


def sentence_bleu(reference, hypothesis, max_n=4):
    """Compute smoothed sentence BLEU with clipped n-gram precision."""
    if not hypothesis:
        return 0.0

    precisions = []
    for n in range(1, max_n + 1):
        reference_counts = _ngram_counts(reference, n)
        hypothesis_counts = _ngram_counts(hypothesis, n)
        total = sum(hypothesis_counts.values())
        clipped = sum(
            min(count, reference_counts[ngram])
            for ngram, count in hypothesis_counts.items()
        )
        # Add-one smoothing keeps short outputs from forcing BLEU to zero.
        precisions.append((clipped + 1) / (total + 1))

    brevity_penalty = 1.0
    if len(hypothesis) < len(reference) and len(hypothesis) > 0:
        brevity_penalty = exp(1 - len(reference) / len(hypothesis))
    return brevity_penalty * exp(sum(log(precision) for precision in precisions) / max_n)


def _f1(overlap, reference_count, prediction_count):
    if reference_count == 0 and prediction_count == 0:
        return 1.0
    if overlap == 0 or reference_count == 0 or prediction_count == 0:
        return 0.0
    precision = overlap / prediction_count
    recall = overlap / reference_count
    return 2 * precision * recall / (precision + recall)


def _rouge_n(reference, prediction, n):
    reference_counts = _ngram_counts(reference, n)
    prediction_counts = _ngram_counts(prediction, n)
    overlap = sum(
        min(count, prediction_counts[ngram])
        for ngram, count in reference_counts.items()
    )
    return _f1(overlap, sum(reference_counts.values()), sum(prediction_counts.values()))


def _lcs_length(left, right):
    previous = [0] * (len(right) + 1)
    for left_item in left:
        current = [0]
        for index, right_item in enumerate(right, start=1):
            current.append(
                previous[index - 1] + 1
                if left_item == right_item
                else max(previous[index], current[index - 1])
            )
        previous = current
    return previous[-1]


def rouge_scores(reference, prediction):
    """Return token-level ROUGE-1, ROUGE-2 and ROUGE-L F1 scores."""
    reference_tokens = reference.split()
    prediction_tokens = prediction.split()
    rouge_l = _f1(
        _lcs_length(reference_tokens, prediction_tokens),
        len(reference_tokens),
        len(prediction_tokens),
    )
    return {
        "rouge-1": _rouge_n(reference_tokens, prediction_tokens, 1),
        "rouge-2": _rouge_n(reference_tokens, prediction_tokens, 2),
        "rouge-l": rouge_l,
    }


def calculate_metrics(targets, predictions):
    """Aggregate all requested metrics over aligned target/prediction text."""
    if len(targets) != len(predictions):
        raise ValueError("Targets and predictions must have the same length")
    if not targets:
        return {
            "bit_level_accuracy": 0.0,
            "sequence_accuracy": 0.0,
            "levenshtein_distance": 0.0,
            "bleu": 0.0,
            "rouge": {"rouge-1": 0.0, "rouge-2": 0.0, "rouge-l": 0.0},
        }

    target_bits = [_as_bits(target) for target in targets]
    prediction_bits = [_as_bits(prediction) for prediction in predictions]
    bit_denominator = sum(max(len(target), len(prediction)) for target, prediction in zip(target_bits, prediction_bits))
    bit_matches = sum(
        sum(left == right for left, right in zip(target, prediction))
        for target, prediction in zip(target_bits, prediction_bits)
    )
    rouge_totals = {"rouge-1": 0.0, "rouge-2": 0.0, "rouge-l": 0.0}
    bleu_total = 0.0

    for target, prediction in zip(targets, predictions):
        bleu_total += sentence_bleu(target.split(), prediction.split())
        scores = rouge_scores(target, prediction)
        for name in rouge_totals:
            rouge_totals[name] += scores[name]

    count = len(targets)
    return {
        "bit_level_accuracy": bit_matches / bit_denominator if bit_denominator else 1.0,
        "sequence_accuracy": sequence_accuracy(targets, predictions),
        "levenshtein_distance": sum(
            levenshtein_distance(target, prediction)
            for target, prediction in zip(targets, predictions)
        ) / count,
        "bleu": bleu_total / count,
        "rouge": {name: score / count for name, score in rouge_totals.items()},
    }


def _pad_tokens(tokens, length, padding_id):
    if tokens.numel() >= length:
        return tokens[:length]
    padding = tokens.new_tensor([padding_id]).repeat(length - tokens.numel())
    return torch.cat((tokens, padding))


@torch.no_grad()
def test(
    model,
    test_input_lines,
    test_output_lines,
    input_bpe,
    output_bpe,
    device,
    max_new_tokens=None,
):
    """Generate predictions for the test split and return predictions/metrics."""
    if len(test_input_lines) != len(test_output_lines):
        raise ValueError("Test input and output splits must be line-aligned")

    model.eval()
    predictions = []
    context_size = output_bpe.c
    max_new_tokens = context_size if max_new_tokens is None else max_new_tokens
    begin_id = output_bpe.vocabulary["<begin>"]
    end_id = output_bpe.vocabulary["<end>"]

    # Generation is autoregressive, but examples in a batch can still share
    # each decoding step.  This is considerably faster than running one
    # example at a time over the 500-example test split.
    test_batch_size = max(1, int(getattr(input_bpe, "b", 16)))
    progress_bar = tqdm(total=len(test_input_lines), desc="Testing", unit="sample")
    for start in range(0, len(test_input_lines), test_batch_size):
        batch_lines = test_input_lines[start : start + test_batch_size]
        sources = torch.stack(
            [
                _pad_tokens(
                    input_bpe.tokenize(input_line, True),
                    input_bpe.c,
                    input_bpe.vocabulary["<padding>"],
                )
                for input_line in batch_lines
            ]
        ).to(device)
        generated_ids = model.generate(
            sources,
            begin_id,
            end_id,
            max_new_tokens=max_new_tokens,
        )
        predictions.extend(
            decode_ids(generated_row.tolist(), output_bpe.vocabulary)
            for generated_row in generated_ids
        )
        progress_bar.update(len(batch_lines))
    progress_bar.close()

    metrics = calculate_metrics(test_output_lines, predictions)
    return {"predictions": predictions, "metrics": metrics}
