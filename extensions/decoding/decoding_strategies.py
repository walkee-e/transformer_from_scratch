import torch

def greedy(logits):
    next = torch.argmax(logits, dim=-1)
    next = next.unsqueeze(1)
    return next

def top_k(logits, k):
    logits, indices = torch.topk(logits, k, dim=-1)

    logits = torch.softmax(logits, dim=-1)
    sampled = torch.multinomial(logits, 1)

    next = indices.gather(-1, sampled)
    return next

def top_p(logits, p):
    sorted, indices = torch.sort(logits, descending=True, dim=-1)
    prob = torch.softmax(sorted, dim=-1)
    cum_prob = torch.cumsum(prob, dim=-1)

    remove = cum_prob > p

    remove[..., 1:] = remove[..., :-1].clone()
    remove[..., 0] = False

    sorted = sorted.masked_fill(
        remove,
        float("-inf")
    )

    filtered_logits = torch.full_like(logits, float("-inf"))
    filtered_logits.scatter_(
        dim=-1,
        index=indices,
        src=sorted
    )

    probs = torch.softmax(filtered_logits, dim=-1)

    next = torch.multinomial(
        probs,
        num_samples=1
    )

    return next

def beamsearch(input_ids, attention_masks, model, beams, max_output_tokens, tokenizer, return_scores=False):


    batch_size, context_length = input_ids.shape
    device = input_ids.device
    vocab_size = model.config.vocab_size
    eos_token_id = tokenizer.eos_token_id

    finished = torch.zeros((batch_size, beams), dtype=torch.bool, device=device)
    input_ids = torch.unsqueeze(input_ids, 1).repeat(1, beams, 1)
    attention_masks = torch.unsqueeze(attention_masks, 1).repeat(1, beams, 1)

    beam_scores = torch.full((batch_size, beams), float("-inf"), device=device)
    beam_scores[:, 0] = 0.0
    token_lengths = torch.zeros((batch_size, beams), dtype=torch.long, device=device)
    past_key_values = None
    batch_indices = torch.arange(batch_size, device=device)


    # With a KV cache, model work and cache memory grow roughly linearly with beam width.
    # Each step ranks beams * vocab_size candidates, rather than keeping a search tree.
    for _ in range(max_output_tokens):

        current_length = input_ids.size(-1)
        flat_sequences = input_ids.reshape( batch_size * beams, current_length).contiguous()
        flat_masks =attention_masks.reshape(batch_size * beams, current_length).contiguous()

        model_input = flat_sequences if past_key_values is None else flat_sequences[:, -1:]
        outputs = model(input_ids=model_input, attention_mask=flat_masks,
                        past_key_values=past_key_values, use_cache=True, logits_to_keep=1)
        past_key_values = outputs.past_key_values
        logits = outputs.logits[:, -1, :]
        log_probs = torch.log_softmax(logits.float(), dim=-1)
        log_probs = log_probs.reshape(batch_size, beams, vocab_size)

        finished_log_probs = torch.full_like(log_probs, float("-inf"))
        finished_log_probs[..., eos_token_id] = 0.0
        log_probs = torch.where(finished.unsqueeze(-1), finished_log_probs, log_probs)

        candidate_scores = (beam_scores.unsqueeze(-1) + log_probs)
        candidate_scores = candidate_scores.reshape(batch_size, beams * vocab_size)
        if beams == 1:
            top_scores, top_indices = candidate_scores.max(dim=-1, keepdim=True)
        else:
            top_scores, top_indices = torch.topk(candidate_scores, k=beams, dim=-1)

        parent_beams = top_indices // vocab_size
        next_tokens = top_indices % vocab_size

        # Cache entries must follow the selected parent beams, including duplicates.
        if beams > 1:
            cache_indices = (batch_indices.unsqueeze(-1) * beams + parent_beams).reshape(-1)
            past_key_values.reorder_cache(cache_indices)

        gather_index = parent_beams.unsqueeze(-1).expand(-1, -1, current_length)
        input_ids = input_ids.gather(dim=1, index=gather_index)
        attention_masks =attention_masks.gather(dim=1, index=gather_index)
        input_ids = torch.cat([input_ids, next_tokens.unsqueeze(-1)], dim=-1)
        new_mask = torch.ones((batch_size, beams, 1), dtype=attention_masks.dtype, device=device)
        attention_masks = torch.cat([attention_masks, new_mask], dim=-1)
        beam_scores = top_scores

        finished = finished.gather(dim=1, index=parent_beams)
        token_lengths = token_lengths.gather(dim=1, index=parent_beams) + (~finished).long()
        finished |= (next_tokens == eos_token_id)
        if finished.all():
            break

    best_beam = beam_scores.argmax(dim=1)

    best_sequences = input_ids[
        batch_indices,
        best_beam
    ]

    if return_scores:
        return best_sequences, beam_scores[batch_indices, best_beam], token_lengths[batch_indices, best_beam]

    return best_sequences
