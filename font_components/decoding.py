"""Decoding extracted from the original inference_imgcomponentsvg.py."""
import re
import torch
import numpy as np
IMG_SIZE=384
PATCH_SIZE=16
def sample_top_k(logits, temperature=1.0, top_k=50):
    """
    logits: [B, vocab_size]
    return: [B, 1]
    """
    if temperature <= 0:
        raise ValueError('temperature must be > 0')
    logits = logits / temperature
    top_k = min(top_k, logits.shape[-1])
    (topk_logits, topk_indices) = torch.topk(logits, k=top_k, dim=-1)
    probs = torch.softmax(topk_logits, dim=-1)
    sampled_idx = torch.multinomial(probs, num_samples=1)
    next_token = topk_indices.gather(dim=-1, index=sampled_idx)
    return next_token

def extract_component_paths(svg_text):
    tokens = re.findall('<([^>]+)>', svg_text)
    components = []
    current_component_id = None
    current_tokens = []

    def flush_component():
        if not current_tokens:
            return
        path = tokens_to_svg_path(current_tokens)
        if path:
            components.append((current_component_id, path))
    for token in tokens:
        component_match = re.fullmatch('component-(\\d+)', token)
        if component_match:
            flush_component()
            current_component_id = component_match.group(1)
            current_tokens = []
            continue
        if token == '/component':
            flush_component()
            current_component_id = None
            current_tokens = []
            continue
        if token in {'component', 'generated SVG', '/generated SVG', '｜end▁of▁sentence｜'}:
            continue
        if 'stroke' in token:
            continue
        current_tokens.append(token)
    flush_component()
    if components:
        return components
    fallback_path = tokens_to_svg_path((token for token in tokens if 'component' not in token and 'generated SVG' not in token and ('stroke' not in token) and (token != '｜end▁of▁sentence｜')))
    return [(None, fallback_path)] if fallback_path else []

@torch.inference_mode()
def decode_image_tokens(vl_gpt, image_tokens):
    batch_size = image_tokens.shape[0]
    dec = vl_gpt.gen_vision_model.decode_code(image_tokens.to(dtype=torch.int), shape=[batch_size, 8, IMG_SIZE // PATCH_SIZE, IMG_SIZE // PATCH_SIZE])
    dec = dec.to(torch.float32).cpu().numpy().transpose(0, 2, 3, 1)
    dec = np.clip((dec + 1) / 2 * 255, 0, 255)
    visual_img = np.zeros((batch_size, IMG_SIZE, IMG_SIZE, 3), dtype=np.uint8)
    visual_img[:, :, :, :] = dec
    return visual_img

@torch.inference_mode()
def generate_image_tokens_with_cache(vl_gpt, inputs_embeds, image_token_num=576, parallel_size=1, temperature=1.0, top_k=5):
    """
    生成 image tokens，同时保留 KV cache。

    返回的 past_key_values 已经覆盖：
        image_prompt_embeds + all generated image token embeddings

    注意：
        自回归中，最后一个采样出的 image token 还没有进 cache。
        所以循环结束后要额外 forward 一次。
    """
    device = inputs_embeds.device
    generated_image_tokens = torch.empty((parallel_size, image_token_num), dtype=torch.long, device=device)
    cur_inputs_embeds = inputs_embeds
    past_key_values = None
    outputs = None
    for step in range(image_token_num):
        outputs = vl_gpt.language_model(inputs_embeds=cur_inputs_embeds, use_cache=True, past_key_values=past_key_values, return_dict=True, output_hidden_states=True)
        past_key_values = outputs.past_key_values
        hidden = outputs.hidden_states[-1][:, -1, :]
        logits = vl_gpt.gen_head(hidden)
        next_token = sample_top_k(logits, temperature=temperature, top_k=top_k)
        generated_image_tokens[:, step] = next_token.squeeze(-1)
        cur_inputs_embeds = vl_gpt.prepare_gen_img_embeds(next_token)
    outputs = vl_gpt.language_model(inputs_embeds=cur_inputs_embeds, use_cache=True, past_key_values=past_key_values, return_dict=True, output_hidden_states=False)
    past_key_values = outputs.past_key_values
    return (generated_image_tokens, past_key_values, outputs)

def expand_past_key_values(past_key_values, beam_size):
    """
    Expand KV cache from batch=1 to batch=beam_size.

    Supports both:
        1. HuggingFace Cache / DynamicCache
        2. legacy tuple past_key_values
    """
    if hasattr(past_key_values, 'batch_repeat_interleave'):
        out = past_key_values.batch_repeat_interleave(beam_size)
        if out is None:
            return past_key_values
        return out
    expanded = []
    for layer_past in past_key_values:
        expanded_layer = []
        for past_state in layer_past:
            expanded_state = past_state.repeat_interleave(repeats=beam_size, dim=0).contiguous()
            expanded_layer.append(expanded_state)
        expanded.append(tuple(expanded_layer))
    return tuple(expanded)

def reorder_past_key_values(past_key_values, beam_indices):
    """
    Reorder KV cache according to selected beam indices.

    Supports both:
        1. HuggingFace Cache / DynamicCache
        2. legacy tuple past_key_values
    """
    if hasattr(past_key_values, 'reorder_cache'):
        out = past_key_values.reorder_cache(beam_indices)
        if out is None:
            return past_key_values
        return out
    if hasattr(past_key_values, 'batch_select_indices'):
        out = past_key_values.batch_select_indices(beam_indices)
        if out is None:
            return past_key_values
        return out
    reordered = []
    for layer_past in past_key_values:
        reordered_layer = []
        for past_state in layer_past:
            reordered_state = past_state.index_select(dim=0, index=beam_indices).contiguous()
            reordered_layer.append(reordered_state)
        reordered.append(tuple(reordered_layer))
    return tuple(reordered)

def get_first_stop_positions(tokens, stop_token_id):
    """
    tokens: [beam_size, seq_len]
    return lengths: [beam_size]
    """
    (beam_size, seq_len) = tokens.shape
    lengths = torch.full((beam_size,), seq_len, dtype=torch.long, device=tokens.device)
    stop_mask = tokens == stop_token_id
    for beam_idx in range(beam_size):
        pos = stop_mask[beam_idx].nonzero(as_tuple=False)
        if pos.numel() > 0:
            lengths[beam_idx] = pos[0].item() + 1
    return lengths

def select_best_beam(beam_tokens, beam_scores, stop_token_id, length_penalty=0.7):
    """
    选择 length-normalized score 最高的 beam。
    """
    lengths = get_first_stop_positions(beam_tokens, stop_token_id=stop_token_id)
    norm_scores = beam_scores / lengths.float() ** length_penalty
    best_idx = torch.argmax(norm_scores).item()
    best_len = lengths[best_idx].item()
    return beam_tokens[best_idx:best_idx + 1, :best_len]

@torch.inference_mode()
def generate_svg_tokens_from_cache_beam(vl_gpt, past_key_values, first_logits, max_new_tokens=2048, stop_token_id=100001, beam_size=5, length_penalty=0.7):
    """
    从已有 KV cache 开始 beam search 生成 SVG tokens。

    past_key_values 已经包含:
        image_prompt + image_tokens + suffix_before_svg

    first_logits:
        prefix 最后一个位置预测第一个 SVG token 的 logits。
        shape: [1, vocab_size]
    """
    if first_logits.shape[0] != 1:
        raise RuntimeError(f'Beam search currently expects batch size 1, got {first_logits.shape[0]}')
    device = first_logits.device
    vocab_size = first_logits.shape[-1]
    log_probs = torch.log_softmax(first_logits, dim=-1)
    (top_scores, top_tokens) = torch.topk(log_probs, k=beam_size, dim=-1)
    beam_scores = top_scores.squeeze(0)
    beam_tokens = top_tokens.squeeze(0).unsqueeze(1)
    finished = beam_tokens[:, -1] == stop_token_id
    past_key_values = expand_past_key_values(past_key_values, beam_size=beam_size)
    cur_input_ids = beam_tokens[:, -1:].contiguous()
    for step in range(1, max_new_tokens):
        cur_inputs_embeds = vl_gpt.language_model.get_input_embeddings()(cur_input_ids)
        outputs = vl_gpt.language_model(inputs_embeds=cur_inputs_embeds, use_cache=True, past_key_values=past_key_values, return_dict=True, output_hidden_states=False)
        past_key_values = outputs.past_key_values
        logits = outputs.logits[:, -1, :]
        log_probs = torch.log_softmax(logits, dim=-1)
        if finished.any():
            log_probs[finished] = -float('inf')
            log_probs[finished, stop_token_id] = 0.0
        candidate_scores = beam_scores[:, None] + log_probs
        candidate_scores = candidate_scores.view(-1)
        (top_scores, top_indices) = torch.topk(candidate_scores, k=beam_size, dim=-1)
        next_beam_indices = top_indices // vocab_size
        next_token_ids = top_indices % vocab_size
        beam_tokens = beam_tokens.index_select(dim=0, index=next_beam_indices)
        beam_tokens = torch.cat([beam_tokens, next_token_ids.unsqueeze(1)], dim=1)
        past_key_values = reorder_past_key_values(past_key_values, next_beam_indices)
        beam_scores = top_scores
        finished = finished.index_select(dim=0, index=next_beam_indices) | (next_token_ids == stop_token_id)
        cur_input_ids = next_token_ids.unsqueeze(1)
        if finished.all():
            break
    best_tokens = select_best_beam(beam_tokens=beam_tokens, beam_scores=beam_scores, stop_token_id=stop_token_id, length_penalty=length_penalty)
    return best_tokens

def tokens_to_svg_path(tokens):
    return " ".join(t for t in tokens if t in {"M","L","C","Z"} or re.fullmatch(r"[+-]?(?:\d+(?:\.\d*)?|\.\d+)", t))
