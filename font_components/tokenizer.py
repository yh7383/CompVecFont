"""Keep the checkpoint's saved tokenizer rules in both training and decoding."""
import json
from pathlib import Path

from tokenizers import Tokenizer
from transformers import PreTrainedTokenizerFast
from janus.models import VLChatProcessor


def verify_tokenizer(tokenizer, processor_path):
    path = Path(processor_path) / 'tokenizer.json'
    saved = json.loads(path.read_text())
    actual = json.loads(tokenizer.backend_tokenizer.to_str())
    for key in ('normalizer', 'pre_tokenizer', 'decoder', 'post_processor'):
        if actual[key] != saved[key]:
            raise ValueError(f'Tokenizer rule was changed: {key}')
    reference = Tokenizer.from_file(str(path))
    for text in ('Hello world.\nNext line.', 'Help me generate glyph images and SVG codes that blend content and style.\n', '空格 space\n换行'):
        ids = reference.encode(text, add_special_tokens=True).ids
        if tokenizer.encode(text) != ids:
            raise ValueError('Tokenizer differs from the saved tokenizer.json')
        if tokenizer.decode(ids, skip_special_tokens=False) != reference.decode(ids, skip_special_tokens=False):
            raise ValueError('Tokenizer decoding differs from tokenizer.json')
    for token in saved['added_tokens']:
        if tokenizer.convert_tokens_to_ids(token['content']) != token['id']:
            raise ValueError(f'Changed token ID: {token["content"]}')
        if token['special'] and tokenizer.encode(token['content'], add_special_tokens=False) != [token['id']]:
            raise ValueError(f'Special token split: {token["content"]}')


def load_verified_processor(processor_path):
    tokenizer = PreTrainedTokenizerFast.from_pretrained(processor_path, local_files_only=True)
    verify_tokenizer(tokenizer, processor_path)
    processor = VLChatProcessor.from_pretrained(processor_path, local_files_only=True)
    # Fix the actual tokenizer used by the dataloader, not just a decoder in main.
    processor.tokenizer = tokenizer
    verify_tokenizer(processor.tokenizer, processor_path)
    return processor


def token_id(tokenizer, token):
    if token not in tokenizer.get_vocab():
        raise ValueError(f'Missing token in saved vocabulary: {token}')
    value = tokenizer.convert_tokens_to_ids(token)
    if tokenizer.encode(token, add_special_tokens=False) != [value]:
        raise ValueError(f'Task token is not atomic: {token}')
    return value
