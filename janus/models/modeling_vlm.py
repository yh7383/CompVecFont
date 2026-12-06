# Copyright (c) 2023-2024 DeepSeek.
#
# Permission is hereby granted, free of charge, to any person obtaining a copy of
# this software and associated documentation files (the "Software"), to deal in
# the Software without restriction, including without limitation the rights to
# use, copy, modify, merge, publish, distribute, sublicense, and/or sell copies of
# the Software, and to permit persons to whom the Software is furnished to do so,
# subject to the following conditions:
#
# The above copyright notice and this permission notice shall be included in all
# copies or substantial portions of the Software.
#
# THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
# IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY, FITNESS
# FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE AUTHORS OR
# COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER LIABILITY, WHETHER
# IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM, OUT OF OR IN
# CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE SOFTWARE.

import os
import random
import torch
from torch import nn
from attrdict import AttrDict
from typing import Optional, Tuple, Callable, List, Union
from dataclasses import dataclass, field
from einops import rearrange
from transformers import (
    AutoConfig,
    AutoModelForCausalLM,
    LlamaConfig,
    LlamaForCausalLM,
    PreTrainedModel,
    SiglipVisionModel,
    SiglipVisionConfig,
)
from transformers.configuration_utils import PretrainedConfig
from transformers.file_utils import ModelOutput

from janus.models.clip_encoder import CLIPVisionTower
from janus.models.projector import MlpProjector


@dataclass
class CausalLMOutputWithCrossAttentions(ModelOutput):
    """
    Base class for causal language model (or autoregressive) outputs.

    Args:
        loss (`torch.FloatTensor` of shape `(1,)`, *optional*, returned when `labels` is provided):
            Language modeling loss (for next-token prediction).
        logits (`torch.FloatTensor` of shape `(batch_size, sequence_length, config.vocab_size)`):
            Prediction scores of the language modeling head (scores for each vocabulary token before SoftMax).
        hidden_states (`tuple(torch.FloatTensor)`, *optional*, returned when `output_hidden_states=True` is passed or when `config.output_hidden_states=True`):
            Tuple of `torch.FloatTensor` (one for the output of the embeddings, if the model has an embedding layer, +
            one for the output of each layer) of shape `(batch_size, sequence_length, hidden_size)`.

            Hidden-states of the model at the output of each layer plus the optional initial embedding outputs.
        attentions (`tuple(torch.FloatTensor)`, *optional*, returned when `output_attentions=True` is passed or when `config.output_attentions=True`):
            Tuple of `torch.FloatTensor` (one for each layer) of shape `(batch_size, num_heads, sequence_length,
            sequence_length)`.

            Attentions weights after the attention softmax, used to compute the weighted average in the self-attention
            heads.
        cross_attentions (`tuple(torch.FloatTensor)`, *optional*, returned when `output_attentions=True` is passed or when `config.output_attentions=True`):
            Tuple of `torch.FloatTensor` (one for each layer) of shape `(batch_size, num_heads, sequence_length,
            sequence_length)`.

            Cross attentions weights after the attention softmax, used to compute the weighted average in the
            cross-attention heads.
        past_key_values (`tuple(tuple(torch.FloatTensor))`, *optional*, returned when `use_cache=True` is passed or when `config.use_cache=True`):
            Tuple of `torch.FloatTensor` tuples of length `config.n_layers`, with each tuple containing the cached key,
            value states of the self-attention and the cross-attention layers if model is used in encoder-decoder
            setting. Only relevant if `config.is_decoder = True`.

            Contains pre-computed hidden-states (key and values in the attention blocks) that can be used (see
            `past_key_values` input) to speed up sequential decoding.
    """

    loss: Optional[torch.FloatTensor] = None
    logits: Optional[torch.FloatTensor] = None
    past_key_values: Optional[Tuple[Tuple[torch.FloatTensor]]] = None
    hidden_states: Optional[Tuple[torch.FloatTensor, ...]] = None
    attentions: Optional[Tuple[torch.FloatTensor, ...]] = None
    cross_attentions: Optional[Tuple[torch.FloatTensor, ...]] = None

class vision_head(torch.nn.Module):
    def __init__(self, params):
        super().__init__()
        self.output_mlp_projector = torch.nn.Linear(
            params.n_embed, params.image_token_embed
        )
        self.vision_activation = torch.nn.GELU()
        self.vision_head = torch.nn.Linear(
            params.image_token_embed, params.image_token_size
        )

    def forward(self, x):
        x = self.output_mlp_projector(x)
        x = self.vision_activation(x)
        x = self.vision_head(x)
        return x


def model_name_to_cls(cls_name):
    if "MlpProjector" in cls_name:
        cls = MlpProjector

    elif "CLIPVisionTower" in cls_name:
        cls = CLIPVisionTower

    elif "VQ" in cls_name:
        from janus.models.vq_model import VQ_models

        cls = VQ_models[cls_name]
    elif "vision_head" in cls_name:
        cls = vision_head
    else:
        raise ValueError(f"class_name {cls_name} is invalid.")

    return cls


def is_meta_init_context():
    try:
        default_device = torch.get_default_device()
        if str(default_device) == "meta":
            return True
    except Exception:
        pass

    try:
        return torch.empty(0).device.type == "meta"
    except Exception:
        return False


def build_siglip_vision_model(model_name_or_path):
    def build_from_config():
        siglip_config = AutoConfig.from_pretrained(model_name_or_path)
        vision_config = getattr(siglip_config, "vision_config", siglip_config)
        if isinstance(vision_config, dict):
            vision_config = SiglipVisionConfig(**vision_config)
        return SiglipVisionModel(vision_config)

    return build_from_config()


class VisionConfig(PretrainedConfig):
    model_type = "vision"
    cls: str = ""
    params: AttrDict = field(default_factory=AttrDict)

    def __init__(self, **kwargs):
        super().__init__(**kwargs)

        self.cls = kwargs.get("cls", "")
        if not isinstance(self.cls, str):
            self.cls = self.cls.__name__

        self.params = AttrDict(kwargs.get("params", {}))


class AlignerConfig(PretrainedConfig):
    model_type = "aligner"
    cls: str = ""
    params: AttrDict = field(default_factory=AttrDict)

    def __init__(self, **kwargs):
        super().__init__(**kwargs)

        self.cls = kwargs.get("cls", "")
        if not isinstance(self.cls, str):
            self.cls = self.cls.__name__

        self.params = AttrDict(kwargs.get("params", {}))


class GenVisionConfig(PretrainedConfig):
    model_type = "gen_vision"
    cls: str = ""
    params: AttrDict = field(default_factory=AttrDict)

    def __init__(self, **kwargs):
        super().__init__(**kwargs)

        self.cls = kwargs.get("cls", "")
        if not isinstance(self.cls, str):
            self.cls = self.cls.__name__

        self.params = AttrDict(kwargs.get("params", {}))


class GenAlignerConfig(PretrainedConfig):
    model_type = "gen_aligner"
    cls: str = ""
    params: AttrDict = field(default_factory=AttrDict)

    def __init__(self, **kwargs):
        super().__init__(**kwargs)

        self.cls = kwargs.get("cls", "")
        if not isinstance(self.cls, str):
            self.cls = self.cls.__name__

        self.params = AttrDict(kwargs.get("params", {}))


class GenHeadConfig(PretrainedConfig):
    model_type = "gen_head"
    cls: str = ""
    params: AttrDict = field(default_factory=AttrDict)

    def __init__(self, **kwargs):
        super().__init__(**kwargs)

        self.cls = kwargs.get("cls", "")
        if not isinstance(self.cls, str):
            self.cls = self.cls.__name__

        self.params = AttrDict(kwargs.get("params", {}))


class MultiModalityConfig(PretrainedConfig):
    model_type = "multi_modality"
    vision_config: VisionConfig
    aligner_config: AlignerConfig

    gen_vision_config: GenVisionConfig
    gen_aligner_config: GenAlignerConfig
    gen_head_config: GenHeadConfig

    language_config: LlamaConfig

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        vision_config = kwargs.get("vision_config", {})
        self.vision_config = VisionConfig(**vision_config)

        aligner_config = kwargs.get("aligner_config", {})
        self.aligner_config = AlignerConfig(**aligner_config)

        gen_vision_config = kwargs.get("gen_vision_config", {})
        self.gen_vision_config = GenVisionConfig(**gen_vision_config)

        gen_aligner_config = kwargs.get("gen_aligner_config", {})
        self.gen_aligner_config = GenAlignerConfig(**gen_aligner_config)

        gen_head_config = kwargs.get("gen_head_config", {})
        self.gen_head_config = GenHeadConfig(**gen_head_config)

        language_config = kwargs.get("language_config", {})
        if isinstance(language_config, LlamaConfig):
            self.language_config = language_config
        else:
            self.language_config = LlamaConfig(**language_config)


class MultiModalityPreTrainedModel(PreTrainedModel):
    config_class = MultiModalityConfig
    base_model_prefix = "multi_modality"
    _no_split_modules = []
    _skip_keys_device_placement = "past_key_values"
    all_tied_weights_keys = {}


class MultiModalityCausalLM(MultiModalityPreTrainedModel):
    def __init__(self, config: MultiModalityConfig):
        super().__init__(config)

        self.special_token_map = config.special_token_map

        # 它自己的aligner
        # vision_config = config.vision_config
        # vision_cls = model_name_to_cls(vision_config.cls)
        # self.vision_model = vision_cls(**vision_config.params)
        #
        # aligner_config = config.aligner_config
        # aligner_cls = model_name_to_cls(aligner_config.cls)
        # self.aligner = aligner_cls(aligner_config.params)

        gen_vision_config = config.gen_vision_config
        gen_vision_cls = model_name_to_cls(gen_vision_config.cls)
        self.gen_vision_model = gen_vision_cls()

        gen_aligner_config = config.gen_aligner_config
        gen_aligner_cls = model_name_to_cls(gen_aligner_config.cls)
        self.gen_aligner = gen_aligner_cls(gen_aligner_config.params)

        self.gen_head_config = config.gen_head_config
        gen_head_cls = model_name_to_cls(self.gen_head_config.cls)
        self.gen_head = gen_head_cls(self.gen_head_config.params)

        self.gen_embed = torch.nn.Embedding(
            gen_vision_config.params.image_token_size, gen_vision_config.params.n_embed
        )

        self.language_config = config.language_config
        self.language_model = LlamaForCausalLM(self.language_config)

        self.style_encoder = build_siglip_vision_model(config.style_encoder)
        self.content_encoder = build_siglip_vision_model(config.content_encoder)
        style_encoder_hidden_size = self.style_encoder.config.hidden_size
        content_encoder_hidden_size = self.content_encoder.config.hidden_size
        self.style_adapter = nn.Linear(style_encoder_hidden_size, config.language_config.hidden_size)
        self.content_adapter = nn.Linear(content_encoder_hidden_size, config.language_config.hidden_size)

        self.log_vars = nn.Parameter(torch.zeros(2))

    def init_new_token_from_old_tokens(self, new_token_id, old_token_ids):
        # print(old_token_ids)
        device = self.language_model.model.embed_tokens.weight.device
        old_ids_tensor = torch.tensor(old_token_ids, dtype=torch.long, device=device)
        self.language_model.model.embed_tokens.weight.data[new_token_id, :] = \
            self.language_model.model.embed_tokens.weight.data[old_ids_tensor].mean(dim=0)
        self.language_model.lm_head.weight.data[new_token_id, :] = \
            self.language_model.lm_head.weight.data[old_ids_tensor].mean(dim=0)

    def init_new_tokens(self, tokenizer):
        # words = ["SVG", "move", "point", "coordinate"]
        words = ["M"]
        self.init_new_token_from_old_tokens(
            tokenizer.convert_tokens_to_ids("<M>"),
            [tokenizer.encode(word, add_special_tokens=False)[0] for word in words]
        )
        # words = ["SVG", "line", "point", "coordinate"]
        words = ["L"]
        self.init_new_token_from_old_tokens(
            tokenizer.convert_tokens_to_ids("<L>"),
            [tokenizer.encode(word, add_special_tokens=False)[0] for word in words]
        )
        # words = ["SVG", "curve", "point", "coordinate"]
        words = ["C"]
        self.init_new_token_from_old_tokens(
            tokenizer.convert_tokens_to_ids("<C>"),
            [tokenizer.encode(word, add_special_tokens=False)[0] for word in words]
        )
        words = ["Z"]
        self.init_new_token_from_old_tokens(
            tokenizer.convert_tokens_to_ids("<Z>"),
            [tokenizer.encode(word, add_special_tokens=False)[0] for word in words]
        )
        for i in range(512):
            # words = ["SVG", "coordinate", f"{i}"]
            words = f"{i}"
            # print(words)
            self.init_new_token_from_old_tokens(
                tokenizer.convert_tokens_to_ids(f"<{i}>"),
                [tokenizer.encode(word, add_special_tokens=False)[0] for word in words]
            )


    def gradient_checkpointing_enable(self, **kwargs):
        self.language_model.gradient_checkpointing_enable(**kwargs)
        # self.language_model.gradient_checkpointing_enable(gradient_checkpointing_kwargs=gradient_checkpointing_kwargs)

    def gradient_checkpointing_disable(self, **kwargs):
        self.language_model.gradient_checkpointing_disable(**kwargs)

    def forward(
        self,
        input_ids: torch.Tensor | None = None,
        position_ids: torch.Tensor | None = None,
        attention_mask: torch.Tensor | None = None,
        content_pixel_values: torch.FloatTensor | None = None,
        style_pixel_values: torch.FloatTensor | None = None,
        target_pixel_values: torch.FloatTensor | None = None,
        content_mask: torch.ByteTensor | None = None,
        style_mask: torch.ByteTensor | None = None,
        target_pixel_mask: torch.ByteTensor | None = None,
        prompt_mask: torch.ByteTensor | None = None,
        target_svg_ids: torch.LongTensor | None = None,
        **kwargs,
    ):
        """
        Args:
            input_ids (torch.LongTensor): [b, T]
            content_pixel_values (torch.FloatTensor):   [b, 3, h, w]
            style_pixel_values (torch.FloatTensor):   [b, R, 3, h, w]
            target_pixel_values (torch.FloatTensor):   [b, 3, h, w]
            target_svg_ids (torch.LongTensor): [b, T]
        Returns:
            input_embeds (torch.Tensor): [b, T, D]
        """
        dtype = next(self.style_encoder.parameters()).dtype
        target_pixel_values = target_pixel_values.to(dtype)
        content_pixel_values = content_pixel_values.to(dtype)
        style_pixel_values = style_pixel_values.to(dtype)
        if content_mask is not None:
            input_embeds = self.prepare_input_embeds_(
                input_ids,
                content_pixel_values,
                style_pixel_values,
                target_pixel_values=target_pixel_values,
                content_mask=content_mask,
                style_mask=style_mask,
                target_pixel_mask=target_pixel_mask
            )
        else:
            input_embeds = self.prepare_input_embeds(input_ids, content_pixel_values, style_pixel_values, target_pixel_values)
        if torch.isnan(input_embeds).any():
            raise FloatingPointError("Nonfinite multimodal embeddings")
        if target_pixel_mask is not None:
            target_pixel_labels = self.prepare_target_pixel_labels_(input_ids, target_pixel_values, target_pixel_mask)
        else:
            target_pixel_labels = self.prepare_target_pixel_labels(input_ids, target_pixel_values)
        if prompt_mask is not None:
            target_text_labels = self.prepare_target_text_labels_(input_ids, target_pixel_mask, prompt_mask)
        else:
            target_text_labels = self.prepare_target_text_labels(input_ids)
        transformer_outputs = self.language_model(
            inputs_embeds=input_embeds,
            attention_mask=attention_mask,
            position_ids=position_ids,
            return_dict=True,
            output_hidden_states=True,
            use_cache=False,
        )
        hidden_states = transformer_outputs.hidden_states[-1]
        text_logits = transformer_outputs.logits
        pixel_logits = self.gen_head(hidden_states)

        if target_pixel_labels is not None:
            # print(f"pixel_logits Max: {pixel_logits.max().item()}, Min: {pixel_logits.min().item()}")
            # valid_labels = target_pixel_labels != -100
            # if not valid_labels.any():
            #     print("警告：当前 Batch 的target_pixel_labels所有 Label 均为 -100，导致 Loss 为 0！")
            pixel_loss = self.language_model.loss_function(
                pixel_logits,
                target_pixel_labels,
                vocab_size=self.gen_head_config.params.image_token_size,
                **kwargs,
            )
            # precision1 = torch.exp(-self.log_vars[0])
            # pixel_loss = precision1 * pixel_loss + self.log_vars[0]
        if target_text_labels is not None:
            # text_logits = text_logits
            # text_logits = torch.clamp(text_logits, min=-32000, max=32000)  # 防止 BF16 溢出
            # print(f"text_logits Max: {text_logits.max().item()}, Min: {text_logits.min().item()}")
            # print("target_text_labels", target_text_labels.size())
            # valid_labels = target_text_labels != -100
            # if not valid_labels.any():
            #     print("警告：当前 Batch 的target_pixel_labels所有 Label 均为 -100，导致 Loss 为 0！")
            # target_text_labels
            text_loss = self.language_model.loss_function(
                text_logits,
                target_text_labels,
                vocab_size=self.language_config.vocab_size,
                **kwargs,
            )
            # precision2 = torch.exp(-self.log_vars[1])
            # text_loss = precision2 * text_loss + self.log_vars[1]
            # precision2 = torch.exp(-self.log_vars[1]).clamp(max=0.1)
            # text_loss = precision2 * text_loss + self.log_vars[1]
        if os.environ.get("RANK", "0") == "0" and random.random() < 0.001:
        # if os.environ.get("RANK", "0") == "0":
            with torch.no_grad():
                self.print_logit_label(pixel_logits, target_pixel_labels)
                self.print_logit_label(text_logits, target_text_labels)
                print("pixel_loss: ", pixel_loss, "text_loss: ", text_loss)
                # print("text_loss: ", text_loss)

        loss = pixel_loss / 2 + text_loss
        # loss = pixel_loss
        # if loss.item() > 2:
        #     print(loss)
        # if os.environ.get("RANK", "0") == "0":
        #     print("text_loss:", text_loss)
        #     print("text_logits:", torch.isnan(input_embeds).any())
        #     print("input_embeds finite:", torch.isfinite(input_embeds).all())
        #     print("input_embeds finite:", torch.isfinite(input_embeds).all())
        #     print("logits finite:", torch.isfinite(target_pixel_labels).all())
        #     print("pixel_loss finite:", torch.isfinite(pixel_loss))
        #     print("text_loss finite:", torch.isfinite(text_loss))

        return CausalLMOutputWithCrossAttentions(
            loss=loss,
            logits=text_logits,
            past_key_values=transformer_outputs.past_key_values,
            hidden_states=transformer_outputs.hidden_states,
            attentions=transformer_outputs.attentions,
            # cross_attentions=transformer_outputs.cross_attentions,
        )

    def print_logit_label(self, logits, labels):
        shift_logits = logits[..., :-1, :].contiguous()
        shift_labels = labels[..., 1:].contiguous()
        preds = torch.argmax(shift_logits, dim=-1)
        mask = (shift_labels != -100)
        active_preds = preds[mask]
        active_labels = shift_labels[mask]
        if active_labels.numel() > 0:
            # 计算 Token 级别的准确率
            correct = (active_preds == active_labels).sum().item()
            accuracy = correct / active_labels.numel()
            print(f"\n" + "=" * 40)
            print(f"预测准确率 (Acc): {accuracy:.4f}")
            num_to_show = min(50, active_labels.numel())
            print(f"Preds (前{num_to_show}位):  {active_preds[:num_to_show].cpu().tolist()}")
            print(f"Labels(前{num_to_show}位):  {active_labels[:num_to_show].cpu().tolist()}")

            matches = (active_preds == active_labels)
            same_tokens = active_preds[matches].cpu().tolist()
            print(f"匹配成功: {same_tokens}")


        else:
            print("\n[Visual Gen Check] 当前 Batch 经过位移后无有效图像数据 (均为 -100)")

    def prepare_target_pixel_labels(
        self,
        input_ids: torch.LongTensor,
        target_pixel_values: torch.FloatTensor,
    ):
        bs = input_ids.size(0)
        _, _, all_image_ids = self.gen_vision_model.encode(target_pixel_values)
        target_pixel_tokens = all_image_ids[2].reshape(bs, -1)
        # target_pixel_tokens = self.gen_vision_model.encode(target_pixel_values)[2][2].reshape(bs, -1)
        # print("target_pixel_tokens:", target_pixel_tokens.size())
        if target_pixel_tokens.size(0) != input_ids.size(0):
            target_pixel_tokens = target_pixel_tokens.unsqueeze(0)
        target_start_idx, target_end_idx = self.get_image_bounds(input_ids, "<generated image>", "</generated image>")
        target_start_idx, target_end_idx = target_start_idx - 1, target_end_idx + 1
        labels = self.insert_image_tokens(input_ids, target_pixel_tokens, target_start_idx, target_end_idx)

        labels[:, :target_start_idx + 1] = -100
        labels[:, target_end_idx:] = -100
        return labels

    def prepare_target_pixel_labels_(
        self,
        input_ids: torch.LongTensor,
        target_pixel_values: torch.FloatTensor,
        target_pixel_mask: torch.ByteTensor | None = None,
    ):
        bs = input_ids.size(0)
        _, _, all_image_ids = self.gen_vision_model.encode(target_pixel_values)
        target_pixel_tokens = all_image_ids[2].reshape(bs, -1)
        # input_embeds[content_mask] = content_embeds.reshape(-1, content_embeds.shape[-1])
        labels = torch.full(input_ids.size(), -100, dtype=input_ids.dtype, device=input_ids.device)
        labels[target_pixel_mask] = target_pixel_tokens.view(-1)
        return labels

    def prepare_target_text_labels(
        self,
        input_ids: torch.LongTensor,
    ):
        target_start_idx, target_end_idx = self.get_image_bounds(input_ids, "<generated image>", "</generated image>")
        target_start_idx, target_end_idx = target_start_idx - 1, target_end_idx + 1
        assistant_idx = self.get_assistant_index(input_ids)
        labels = input_ids.clone()
        labels[:, :assistant_idx + 1] = -100
        labels[:, target_start_idx + 1:target_end_idx] = -100
        return labels

    def prepare_target_text_labels_(
        self,
        input_ids: torch.LongTensor,
        target_pixel_mask: torch.ByteTensor | None = None,
        prompt_mask: torch.ByteTensor | None = None,
    ):
        labels = input_ids.clone()
        labels[~prompt_mask] = -100
        labels[target_pixel_mask] = -100
        return labels

    def prepare_input_embeds(
        self,
        input_ids: torch.LongTensor,
        content_pixel_values: torch.FloatTensor,
        style_pixel_values: torch.FloatTensor,
        target_pixel_values: torch.FloatTensor,
    ):
        prompt_embeds = self.prepare_prompt_embeds(input_ids, content_pixel_values, style_pixel_values)
        input_embeds = self.prepare_target_embeds(input_ids, prompt_embeds, target_pixel_values)
        return input_embeds

    def prepare_input_embeds_(
        self,
        input_ids: torch.LongTensor,
        content_pixel_values: torch.FloatTensor,
        style_pixel_values: torch.FloatTensor,
        target_pixel_values: torch.FloatTensor | None = None,
        target_pixel_ids: torch.LongTensor | None = None,
        content_mask: torch.ByteTensor | None = None,
        style_mask: torch.ByteTensor | None = None,
        target_pixel_mask: torch.ByteTensor | None = None,
    ):
        input_embeds = self.language_model.get_input_embeddings()(input_ids)
        content_embeds = self.prepare_content_embeds(content_pixel_values)
        style_embeds = self.prepare_style_embeds(style_pixel_values)
        if target_pixel_values is not None:
            target_pixel_embeds = self.prepare_target_pixel_embeds(target_pixel_values)
        elif target_pixel_ids is not None:
            target_pixel_embeds = self.gen_aligner(self.gen_embed(target_pixel_ids))
        # self.prepare_target_pixel_embeds(target_pixel_values)
        input_embeds[content_mask] = content_embeds.reshape(-1, content_embeds.shape[-1])
        input_embeds[style_mask] = style_embeds.reshape(-1, style_embeds.shape[-1])
        input_embeds[target_pixel_mask] = target_pixel_embeds.reshape(-1, target_pixel_embeds.shape[-1])
        return input_embeds


    def prepare_target_embeds(
        self,
        input_ids: torch.LongTensor,
        prompt_embeds: torch.LongTensor,
        target_pixel_values: torch.FloatTensor,
    ):
        target_embeds = self.prepare_target_pixel_embeds(target_pixel_values)
        target_start_idx, target_end_idx = self.get_image_bounds(input_ids, "<generated image>", "</generated image>")
        target_start_idx, target_end_idx = target_start_idx - 1, target_end_idx + 1
        inputs_embeds = self.insert_image_embeds(prompt_embeds, target_embeds, target_start_idx, target_end_idx)
        return inputs_embeds

    def prepare_prompt_embeds(
        self,
        input_ids: torch.LongTensor,
        content_pixel_values: torch.FloatTensor,
        style_pixel_values: torch.FloatTensor,
    ):
        inputs_embeds = self.language_model.get_input_embeddings()(input_ids)
        content_embeds = self.prepare_content_embeds(content_pixel_values)
        style_embeds = self.prepare_style_embeds(style_pixel_values)

        content_start_idx, content_end_idx = self.get_image_bounds(input_ids, "<content>", "</content>")
        style_start_idx, style_end_idx = self.get_image_bounds(input_ids, "<style>", "</style>")

        inputs_embeds = self.insert_image_embeds(inputs_embeds, content_embeds, content_start_idx, content_end_idx)
        assert inputs_embeds.size(1) == input_ids.size(1)
        inputs_embeds = self.insert_image_embeds(inputs_embeds, style_embeds, style_start_idx, style_end_idx)
        assert inputs_embeds.size(1) == input_ids.size(1)

        return inputs_embeds

    def prepare_content_embeds(
        self,
        content_pixel_values: torch.FloatTensor,
    ):
        content_encoder_output = self.content_encoder(content_pixel_values).last_hidden_state  # [batch*ref_num, seq_len, 768]
        content_embeds = self.content_adapter(content_encoder_output)
        return content_embeds

    def prepare_style_embeds(
        self,
        style_pixel_values: torch.FloatTensor,
    ):
        bs, ref_num = style_pixel_values.size(0), style_pixel_values.size(1)
        style_imgs_resize = style_pixel_values.reshape(-1, *style_pixel_values.shape[2:])  # [batch*ref_num, 3, H, W]

        # Process through style_encoder
        style_encoder_output = self.style_encoder(style_imgs_resize).last_hidden_state  # [batch*ref_num, seq_len, 768]
        style_encoder_output = self.style_adapter(style_encoder_output)  # [batch*ref_num, seq_len, hidden_size]
        style_encoder_output = style_encoder_output.reshape(bs, ref_num, *style_encoder_output.shape[1:])  # [batch, ref_num, seq_len, hidden_size]
        style_embeds = style_encoder_output.mean(dim=(1))
        return style_embeds

    def prepare_target_pixel_embeds(
        self,
        target_pixel_values: torch.FloatTensor,
    ):
        bs = target_pixel_values.size(0)
        _, _, all_image_ids = self.gen_vision_model.encode(target_pixel_values)
        image_ids = all_image_ids[2].reshape(bs, -1)
        images_embeds = self.gen_aligner(self.gen_embed(image_ids))
        # images_embeds = self.aligner(self.vision_model(target_pixel_values))
        return images_embeds

    def get_image_bounds(
        self,
        input_ids: torch.LongTensor,
        start_token,
        end_token,
    ):
        # 找indices
        start_coords = (input_ids == self.special_token_map[start_token]).nonzero()
        end_coords = (input_ids == self.special_token_map[end_token]).nonzero()
        # 检查是否每个 batch 都正好有一个开始和结束标记
        if len(start_coords) != input_ids.shape[0] or len(end_coords) != input_ids.shape[0]:
            raise ValueError("某些样本中缺失或包含了多个 image 标记，请检查预处理逻辑。")
        # 假设每个 batch 只有一个图像区间
        start_idx = start_coords[0, 1].item() + 1
        end_idx = end_coords[0, 1].item() - 1
        return start_idx, end_idx

    def get_assistant_index(
        self,
        input_ids: torch.LongTensor,
    ):
        # Assistant 77398
        assistant_coords = (input_ids == 77398).nonzero()
        # 检查是否每个 batch 都正好有一个开始和结束标记
        # 假设每个 batch 只有一个图像区间
        assistant_idx = assistant_coords[0, 1].item()
        return assistant_idx


    def insert_image_embeds(
        self,
        inputs_embeds,
        img_embeds,
        start_idx,
        end_idx
    ):
        # 1. 提取开始索引前的内容
        prefix = inputs_embeds[:, :start_idx + 1, :]
        # 2. 提取结束索引后的内容
        # 注意：如果 img_embeds 替换了 [start:end] 之间的内容，就从 end_idx 开始切
        suffix = inputs_embeds[:, end_idx:, :]
        # 3. 拼接：前段 + 图像 + 后段
        # dim=1 是序列长度维度
        combined = torch.cat([prefix, img_embeds, suffix], dim=1)
        return combined

    def insert_image_tokens(
        self,
        inputs_ids,
        image_tokens,
        start_idx,
        end_idx
    ):
        # 1. 提取开始索引前的内容
        prefix = inputs_ids[:, :start_idx + 1]
        # 2. 提取结束索引后的内容
        # 注意：如果 img_embeds 替换了 [start:end] 之间的内容，就从 end_idx 开始切
        suffix = inputs_ids[:, end_idx:]
        # 3. 拼接：前段 + 图像 + 后段
        # dim=1 是序列长度维度
        combined = torch.cat([prefix, image_tokens, suffix], dim=1)
        return combined

    def prepare_gen_img_embeds(self, image_ids: torch.LongTensor):
        return self.gen_aligner(self.gen_embed(image_ids))


AutoConfig.register("vision", VisionConfig)
AutoConfig.register("aligner", AlignerConfig)
AutoConfig.register("gen_vision", GenVisionConfig)
AutoConfig.register("gen_aligner", GenAlignerConfig)
AutoConfig.register("gen_head", GenHeadConfig)
AutoConfig.register("multi_modality", MultiModalityConfig)
AutoModelForCausalLM.register(MultiModalityConfig, MultiModalityCausalLM)
