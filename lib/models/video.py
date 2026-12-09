"""Add spectral prompting to the official SAM2 video predictor."""
from pathlib import Path
import torch
from sam2.sam2_video_predictor import SAM2VideoPredictor
from lib.train.dataset import frame_paths, preprocess_hsi, read_image
from lib.models.spectral import safe_fuse


class MDHVideoPredictor(SAM2VideoPredictor):
    def init_custom_modules(self, prompter, post_adapters, domain_name,
                            norm_protocol, domain_idx_tensor, args):
        self.prompter = prompter
        self.post_adapters = post_adapters
        self.domain_name = domain_name
        self.norm_protocol = norm_protocol
        self.domain_idx = domain_idx_tensor
        self.args = args
        self.current_hsi_feature = None
        self.current_box_for_diag = None
        self.last_diag = {}

    def init_state(self, video_path, hsi_path_root, **kwargs):
        frames = frame_paths(video_path)
        self.hsi_paths = [Path(hsi_path_root) / (p.stem + '.png') for p in frames]
        self._hsi_cache = {}
        self.current_hsi_feature = None
        kwargs.setdefault('offload_video_to_cpu', True)
        kwargs.setdefault('offload_state_to_cpu', True)
        return super().init_state(video_path, **kwargs)

    def _get_image_feature(self, inference_state, frame_idx, batch_size):
        # SAM2 handles RGB loading, encoding, high-resolution projections and caching.
        features = super()._get_image_feature(inference_state, frame_idx, batch_size)
        if frame_idx not in self._hsi_cache:
            raw_hsi = read_image(self.hsi_paths[frame_idx], -1)
            hsi = preprocess_hsi(raw_hsi, self.domain_name, self.norm_protocol)
            self._hsi_cache = {frame_idx: hsi.unsqueeze(0).to(self.device)}
        self.current_hsi_feature = self._hsi_cache[frame_idx]
        return features

    def hijack_decoder(self):
        if getattr(self, '_decoder_hijacked', False):
            return
        original_forward = self.sam_mask_decoder.forward

        def spectral_decoder(image_embeddings, image_pe, sparse_prompt_embeddings,
                             dense_prompt_embeddings, **kwargs):
            if self.current_hsi_feature is not None:
                prompt, _, diag = self.prompter(
                    self.current_hsi_feature, self.domain_idx, image_embeddings,
                    roi_box=self.current_box_for_diag, return_diagnostics=True)
                image_embeddings, fusion = safe_fuse(
                    image_embeddings, prompt, self.prompter,
                    self.post_adapters[self.domain_name], self.domain_name, diag, self.args)
                self.last_diag = {key: float(fusion[key]) for key in
                                  ('alpha_eff', 'raw_ratio', 'bounded_ratio')}
            else:
                self.last_diag = {}
            return original_forward(
                image_embeddings, image_pe, sparse_prompt_embeddings,
                dense_prompt_embeddings, **kwargs)

        self.sam_mask_decoder.forward = spectral_decoder
        self._decoder_hijacked = True
