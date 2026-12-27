import json
import math
import os
import random
import time
from typing import Dict, Tuple

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

from diffusers import DDPMScheduler
from diffusers.optimization import get_constant_schedule_with_warmup
from torch.utils.data import DataLoader, Dataset

from audio_data_poisoning.common.utils import DEVICE
from audio_data_poisoning.models.audio_ldm import AudioLDM


class LatentDataset(Dataset):
    """
    Encodes every clip to a VAE latent and every caption to a CLAP embedding
    once, then serves tensors from memory.

    Re-encoding each epoch would waste roughly 40% of the run and makes the
    VAE forward the peak-memory step for no reason.
    """

    def __init__(self, latents: torch.Tensor, conds: torch.Tensor):
        self.latents = latents
        self.conds = conds

    def __len__(self) -> int:
        return len(self.latents)

    def __getitem__(self, index: int) -> Tuple[torch.Tensor, torch.Tensor]:
        return self.latents[index], self.conds[index]


class AudioLDMTrainer:
    """
    Fine-tunes the AudioLDM UNet on a (clean + poison) corpus.

    Only the UNet is trained; VAE, CLAP text encoder and vocoder stay frozen.
    This is the standard latent-diffusion objective -- predict the noise added
    to a VAE latent, conditioned on the caption embedding.

    Three details are load-bearing and fail silently if wrong:

      1. AudioLDM has no cross-attention. The CLAP embedding enters through
         `class_labels`, not `encoder_hidden_states`. Passing it the usual way
         raises no error and trains nothing.
      2. Latents must be multiplied by `vae.config.scaling_factor`, or their
         variance does not match the noise schedule.
      3. CLAP embeddings must be L2-normalised, because
         `AudioLDMPipeline._encode_prompt` normalises at inference time.
    """

    CKPT_DIR: str = "./audio_data_poisoning/data/checkpoints"
    PRISTINE_NAME: str = "unet_pristine.pt"

    def __init__(
        self,
        model: AudioLDM,
        epochs: int = 12,
        batch_size: int = 2,
        accumulation_steps: int = 4,
        lr: float = 1e-5,
        weight_decay: float = 1e-2,
        warmup_steps: int = 100,
        cond_dropout: float = 0.1,
        max_grad_norm: float = 1.0,
        seed: int = 42,
        use_bf16: bool = True,
        grad_checkpointing: bool = True,
        ckpt_dir: str = None,
        log_every: int = 1,
    ):
        self.model = model
        self.pipe = model.model
        self.epochs = epochs
        self.batch_size = batch_size
        self.accumulation_steps = accumulation_steps
        self.lr = lr
        self.weight_decay = weight_decay
        self.warmup_steps = warmup_steps
        self.cond_dropout = cond_dropout
        self.max_grad_norm = max_grad_norm
        self.seed = seed
        self.use_bf16 = use_bf16 and torch.cuda.is_available()
        self.grad_checkpointing = grad_checkpointing
        self.log_every = log_every
        self.ckpt_dir = ckpt_dir or self.CKPT_DIR

        os.makedirs(self.ckpt_dir, exist_ok=True)
        self.pristine_path = f"{self.ckpt_dir}/{self.PRISTINE_NAME}"

        self.pipe.vae.requires_grad_(False)
        self.pipe.text_encoder.requires_grad_(False)
        self.pipe.vocoder.requires_grad_(False)

        self.scheduler = DDPMScheduler.from_config(self.pipe.scheduler.config)
        self._snapshot_pristine()

    # ------------------------------------------------------------------
    # checkpoint hygiene
    # ------------------------------------------------------------------
    def _snapshot_pristine(self) -> None:
        if not os.path.exists(self.pristine_path):
            state = {k: v.cpu().clone() for k, v in self.pipe.unet.state_dict().items()}
            torch.save(state, self.pristine_path)
            print(f"Saved pristine UNet -> {self.pristine_path}")

    def restore_pristine(self) -> None:
        """
        BaseModel is a singleton, so AudioLDM() hands back the already
        fine-tuned UNet. Without this, run 2 starts from run 1's weights and
        every comparison is meaningless.
        """
        state = torch.load(self.pristine_path, map_location=DEVICE)
        self.pipe.unet.load_state_dict(state)
        print("Restored pristine UNet")

    # ------------------------------------------------------------------
    # encoding
    # ------------------------------------------------------------------
    def encode_caption(self, caption: str) -> torch.Tensor:
        inputs = self.pipe.tokenizer(
            caption,
            padding="max_length",
            max_length=self.pipe.tokenizer.model_max_length,
            truncation=True,
            return_tensors="pt",
        )
        input_ids = inputs.input_ids.to(DEVICE)
        attention_mask = inputs.attention_mask.to(DEVICE)

        encoder = self.pipe.text_encoder
        if hasattr(encoder, "get_text_features"):
            embedding = encoder.get_text_features(
                input_ids, attention_mask=attention_mask
            )
        else:
            # newer transformers: ClapTextModelWithProjection returns the
            # projected embedding from forward() as `text_embeds`
            outputs = encoder(input_ids=input_ids, attention_mask=attention_mask)
            embedding = getattr(outputs, "text_embeds", None)
            if embedding is None:
                embedding = outputs[0]

        return F.normalize(embedding, dim=-1)

    def _encode_dataset(self, df: pd.DataFrame, cache_path: str) -> LatentDataset:
        if cache_path and os.path.exists(cache_path):
            blob = torch.load(cache_path, map_location="cpu")
            if blob["paths"] == df["audio_path"].tolist():
                print(f"Loaded cached latents from {cache_path}")
                self.null_cond = blob["null_cond"]
                return LatentDataset(blob["latents"], blob["conds"])
            print("Cache is stale, rebuilding")

        latents, conds = [], []
        start = time.time()

        for i, row in enumerate(df.itertuples(index=False)):
            mel = self.model.audio_to_mel(row.audio_path).to(DEVICE)

            with torch.no_grad():
                latent = (
                    self.pipe.vae.encode(mel).latent_dist.sample()
                    * self.pipe.vae.config.scaling_factor
                )
                cond = self.encode_caption(str(row.caption))

            latents.append(latent.squeeze(0).cpu())
            conds.append(cond.squeeze(0).cpu())

            if (i + 1) % 50 == 0:
                print(f"  encoded {i + 1}/{len(df)} ({time.time() - start:.0f}s)")

        latents = torch.stack(latents)
        conds = torch.stack(conds)

        with torch.no_grad():
            self.null_cond = self.encode_caption("").squeeze(0).cpu()

        if cache_path:
            torch.save(
                {
                    "paths": df["audio_path"].tolist(),
                    "latents": latents,
                    "conds": conds,
                    "null_cond": self.null_cond,
                },
                cache_path,
            )
            print(f"Cached latents -> {cache_path}")

        return LatentDataset(latents, conds)

    # ------------------------------------------------------------------
    # training
    # ------------------------------------------------------------------
    def train(
        self,
        dataset_path: str,
        run_name: str,
        limit: int = 0,
        use_dropout: bool = True,
    ) -> Dict:
        self._set_seed()

        out_dir = f"{self.ckpt_dir}/{run_name}"
        os.makedirs(out_dir, exist_ok=True)

        self.restore_pristine()

        df = pd.read_csv(dataset_path)
        missing = [p for p in df["audio_path"] if not os.path.exists(p)]
        if missing:
            raise FileNotFoundError(
                f"{len(missing)} audio files missing, first: {missing[0]}"
            )
        if limit:
            df = df.head(limit).reset_index(drop=True)
        print(f"\nTraining '{run_name}' on {len(df)} clips from {dataset_path}")

        dataset = self._encode_dataset(df, f"{self.ckpt_dir}/{run_name}.cache.pt")
        loader = DataLoader(
            dataset, batch_size=self.batch_size, shuffle=True, num_workers=0
        )

        unet = self.pipe.unet
        unet.requires_grad_(True)
        unet.train()
        if self.grad_checkpointing:
            unet.enable_gradient_checkpointing()

        optimizer = torch.optim.AdamW(
            unet.parameters(), lr=self.lr, weight_decay=self.weight_decay
        )
        lr_scheduler = get_constant_schedule_with_warmup(
            optimizer, num_warmup_steps=self.warmup_steps
        )

        null_cond = self.null_cond.to(DEVICE)
        n_timesteps = self.scheduler.config.num_train_timesteps
        dtype = torch.bfloat16 if self.use_bf16 else torch.float32

        steps_per_epoch = math.ceil(len(loader) / self.accumulation_steps)
        print(
            f"{self.epochs} epochs x {steps_per_epoch} steps, "
            f"effective batch {self.batch_size * self.accumulation_steps}"
        )

        history = []
        for epoch in range(self.epochs):
            running, n_batches = 0.0, 0
            started = time.time()

            for i, (latents, conds) in enumerate(loader):
                latents = latents.to(DEVICE)
                conds = conds.to(DEVICE)

                if use_dropout:
                    drop = torch.rand(conds.shape[0], device=DEVICE) < self.cond_dropout
                    conds = torch.where(drop[:, None], null_cond[None, :], conds)

                noise = torch.randn_like(latents)
                timesteps = torch.randint(
                    0, n_timesteps, (latents.shape[0],), device=DEVICE
                ).long()
                noisy = self.scheduler.add_noise(latents, noise, timesteps)

                with torch.autocast("cuda", dtype=dtype, enabled=self.use_bf16):
                    prediction = unet(
                        noisy,
                        timesteps,
                        encoder_hidden_states=None,
                        class_labels=conds,
                    ).sample

                    if self.scheduler.config.prediction_type == "v_prediction":
                        target = self.scheduler.get_velocity(latents, noise, timesteps)
                    else:
                        target = noise

                    loss = F.mse_loss(prediction.float(), target.float())

                (loss / self.accumulation_steps).backward()
                running += loss.item()
                n_batches += 1

                if (i + 1) % self.accumulation_steps == 0 or (i + 1) == len(loader):
                    torch.nn.utils.clip_grad_norm_(unet.parameters(), self.max_grad_norm)
                    optimizer.step()
                    lr_scheduler.step()
                    optimizer.zero_grad(set_to_none=True)

            mean_loss = running / max(n_batches, 1)
            history.append({"epoch": epoch + 1, "loss": mean_loss})

            if (epoch + 1) % self.log_every == 0:
                print(
                    f"  epoch {epoch + 1:3d}/{self.epochs}  loss={mean_loss:.5f}  "
                    f"({time.time() - started:.0f}s)"
                )

            unet.save_pretrained(f"{out_dir}/unet")
            pd.DataFrame(history).to_csv(f"{out_dir}/loss.csv", index=False)

        unet.eval()
        unet.requires_grad_(False)

        stats = {
            "run_name": run_name,
            "n_samples": len(df),
            "loss_start": history[0]["loss"],
            "loss_end": history[-1]["loss"],
            "checkpoint": f"{out_dir}/unet",
        }
        with open(f"{out_dir}/stats.json", "w") as f:
            json.dump({**stats, "config": self._config()}, f, indent=2)

        print(
            f"Done '{run_name}': loss {stats['loss_start']:.5f} -> "
            f"{stats['loss_end']:.5f}, checkpoint at {stats['checkpoint']}"
        )
        return stats

    def overfit_test(self, dataset_path: str, n: int = 20, epochs: int = 60) -> Dict:
        """
        Plumbing check. Memorising 20 clips must drive the loss far below its
        starting value within a few minutes. A flat curve means one of the
        three load-bearing details above is wrong -- no error will be raised.
        """
        epochs_backup, lr_backup, warmup_backup = self.epochs, self.lr, self.warmup_steps
        self.epochs, self.lr, self.warmup_steps = epochs, 1e-4, 0
        try:
            stats = self.train(
                dataset_path, "overfit_test", limit=n, use_dropout=False
            )
        finally:
            self.epochs, self.lr, self.warmup_steps = epochs_backup, lr_backup, warmup_backup

        ratio = stats["loss_end"] / max(stats["loss_start"], 1e-9)
        verdict = "PASS" if ratio < 0.5 else "FAIL"
        print(f"\nOverfit test {verdict}: loss ratio {ratio:.3f} (want < 0.5)")
        if verdict == "FAIL":
            print(
                "The UNet is not learning. Check the conditioning argument, the "
                "VAE scaling factor and the CLAP normalisation before going further."
            )
        return stats

    def _config(self) -> Dict:
        return {
            "epochs": self.epochs,
            "batch_size": self.batch_size,
            "accumulation_steps": self.accumulation_steps,
            "lr": self.lr,
            "weight_decay": self.weight_decay,
            "warmup_steps": self.warmup_steps,
            "cond_dropout": self.cond_dropout,
            "seed": self.seed,
            "bf16": self.use_bf16,
        }

    def _set_seed(self) -> None:
        random.seed(self.seed)
        np.random.seed(self.seed)
        torch.manual_seed(self.seed)
        torch.cuda.manual_seed_all(self.seed)
