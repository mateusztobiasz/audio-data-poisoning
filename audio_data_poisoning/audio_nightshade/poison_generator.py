import os

import pandas as pd
import torch
import torch.nn.functional as F

from audio_data_poisoning.common.utils import save_audio
from audio_data_poisoning.models.base_model import BaseModel


class PoisonGenerator:
    OUTPUT_DIR: str = "./audio_data_poisoning/data/poison_samples"
    DATASET_DIR: str = "./audio_data_poisoning/data"

    def __init__(
        self,
        model: BaseModel,
        p: float = 0.5,        
        steps: int = 500,
        lr: float = 0.05,
        log_every: int = 100,
    ):
        self.model = model
        self.p = p
        self.steps = steps
        self.lr = lr
        self.log_every = log_every
        os.makedirs(self.OUTPUT_DIR, exist_ok=True)

    def poison_dataset(
        self,
        source_dataset: pd.DataFrame,
        target_dataset: pd.DataFrame,
        save: bool = True,
    ) -> pd.DataFrame:
        if len(source_dataset) != len(target_dataset):
            raise ValueError(
                f"source/anchor count mismatch: "
                f"{len(source_dataset)} vs {len(target_dataset)}"
            )

        poison_pairs = []
        total = len(source_dataset)

        for i, ((_, source_row), (_, target_row)) in enumerate(
            zip(source_dataset.iterrows(), target_dataset.iterrows())
        ):
            print(f"\n[{i + 1}/{total}] {source_row['caption'][:60]}")

            poisoned_mel, stats = self._poison_audio(
                source_row["audio_path"], target_row["audio_path"]
            )

            poison_path = f"{self.OUTPUT_DIR}/poison_{i}.wav"
            if save:
                wav = self.model.mel_to_audio(poisoned_mel)
                save_audio(wav, poison_path, sr=self.model.SR)

            poison_pairs.append(
                {
                    "audio_path": poison_path,
                    "caption": source_row["caption"],
                    "loss_start": round(stats["loss_start"], 4),
                    "loss_end": round(stats["loss_end"], 4),
                }
            )

        df = pd.DataFrame(poison_pairs)
        df.to_csv(f"{self.DATASET_DIR}/final_samples.csv", index=False)
        return df

    def _poison_audio(self, source_path: str, target_path: str):
        source_mel = self.model.audio_to_mel(source_path).to(self.model.model.device)
        target_mel = self.model.audio_to_mel(target_path).to(self.model.model.device)

        if source_mel.shape != target_mel.shape:
            raise ValueError(
                f"mel shape mismatch: {tuple(source_mel.shape)} vs {tuple(target_mel.shape)}"
            )

        with torch.no_grad():
            target_latent = self.model.encode(target_mel)        
            loss_start = F.mse_loss(self.model.encode(source_mel), target_latent).item()

        delta = torch.zeros_like(source_mel, requires_grad=True)
        optimizer = torch.optim.Adam([delta], lr=self.lr)

        for step in range(self.steps):
            optimizer.zero_grad()

            poisoned_latent = self.model.encode(source_mel + delta) 
            loss = F.mse_loss(poisoned_latent, target_latent)

            loss.backward()
            optimizer.step()

            with torch.no_grad():
                delta.clamp_(-self.p, self.p)

            if step % self.log_every == 0:
                print(
                    f"  step {step:4d}: loss={loss.item():.4f}  "
                    f"|d|_inf={delta.abs().max().item():.3f}  "
                    f"|d|_2={delta.norm().item():.1f}"
                )

        with torch.no_grad():
            poisoned_mel = (source_mel + delta).detach()
            loss_end = F.mse_loss(self.model.encode(poisoned_mel), target_latent).item()

        print(
            f"  loss {loss_start:.4f} -> {loss_end:.4f}  "
            f"({loss_start / max(loss_end, 1e-9):.1f}x closer to the anchor)"
        )
        return poisoned_mel, {"loss_start": loss_start, "loss_end": loss_end}