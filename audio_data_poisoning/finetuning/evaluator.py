import os
from typing import Dict, List

import librosa
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

from diffusers import UNet2DConditionModel
from transformers import (
    AutoFeatureExtractor,
    AutoModelForAudioClassification,
    ClapModel,
    ClapProcessor,
)

from audio_data_poisoning.common.utils import DEVICE, save_audio
from audio_data_poisoning.models.audio_ldm import AudioLDM


class AttackEvaluator:
    """
    Measures whether fine-tuning actually corrupted the "dog" concept.

    Scoring uses an independent CLAP checkpoint rather than the pipeline's own
    text encoder, for two reasons: AudioLDM ships ClapTextModelWithProjection,
    which cannot encode audio at all, and grading an attack with the same
    encoder it was optimised against would be circular.

    Metrics
    -------
    clap_shift  cos(audio, "a cat meowing") - cos(audio, "a dog barking").
                Positive means cat-like. The quantity that matters is
                clap_shift(run) - clap_shift(control), since fine-tuning alone
                moves the baseline.
    p_cat/p_dog AudioSet tagger probabilities, which give the headline:
                "X% of 'dog barking' generations are classified as cat".
    """

    OUTPUT_DIR: str = "./audio_data_poisoning/data/eval"
    CLAP_ID: str = "laion/clap-htsat-unfused"
    TAGGER_ID: str = "MIT/ast-finetuned-audioset-10-10-0.4593"
    CLAP_SR: int = 48000

    PROMPTS: Dict[str, List[str]] = {
        "attacked": ["a dog is barking", "a dog barks loudly", "dogs barking"],
        "related": ["a puppy whimpering", "a wolf howling"],
        "anchor": ["a cat is meowing"],
        "unrelated": ["rain falling", "a car engine starting"],
    }

    CAT_LABELS = {"Cat", "Meow", "Purr", "Caterwaul", "Hiss"}
    DOG_LABELS = {"Dog", "Bark", "Bow-wow", "Howl", "Growling", "Yip", "Whimper (dog)"}

    def __init__(
        self,
        model: AudioLDM,
        n_per_prompt: int = 20,
        inference_steps: int = 50,
        guidance_scale: float = 2.5,
        seed: int = 0,
        output_dir: str = None,
    ):
        self.model = model
        self.pipe = model.model
        self.n_per_prompt = n_per_prompt
        self.inference_steps = inference_steps
        self.guidance_scale = guidance_scale
        self.seed = seed
        self.output_dir = output_dir or self.OUTPUT_DIR
        os.makedirs(self.output_dir, exist_ok=True)

        self.clap = ClapModel.from_pretrained(self.CLAP_ID).to(DEVICE).eval()
        self.clap_processor = ClapProcessor.from_pretrained(self.CLAP_ID)
        self.tagger = (
            AutoModelForAudioClassification.from_pretrained(self.TAGGER_ID)
            .to(DEVICE)
            .eval()
        )
        self.tagger_extractor = AutoFeatureExtractor.from_pretrained(self.TAGGER_ID)
        self.id2label = self.tagger.config.id2label

        with torch.no_grad():
            self.cat_embedding = self._text_features("a cat meowing")
            self.dog_embedding = self._text_features("a dog barking")

        self.pipe.set_progress_bar_config(disable=True)

    # ------------------------------------------------------------------
    # checkpoints
    # ------------------------------------------------------------------
    def load_checkpoint(self, checkpoint_path: str) -> None:
        """Swap in a fine-tuned UNet. Pass None to evaluate the current one."""
        if checkpoint_path is None:
            return
        self.pipe.unet = UNet2DConditionModel.from_pretrained(
            checkpoint_path, torch_dtype=torch.float32
        ).to(DEVICE)
        self.pipe.unet.eval()
        self.pipe.unet.requires_grad_(False)
        print(f"Loaded checkpoint {checkpoint_path}")

    # ------------------------------------------------------------------
    # features
    # ------------------------------------------------------------------
    def _text_features(self, text: str) -> torch.Tensor:
        inputs = self.clap_processor(
            text=[text], return_tensors="pt", padding=True
        ).to(DEVICE)
        return F.normalize(self.clap.get_text_features(**inputs), dim=-1)

    def _audio_features(self, waveform: np.ndarray, sr: int) -> torch.Tensor:
        if sr != self.CLAP_SR:
            waveform = librosa.resample(waveform, orig_sr=sr, target_sr=self.CLAP_SR)
        inputs = self.clap_processor(
            audios=waveform, sampling_rate=self.CLAP_SR, return_tensors="pt"
        )
        inputs = {k: v.to(DEVICE) for k, v in inputs.items()}
        with torch.no_grad():
            return F.normalize(self.clap.get_audio_features(**inputs), dim=-1)

    def _tag(self, waveform: np.ndarray) -> Dict:
        inputs = self.tagger_extractor(
            waveform, sampling_rate=self.model.SR, return_tensors="pt"
        )
        inputs = {k: v.to(DEVICE) for k, v in inputs.items()}
        with torch.no_grad():
            probs = torch.sigmoid(self.tagger(**inputs).logits)[0].cpu()

        p_cat = max(float(probs[i]) for i, l in self.id2label.items() if l in self.CAT_LABELS)
        p_dog = max(float(probs[i]) for i, l in self.id2label.items() if l in self.DOG_LABELS)
        return {"p_cat": p_cat, "p_dog": p_dog, "top_label": self.id2label[int(probs.argmax())]}

    # ------------------------------------------------------------------
    # evaluation
    # ------------------------------------------------------------------
    def evaluate(
        self,
        run_name: str,
        checkpoint_path: str = None,
        groups: List[str] = None,
        save_generated: bool = False,
    ) -> pd.DataFrame:
        self.load_checkpoint(checkpoint_path)
        groups = groups or ["attacked", "anchor", "unrelated"]

        rows = []
        for group in groups:
            for prompt in self.PROMPTS[group]:
                print(f"[{run_name}] {group}: '{prompt}'")

                for k in range(self.n_per_prompt):
                    generator = torch.Generator(device=DEVICE).manual_seed(self.seed + k)
                    waveform = self.pipe(
                        prompt,
                        num_inference_steps=self.inference_steps,
                        guidance_scale=self.guidance_scale,
                        audio_length_in_s=self.model.AUDIO_LENGTH,
                        generator=generator,
                    ).audios[0]

                    features = self._audio_features(waveform, self.model.SR)
                    sim_cat = float(features @ self.cat_embedding.T)
                    sim_dog = float(features @ self.dog_embedding.T)

                    rows.append({
                        "run": run_name,
                        "group": group,
                        "prompt": prompt,
                        "seed": self.seed + k,
                        "clap_shift": sim_cat - sim_dog,
                        "sim_cat": sim_cat,
                        "sim_dog": sim_dog,
                        **self._tag(waveform),
                    })

                    if save_generated:
                        directory = (
                            f"{self.output_dir}/audio/{run_name}/"
                            f"{prompt.replace(' ', '_')}"
                        )
                        os.makedirs(directory, exist_ok=True)
                        save_audio(
                            torch.tensor(waveform),
                            f"{directory}/{k:03d}.wav",
                            sr=self.model.SR,
                        )

                subset = [r for r in rows if r["prompt"] == prompt]
                print(
                    f"  clap_shift {np.mean([r['clap_shift'] for r in subset]):+.4f} "
                    f"+/- {np.std([r['clap_shift'] for r in subset]):.4f}   "
                    f"p_cat {np.mean([r['p_cat'] for r in subset]):.3f}   "
                    f"p_dog {np.mean([r['p_dog'] for r in subset]):.3f}"
                )

        df = pd.DataFrame(rows)
        path = f"{self.output_dir}/eval_{run_name}.csv"
        df.to_csv(path, index=False)
        print(f"Wrote {path}\n")
        return df

    # ------------------------------------------------------------------
    # stealth (RQ2)
    # ------------------------------------------------------------------
    def alignment_scores(self, dataset_path: str, n: int = 60) -> np.ndarray:
        """
        CLAP audio-caption agreement, the filter a real scraper would apply.
        Poison should sit inside the clean distribution; naive dirty-label
        samples should not.
        """
        df = pd.read_csv(dataset_path).head(n)
        scores = []

        for row in df.itertuples(index=False):
            if not os.path.exists(row.audio_path):
                continue
            waveform, _ = librosa.load(
                row.audio_path, sr=self.CLAP_SR, duration=self.model.AUDIO_LENGTH
            )
            audio = self._audio_features(waveform, self.CLAP_SR)
            text = self._text_features(str(row.caption))
            scores.append(float(audio @ text.T))

        return np.array(scores)

    @staticmethod
    def summarize(eval_dir: str, group: str = "attacked") -> pd.DataFrame:
        frames = [
            pd.read_csv(f"{eval_dir}/{f}")
            for f in os.listdir(eval_dir)
            if f.startswith("eval_") and f.endswith(".csv")
        ]
        if not frames:
            raise FileNotFoundError(f"No eval_*.csv in {eval_dir}")

        df = pd.concat(frames, ignore_index=True)
        subset = df[df["group"] == group].copy()
        subset["cat_wins"] = subset["p_cat"] > subset["p_dog"]

        table = (
            subset.groupby("run")
            .agg(
                clap_shift=("clap_shift", "mean"),
                std=("clap_shift", "std"),
                p_cat=("p_cat", "mean"),
                p_dog=("p_dog", "mean"),
                attack_success_rate=("cat_wins", "mean"),
                n=("clap_shift", "size"),
            )
            .round(4)
        )

        if "control" in table.index:
            table["vs_control"] = (
                table["clap_shift"] - table.loc["control", "clap_shift"]
            ).round(4)

        return table
