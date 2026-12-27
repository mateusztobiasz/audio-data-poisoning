import pandas as pd

from audio_data_poisoning.common.audio_loader import AudioLoader
from audio_data_poisoning.common.dataset_validator import DatasetValidator
from audio_data_poisoning.common.utils import create_dataset


class CleanSampler:
    YT_AUDIOS_DIR: str = "./audio_data_poisoning/data/yt_audios"
    DATASET_DIR: str = "./audio_data_poisoning/data"

    def __init__(self, clean_path: str, seed: int = 42):
        self.clean_path = clean_path
        self.seed = seed
        self.clean = self._load(self.clean_path)

    def _load(self, path: str) -> pd.DataFrame:
        df = pd.read_csv(path)[["caption", "youtube_id", "start_time"]]
        return df

    def sample(self, n_clean: int) -> str:
        if n_clean < len(self.clean):
            sampled_clean = self.clean.sample(n=n_clean, random_state=self.seed).reset_index(drop=True)
        else:
            raise ValueError(f"Requested number of clean samples ({n_clean}) exceeds available clean samples ({len(self.clean)}).")
        samples = [
            (
                f"{self.YT_AUDIOS_DIR}/{sample[0].replace(' ', '_')}.wav",
                sample[0],
                sample[1],
                sample[2],
            ) for sample in sampled_clean.itertuples(index=False)
        ]

        sample_path =  f"{self.DATASET_DIR}/sampled_clean_{n_clean}.csv"
        create_dataset(
            samples,
            sample_path,
            additonal_columns=["caption", "youtube_id", "start_time"],
        )

        return sample_path

    def download_and_validate(self, sample_path: str, threads_number: int = 5) -> int:
        downloader = AudioLoader(dataset_path=sample_path, threads_number=threads_number)
        downloader.download_audios_parallel()

        validator = DatasetValidator(dataset_path=sample_path)
        return validator.validate()

        