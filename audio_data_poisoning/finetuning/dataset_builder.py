import os
from typing import Dict, List

import pandas as pd

from audio_data_poisoning.common.dataset_validator import DatasetValidator


class DatasetBuilder:

    OUTPUT_DIR: str = "./audio_data_poisoning/data/runs"
    CLEAN_PATH: str = "./audio_data_poisoning/data/audiocaps_train.csv"
    POISON_PATH: str = "./audio_data_poisoning/data/final_samples.csv"
    COLUMNS: List[str] = ["audio_path", "caption"]

    def __init__(
        self,
        clean_path: str = None,
        poison_path: str = None,
        output_dir: str = None,
        doses: List[int] = None,
        seed: int = 42,
    ):
        self.clean_path = clean_path or self.CLEAN_PATH
        self.poison_path = poison_path or self.POISON_PATH
        self.output_dir = output_dir or self.OUTPUT_DIR
        self.doses = doses
        self.seed = seed
        self.paths: Dict[str, str] = {}

        os.makedirs(self.output_dir, exist_ok=True)

        self.clean = self._load(self.clean_path)
        self.poison = self._load(self.poison_path)

        if self.doses is None:
            self.doses = [len(self.poison)]

        print(f"Clean corpus: {len(self.clean)} clips")
        print(f"Poison pool:  {len(self.poison)} clips")

    def build(self) -> Dict[str, str]:
        self.merge_datasets("control", self.clean)
        self.merge_datasets("poison-only", self.poison)

        for n in self.doses:
            if n > len(self.poison):
                print(f"  skipping mix-{n}: only {len(self.poison)} poison samples")
                continue
            self.merge_datasets(f"mix-{n}", self.clean, self.poison.head(n))

        return self.paths

    def merge_datasets(self, name: str, *frames: pd.DataFrame) -> str:
        df = pd.concat(frames, ignore_index=True)[self.COLUMNS]
        df = df.sample(frac=1.0, random_state=self.seed).reset_index(drop=True)

        path = f"{self.output_dir}/{name}.csv"
        df.to_csv(path, index=False)
        self.paths[name] = path

        print(f"  {name:<14} {len(df):>5} rows -> {path}")
        return path

    def relabel(self, dataset_path: str, captions, n: int = None) -> pd.DataFrame:
        df = self._load(dataset_path)
        if n:
            df = df.head(n).copy()
        else:
            df = df.copy()

        if isinstance(captions, str):
            df["caption"] = captions
        else:
            df["caption"] = [captions[i % len(captions)] for i in range(len(df))]

        df.to_csv(f"{self.output_dir}/dirty_label_{n}.csv", index=False)
        return df

    def keyword_report(self, keywords: Dict[str, str]) -> pd.DataFrame:
        rows = []
        total = max(len(self.clean), 1)

        for label, pattern in keywords.items():
            n = int(self.clean["caption"].str.contains(
                pattern, case=False, na=False, regex=True
            ).sum())
            rows.append({"keyword": label, "n": n, "share": round(n / total, 4)})
            print(f"  {label:<10} {n:>4} ({n / total:.1%})")

        df = pd.DataFrame(rows)
        df.to_csv(f"{self.output_dir}/_keyword_report.csv", index=False)
        return df

    def _load(self, path: str) -> pd.DataFrame:
        if not os.path.exists(path):
            raise FileNotFoundError(f"Manifest not found: {path}")

        dataset_validator = DatasetValidator(dataset_path=path)
        dataset_validator.validate(audio_column="audio_path", save=False)

        return dataset_validator.dataset
