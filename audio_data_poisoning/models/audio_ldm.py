import librosa
import numpy as np
import torch

from diffusers import AudioLDMPipeline

from audio_data_poisoning.models.base_model import BaseModel


class AudioLDM(BaseModel):
    SR: int = 16000
    N_FFT: int = 1024
    HOP_LENGTH: int = 160
    N_MELS: int = 64
    FMIN: int = 0
    FMAX: int = 8000
    AUDIO_LENGTH: float = 10.0
    VAE_SCALE: int = 4            # frame count must be divisible by this
    CLIP_VAL: float = 1e-5        # log floor -> min mel value of log(1e-5) = -11.51

    def __init__(
        self,
        model_type: str = "cvssp/audioldm-s-full-v2",
        torch_dtype: torch.dtype = torch.float32,
    ):
        super().__init__(
            model=AudioLDMPipeline,
            model_type=model_type,
            torch_dtype=torch_dtype,
        )
        self.model.vae.requires_grad_(False)
        self.model.vocoder.requires_grad_(False)

    def encode(self, mel: torch.Tensor) -> torch.Tensor:
        return self.model.vae.encode(mel.to(self.model.device)).latent_dist.mean

    def get_features(self, audio_path: str, *args, **kwargs) -> torch.Tensor:
        with torch.no_grad():
            return self.encode(self.audio_to_mel(audio_path))

    def audio_to_mel(self, audio_path: str, duration: float = None) -> torch.Tensor:
        duration = duration or self.AUDIO_LENGTH
        audio, _ = librosa.load(audio_path, sr=self.SR)

        n_samples = int(self.SR * duration)
        if len(audio) < n_samples:
            audio = np.pad(audio, (0, n_samples - len(audio)))
        else:
            audio = audio[:n_samples]

        mel = librosa.feature.melspectrogram(
            y=audio,
            sr=self.SR,
            n_fft=self.N_FFT,
            hop_length=self.HOP_LENGTH,
            n_mels=self.N_MELS,
            fmin=self.FMIN,
            fmax=self.FMAX,
            power=1.0,                      
        )

        log_mel = np.log(np.clip(mel, self.CLIP_VAL, None))  
        log_mel = log_mel.T                                   

        n_frames = int(self.SR * duration / self.HOP_LENGTH) 
        n_frames -= n_frames % self.VAE_SCALE
        log_mel = log_mel[:n_frames]

        return torch.tensor(log_mel, dtype=torch.float32)[None, None]

    def mel_to_audio(self, mel: torch.Tensor) -> torch.Tensor:
        mel = mel.to(self.model.device).float()

        while mel.dim() > 3:
            mel = mel.squeeze(0)             
        if mel.dim() == 2:
            mel = mel[None]

        with torch.no_grad():
            wav = self.model.vocoder(mel)     

        return wav.squeeze()