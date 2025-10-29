import sounddevice as sd
import numpy as np
import torch
from silero_vad import load_silero_vad, VADIterator

# 16 kHz, mono audio
SAMPLE_RATE = 16000
CHUNK_SIZE = 512  # Silero VAD requires exactly 512 samples for 16kHz (~32ms)


def main():
    # Load Silero VAD model
    model = load_silero_vad()
    vad_iterator = VADIterator(model)

    def callback(indata, frames, time, status):
        if status:
            print(status)
        audio_chunk = indata[:, 0]
        # Convert to torch tensor
        audio_tensor = torch.from_numpy(audio_chunk).float()
        
        # Run through Silero VAD
        speech_dict = vad_iterator(audio_tensor, return_seconds=True)
        
        if speech_dict:
            print("Speech detected:", speech_dict)
        else:
            print(".", end="", flush=True)

    with sd.InputStream(channels=1, samplerate=SAMPLE_RATE, blocksize=CHUNK_SIZE, callback=callback):
        print("Listening... press Ctrl+C to stop.")
        try:
            while True:
                pass
        except KeyboardInterrupt:
            print("\nStopped listening.")


if __name__ == "__main__":
    main()
