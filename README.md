# Stremro

Real-time speech detection using Silero VAD (Voice Activity Detection) for streaming audio input.

## Features

- Real-time speech detection from microphone input
- Uses Silero VAD model for accurate voice activity detection
- Low-latency streaming with 512-sample chunks (~32ms at 16kHz)
- Prints speech detection events in real-time

## Requirements

- Python 3.12+
- A modern CPU with AVX, AVX2, AVX-512 or AMX instruction sets
- 1GB+ RAM
- Microphone/audio input device

## Installation

This project uses [uv](https://github.com/astral-sh/uv) for dependency management.

1. Install dependencies:
   ```bash
   uv sync
   ```

2. The project will automatically create a virtual environment and install all required dependencies.

## Usage

Run the application:

```bash
uv run python main.py
```

The program will:
- Start listening to your microphone
- Print "." when no speech is detected
- Print "Speech detected:" with details when speech is detected
- Press `Ctrl+C` to stop

## How It Works

1. **Audio Input**: Captures audio from the default microphone at 16kHz, mono
2. **Chunk Processing**: Processes audio in 512-sample chunks (~32ms)
3. **VAD Analysis**: Each chunk is analyzed by the Silero VAD model
4. **Real-time Output**: Displays speech detection results in real-time

## Dependencies

- `sounddevice`: Audio I/O for microphone input
- `numpy`: Numerical operations
- `torch`: PyTorch for model inference
- `torchaudio`: Required by Silero VAD
- `silero-vad`: Pre-trained VAD model

## Configuration

You can adjust the following constants in `main.py`:

- `SAMPLE_RATE`: Audio sample rate (default: 16000 Hz)
- `CHUNK_SIZE`: Number of samples per chunk (default: 512, required by Silero VAD for 16kHz)

## License

See the project license file for details.

