# AutoTuning.AI — Hyperparameter Optimization & Fine-Tuning Suite

[![Build Status](https://img.shields.io/badge/build-passing-brightgreen.svg)]()
[![Security Audit](https://img.shields.io/badge/security-audited-blue.svg)]()
[![License](https://img.shields.io/badge/license-private-lightgrey.svg)]()

## Overview
AutoTuning.AI is a high-throughput deep learning optimization workbench engineered in Python. It automates hyperparameter search, learning rate scheduling, transfer learning adaptation, and architecture evaluation across neural network models.

## Features
- **Bayesian & Heuristic Hyperparameter Search:** Implements Optuna and Ray Tune search spaces for optimal parameter discovery.
- **Automated Fine-Tuning Pipeline:** End-to-end data preprocessing, training loop execution, and early stopping.
- **Loss & Metric Telemetry:** Real-time tracking of validation loss, accuracy, and gradient statistics.
- **Automated Checkpointing:** Serializes and preserves best-performing model weights (.pth).

## Architecture
```mermaid
flowchart LR
    Data["Raw Datasets"] --> Preprocess["Preprocessing Pipeline"]
    Preprocess --> Optimizer["Hyperparameter Tuning Loop"]
    Optimizer --> Worker["PyTorch Training Worker"]
    Worker --> Eval["Validation Evaluator"]
    Eval --> Checkpoint[("Checkpoint Storage (.pth)")]
```

## User Flow
```mermaid
sequenceDiagram
    autonumber
    actor Engineer as ML Engineer
    participant Script as Main Runner (main.py)
    participant Tuner as Bayesian Optimizer
    participant Worker as Training Worker
    participant Store as Checkpoint Store

    Engineer->>Script: Execute python main.py --config config.yaml
    Script->>Tuner: Initialize search space
    loop Optimization Trials
        Tuner->>Worker: Dispatch trial (lr, batch_size, optimizer)
        Worker->>Worker: Run training epoch
        Worker-->>Tuner: Report validation accuracy
        Tuner->>Store: Save checkpoint if best metric
    end
    Tuner-->>Engineer: Output optimal hyperparameter set
```

## Technology Stack
| Layer | Technology | Purpose |
|---|---|---|
| Core Language | Python 3.10+ | Primary script execution |
| Deep Learning | PyTorch, torchvision | Model architecture definition and training |
| Optimization | Optuna, Scikit-learn, NumPy | Search space sampling and evaluation |
| Telemetry | TensorBoard, Matplotlib | Metric visualization |

## Infrastructure
- **Execution Environment:** Local GPU workstation or cloud compute node (AWS EC2 / GCP Compute Engine).
- **Hardware Acceleration:** NVIDIA CUDA Toolkit support.

## Project Structure
```text
Ai/
├── AutoTuning.AI-main/
│   ├── Autotune/        # Core tuning algorithms and data loaders
│   ├── config/          # Search space YAML configuration files
│   ├── models/          # Neural network architectures
│   └── main.py          # Primary entrypoint script
├── .gitignore           # Git ignore definitions
├── .env.example         # Environment template
└── README.md            # Technical documentation
```

## Prerequisites
- Python >= 3.10
- NVIDIA CUDA Toolkit (recommended for GPU acceleration)
- pip >= 22.0

## Environment Variables
Copy `.env.example` to `.env` and configure placeholders:
```env
CUDA_VISIBLE_DEVICES=0
CHECKPOINT_DIR=./checkpoints
DATASET_PATH=./data
```

## Local Development Setup
1. Clone the repository:
   ```bash
   git clone https://github.com/Bhanutejanallamothu/Ai.git
   cd Ai/AutoTuning.AI-main
   ```
2. Create and activate a virtual environment:
   ```bash
   python -m venv venv
   source venv/bin/activate  # On Windows: venv\Scripts\activate
   ```
3. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```
4. Run tuning pipeline:
   ```bash
   python main.py
   ```

## Docker Setup
*Not detected in repository. Can be containerized with nvidia-docker.*

## Database Setup
*Not applicable. Training states and checkpoints are persisted to disk filesystem.*

## API Documentation
*CLI-driven pipeline execution. Subcommands include `--train`, `--evaluate`, and `--tune`.*

## Deployment
Deployable on AWS EC2 GPU instances (g4dn / p3) or GCP Vertex AI custom training containers.

## Security
- Dataset paths validated to prevent directory traversal attacks.
- Weights loaded using safe serialization flags (`weights_only=True`).

## Testing
Run tests:
```bash
pytest tests/
```

## Troubleshooting
- **CUDA Out of Memory:** Reduce batch size in configuration YAML.

## Future Improvements
- Web dashboard with real-time loss graph streaming.
- Multi-GPU distributed training using PyTorch DistributedDataParallel (DDP).

## License
All rights reserved by repository owner.
