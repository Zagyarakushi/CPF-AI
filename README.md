# CPF-AI
An end-to-end AI-powered computational photography framework for low-light restoration, denoising, image enhancement, super-resolution and learned downsampling.

## Repository structure
```text
computational-photography/
│
├── backend/                     # Model inference API and backend service
│   └── Dockerfile
│
├── frontend/                    # User interface
│   └── Dockerfile
│
├── models/                      # Neural network architectures
│   ├── denoising/
│   ├── enhancement/
│   ├── learned_downsampling/
│   ├── low_light/
│   └── super_resolution/
│
├── training/                    # Model training and evaluation pipelines
│   ├── denoising/
│   ├── enhancement/
│   ├── learned_downsampling/
│   ├── low_light/
│   └── super_resolution/
│
├── configs/                     # Model and training configurations
│   ├── denoising.yml
│   ├── enhancement.yml
│   ├── learned_downsampling.yml
│   ├── low_light.yml
│   └── super_resolution.yml
│
├── monitoring/                  # Observability configuration
│   ├── prometheus/
│   └── grafana/
│
├── tests/                       # Automated tests
│
├── .github/
│   └── workflows/               # CI/CD pipelines
│       ├── ci.yml
│       └── cd.yml
│
├── docker-compose.yml           # Multi-container deployment
├── README.md
├── LICENSE
└── .gitignore
```

### Directory Overview

**`backend/`**  
Contains the inference API responsible for loading trained models and processing user requests.

**`frontend/`**  
Contains the user interface for interacting with the computational photography pipeline.

**`models/`**  
Contains the neural network architecture implementations for each image enhancement task:
- low-light restoration
- denoising
- image enhancement
- super-resolution
- learned downsampling

**`training/`**  
Contains training and evaluation pipelines used to train, validate, and benchmark each model.

**`configs/`**  
Contains configuration files defining model parameters, training hyperparameters, and experiment settings.

**`monitoring/`**  
Contains monitoring configuration using Prometheus and Grafana to track application and infrastructure metrics.

**`tests/`**  
Contains automated tests for validating the API, models, and training components.

**`.github/workflows/`**  
Contains CI/CD workflows for automated testing, building, and deployment.

**`docker-compose.yml`**  
Defines the containerised services required to run the complete application stack.
