# NVIDIA Platform Overview

A structured guide to NVIDIA's AI ecosystem, organized by hardware, software lifecycle, and key concepts.

Table of Contents

- [1. Hardware](#1-hardware)
  - [1.1 GPU Architectures (Generations)](#11-gpu-architectures-generations)
  - [1.2 Data Center / AI GPUs](#12-data-center-ai-gpus)
  - [1.3 Workstation / RTX "PRO" GPUs](#13-workstation-rtx-pro-gpus)
  - [1.4 System Blueprints](#14-system-blueprints)
- [2. Software](#2-software)
  - [2.1 Design-Time & Build-Time Tools](#21-design-time--build-time-tools)
  - [2.2 Runtime Tools & Infrastructure](#22-runtime-tools--infrastructure)
  - [2.3 Platform & Development Infrastructure](#23-platform--development-infrastructure)
- [3. Processes & Concepts](#3-processes--concepts)
  - [3.1 Enterprise AI Factory](#31-enterprise-ai-factory)
  - [3.2 Digital Twins](#32-digital-twins)
  - [3.3 World Foundation Models](#33-world-foundation-models)

---

## 1. Hardware

### GPU Architectures (Generations)

Core GPU microarchitecture families—think "Zen 4 / Zen 5" for CPUs:

- **Ampere**: Older generation (A100/A40)
- **Hopper**: Current generation (H100/H200)
- **Blackwell**: Latest generation (B200, GB200, RTX 6000/RTX PRO 6000 Blackwell)

### Data Center / AI GPUs

Server-grade hardware for AI factories and large-scale deployments:

- **HGX B200**: Server board with multiple Blackwell B200 GPUs plus NVLink; used in DGX/AI factory nodes
- **HGX H100/H200**: Equivalent HGX carrier boards for Hopper GPUs
- **GB200, GB200 NVL72**: Blackwell-based superchips/systems for extreme AI training/inference

*Note: HGX is the "server module" that OEMs integrate into racks.*

### Workstation / RTX "PRO" GPUs

For workstations, smaller servers, and high-end desktops:

- **RTX 6000 Ada**: High-end Ada workstation GPU (older gen)
- **RTX 6000 / RTX PRO 6000 Blackwell (Server Edition)**: Blackwell-generation RTX for certified workstations or smaller AI servers

### System Blueprints

- **DGX / DGX Cloud / AI Factory blueprints**: Complete hardware + reference designs + managed cloud clusters for training and serving large models at scale

- **DGX (Deep GPU Xceleration)**: NVIDIA’s line of integrated AI supercomputers (servers and workstations) built specifically for large-scale deep learning and AI workloads, bundling multiple high-end GPUs, CPUs, networking, and optimized software as a single platform.
  - Turnkey NVIDIA hardware + software appliances: multiple high-end GPUs, CPUs, NVLink/NVSwitch, storage, plus DGX OS, Base Command, and NVIDIA AI Enterprise.
  - You buy/rack them (on‑prem or colo) and manage them—or use partners to manage the environment—running your own training/inference workloads.
  - **Problem**: Short-circuits the design and ops burden of building high-end AI clusters; provides known-good, high-performance infrastructure patterns.
  - **Rough equivalents**: Cloud TPU / TPU Pods, custom A100/H100 clusters on hyperscalers, on-prem reference designs from Dell/HPE/Supermicro.

- **DGX Cloud**: A fully managed AI supercomputing service that gives you DGX-class clusters as a cloud service, operated by NVIDIA and cloud partners.
  - Providers like Equinix and AMAX offer fully managed private clouds built from your owned DGX systems (they rack, operate, and support the hardware for you).

- **AI Factory**: 
  - An AI factory is a specialized AI data center whose “product” is intelligence (tokens), not generic compute.
  - **Core idea**: It’s end-to-end infrastructure that turns **raw data → trained/fine-tuned models → high-volume inference** in a continuous pipeline.
  - Unlike a generic data center, it’s tightly optimized for **GPU-accelerated AI workloads**, with design goals like token throughput, energy efficiency, and fast iteration on models/agents.
  - NVIDIA’s **Enterprise AI Factory** is a full-stack blueprint: GPUs (e.g., DGX/GB200), high-speed networking, storage, cooling, plus AI Enterprise software (NeMo, NIM, Triton, Omniverse, Cosmos) to implement that pipeline on-prem or in colo/cloud.
  - **In NVIDIA’s language**: it’s essentially the next-gen AI data center where “data becomes tokens” for training, RAG, and agentic workloads across the enterprise.
  - **DGX** is the building block, **Enterprise AI Factory** is the whole data center blueprint that uses those blocks.

- **Difference between **NVIDIA AI Enterprise** and **Enterprise AI Factory****:
  - **NVIDIA AI Enterprise** is the AI platform: a cloud‑native software stack (drivers, CUDA libs, Triton, NIM, NeMo, etc.) that you can run on any supported infra (on‑prem, cloud, edge) to build and deploy AI apps.
  - **Enterprise AI Factory** is a data center blueprint that specifies how to combine hardware (DGX/GB200, networking, storage) plus that software stack (AI Enterprise) into a full AI data center that turns data → models → inference at scale.

So: **AI Enterprise** ≈ the software platform layer; **Enterprise AI Factory** ≈ the whole AI data center architecture that uses that platform.

---

## 2. Software

### 2.1 Design-Time & Build-Time Tools

Tools for developing, training, and fine-tuning models and agents:

#### **NeMo Framework**
- **What**: Framework or a suite of tools for building, fine-tuning, and operating LLMs, multimodal models, and AI agents
- **Problem**: Makes enterprise-grade model customization and agent lifecycle (data → training → eval → deployment) reproducible and GPU-optimized
- **Lifecycle phase**: Design-time (model architecture), build-time (training, fine-tuning).
- **Rough equivalents**: Hugging Face Transformers + PEFT/TRL, OpenAI's fine-tuning APIs, Cohere Command + tools, Databricks Mosaic AI model tools.
- **Note**: "NeMo" comes from **Neural Modules**

#### **NeMo Agent Toolkit / Agent Intelligence (AgentIQ)**
- **What**: NeMo Agent Toolkit is part of the broader NVIDIA NeMo software suite, so it is a specialized subset focused on agents and agentic workflows. It is an open-source library for connecting, orchestrating, and observing teams of AI agents across tools and backends.
  - *NVIDIA NeMo* is the overall platform for managing the AI agent lifecycle: model serving (NIM), customization, evaluation, guardrails, and monitoring.
​ - *NeMo Agent Toolkit* is one component within that platform, providing a framework-agnostic library to build, connect, profile, and optimize agents and teams of agents across LangChain, LangGraph, CrewAI, ADK, etc.
- **Problem**: Multi-agent wiring, profiling, and optimization across heterogeneous frameworks/clouds
- **Lifecycle phase**: Design-time (agent architecture), build-time (orchestration setup).
- **Rough equivalents**: LangGraph, CrewAI, Semantic Kernel + custom tracing, custom multi-agent orchestration around LangChain.

#### **Omniverse**
- **What**: NVIDIA Omniverse is an open, USD-based platform for real-time 3D collaboration and physically accurate simulation, used to build digital twins and metaverse-style industrial applications. A USD-based platform is built around Universal Scene Description, an open 3D scene framework and file format for describing, composing, and exchanging complex 3D worlds.

- **Problem**: Shared 3D "source of truth" to build industrial digital twins, robotics, AV simulation, and visualization pipelines
- **Lifecycle phase**: Design-time (simulation design), build-time (digital twin creation).
- **Rough equivalents**: Unity, Unreal Engine, Blender + USD pipelines, Autodesk tools, Siemens/Xcelerator for industrial twin workflows.

#### **Cosmos**
- **What**: NVIDIA Cosmos is a physical AI platform with generative “world foundation models” that create physics-aware synthetic video worlds to train and test robots and autonomous vehicles. 
- **Problem**: Provides scalable, realistic simulated environments to train/test physical AI (robots, AVs) without only relying on real-world data
- **Lifecycle phase**: Design-time (world model design), build-time (synthetic data generation).
- **Rough equivalents**: Waymo/Zoox custom simulators, CARLA, Isaac Gym/Orbit, Google's Genie-like world models (but Cosmos is more vertically integrated).

### 2.2 Runtime Tools & Infrastructure

Components for deploying and serving models in production:

#### **NIM (NVIDIA Inference Microservices)**
- **What**: Containerized, OpenAI-compatible microservices that package models, runtimes (TensorRT‑LLM, vLLM, etc.), and dependencies behind HTTP/gRPC APIs
- **Problem**: Simplifies self-hosted deployment of LLMs and other models with high-throughput, GPU-optimized inference and standardized APIs
- **Lifecycle phase**: Runtime (inference serving).
- **Rough equivalents**: 
  - NIM ≈ self-hosted version of Amazon Bedrock
  - vLLM + your own FastAPI/gRPC wrapper, Hugging Face TGI, Ollama, Modal/Anyscale endpoints
- **Abstraction level**:
  - Bedrock ≈ "multi-model, multi-vendor AI platform as a service" (models + agents + RAG + guardrails + endpoints, all managed)
  - NIM ≈ "prebuilt, NVIDIA-optimized model servers you can plug into your own platform (including Bedrock, SageMaker, EKS, on‑prem)"

#### **Triton Inference Server**
- **What**: Open-source, multi-framework model server with dynamic batching, ensembles, and HTTP/gRPC endpoints
- **Problem**: Standardizes serving for many model types (vision, tabular, LLMs) across GPUs/CPUs with good utilization and observability
- **Lifecycle phase**: Runtime (model serving).
- **Rough equivalents**: SageMaker endpoints, TorchServe.
- **Note**: Triton is **software** (not hardware) that hosts many model types and exposes them via HTTP/gRPC; a "model-serving server" is just software that runs models behind network APIs

#### **vLLM**
- **What**: Open-source, high-throughput LLM inference engine (PagedAttention, continuous batching)
- **Problem**: Replaced naive HuggingFace-based serving for better GPU utilization.
- **Lifecycle phase**: Runtime (inference engine).
- **Note**: Often used inside NIM containers.


```mermaid
graph TD
    A["Client Apps / Agents<br/>(UIs, backends, AgentCore, LangGraph)"] --> B["HTTP / gRPC Calls<br/>(/v1/chat/completions, /v1/embeddings)"]

    B --> C["NVIDIA NIM Microservice<br/>(container, OpenAI-style API)"]
    C --> C1["Routing, auth, logging,<br/>config, health checks"]

    C --> D["Model Serving Layer"]
    D --> T1["Triton Server"]

    subgraph ServingEngines["Serving Engines"]
        E1["TensorRT-LLM<br/>(LLM runtime)"]
        E2["vLLM / SGLang<br/>(LLM runtime)"]
        E3["Other runtimes<br/>(TensorRT, PyTorch, ONNX)"]
    end

    T1 --> E1
    T1 --> E2
    T1 --> E3

    E1 --> F["Model Weights<br/>(Nemotron, Llama, etc.)"]
    E2 --> F
    E3 --> F
    
    F --> G["GPU Hardware<br/>(H100, B200, RTX)<br/>+ CUDA/TensorRT"]
```
### 2.3 Platform & Development Infrastructure

#### **CUDA**
- **What**: Parallel computing platform and programming model for NVIDIA GPUs
- **Problem**: Enables general-purpose GPU-accelerated code (DL frameworks, simulations, etc.) instead of just graphics.
- **Lifecycle phase**: Build-time (compilation), runtime (execution).
- **Rough equivalents**: ROCm (AMD), oneAPI/DPC++ (Intel), OpenCL (more generic, less used in modern DL).

#### **NVIDIA AI Enterprise**
- **What**: Licensed, supported full-stack software platform bundling NeMo, NIM, Triton, RAPIDS, Riva, vGPU, operators, etc., for enterprise deployments
- **Problem**: Curates and supports the NVIDIA software stack for production (patching, compatibility, docs, support) across on-prem and cloud.
- **Lifecycle phase**: All phases (comprehensive platform).
- **Rough equivalents**: Databricks Mosaic AI platform, AWS Bedrock + SageMaker, Azure AI Studio, GCP Vertex AI.

---

## 3. Processes & Concepts

### **Enterprise AI Factory**

NVIDIA's term for a full-stack, on-prem AI data center design that turns raw data into "intelligence" (tokens) across the whole AI lifecycle

It combines:
- GPU-accelerated compute (e.g., Blackwell systems)
- High-speed networking
- Storage
- NVIDIA AI Enterprise software (NeMo, NIM, Triton, Omniverse, etc.)

As a validated, modular blueprint for training, fine-tuning, and serving agentic, physical, and other enterprise AI workloads at scale

**Rough equivalents**: Full-stack AI infrastructure blueprints from hyperscalers or system integrators.

![alt text](https://docs.nvidia.com/ai-enterprise/planning-resource/ai-factory-white-paper/latest/_images/agentic-ai-factory-01.png)

### **Digital Twins**

A digital twin is a real-time virtual model of a specific physical object, system, or environment used to simulate, monitor, and optimize its real-world behavior.

**NVIDIA implementation**: Omniverse + USD (Universal Scene Description) for 3D collaboration and physics-aware simulations

### World Foundation Models

**World foundation models** are large, pretrained **world models** that learn how the physical world looks and behaves, then generate or predict realistic 3D scenes and videos.

- They take multimodal input (text, images, video, sensor data) and output future world states or synthetic video that obeys physics—objects, motion, collisions, causality.
- Like LLMs are foundations for language tasks, world FMs (e.g., NVIDIA Cosmos models) are foundations for **physical AI**: robots, autonomous vehicles, industrial digital twins, giving them rich simulated worlds to train and test in.

---

## Quick Reference: Lifecycle Mapping

| Component | Design-Time | Build-Time | Runtime |
|-----------|-------------|------------|---------|
| **NeMo** | ✓ (architecture) | ✓ (training/tuning) | |
| **NeMo Agent Toolkit** | ✓ (agent design) | ✓ (orchestration) | |
| **NIM** | | | ✓ (inference) |
| **Triton** | | | ✓ (serving) |
| **vLLM** | | | ✓ (inference engine) |
| **CUDA** | | ✓ (compilation) | ✓ (execution) |
| **Omniverse** | ✓ (sim design) | ✓ (twin creation) | ✓ (runtime sim) |
| **Cosmos** | ✓ (world design) | ✓ (data gen) | |
| **AI Enterprise** | ✓ | ✓ | ✓ |