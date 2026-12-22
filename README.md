# Awesome MLX

An awesome list dedicated to the [MLX library](https://github.com/ml-explore/mlx) from Apple

## Articles

### 2026

- [oMLX on Mac: install, tune and benchmark a local LLM server](https://jacar.es/en/how-to-install-and-tune-omlx-on-m5-max-128-gb/) — M5 Max 128 GB benchmarks and tuning (2026)
- [Mac mini cluster for local LLMs: exo, MLX distributed and RDMA over Thunderbolt 5](https://devpulse.sh/local-ai/mac-mini-cluster) — Fit and cost matrices for 1–4 minis, setup steps and benchmarks (2026)

### 2024

- [On-device ML research with MLX and Swift](https://www.swift.org/blog/mlx-swift/)
- [MLX: On-device machine learning on Apple Silicon](https://antran.app/2024/mlx_getting_started/)
- [A Deep Dive into Apple’s Machine Learning Framework (MLX) — Step by Step Introduction](https://medium.com/@dynotes/a-deep-dive-into-apples-machine-learning-framework-mlx-step-by-step-introduction-d00681e56de2)
- [Deploying LLMs locally with Apple’s MLX framework](https://towardsdatascience.com/deploying-llms-locally-with-apples-mlx-framework-2b3862049a93)
- [MLX Tutorial: Apple's Bold Move in Machine Learning Arena!](https://www.youtube.com/watch?v=DIpv7CQloSk) 
- [Notes on the Apple MLX machine learning framework](https://github.com/uogbuji/mlx-notes): Shared personal notes created while working with the Apple MLX machine learning framework

## Models

- [Models on HuggingFace](https://huggingface.co/mlx-community)
- [Using MLX at Hugging Face](https://huggingface.co/docs/hub/en/mlx)
- [llama-3-8B-Instruct-function-calling](https://huggingface.co/mzbac/llama-3-8B-Instruct-function-calling): This model is fine-tuned based on Meta-Llama/Meta-Llama-3-8B instructions via mlx-lm.
- [Jebadiah](https://huggingface.co/collections/frontier-infra/jebadiah-open-system-one-decision-models-6ab80765ddd3fa0b3eba5213): Apache-2.0 decision models (4B, 9B, 27B) with MLX builds that answer typed choice, yes/no and score questions about JSON state, returning a calibrated probability per option from label-token logits in one forward pass.
- [fdem](https://huggingface.co/collections/davidleitw/fdem-v01-6afdacfe2c0d11e58e254db5): Apache-2.0 models (4B and 9B, fine-tuned from Qwen3.5) with MLX builds that read a document (text, a page image or a PDF page) and fill in the fields you list, such as an invoice number or a total. Trained to return null, with a reason, when the document does not state a field. Runs on a Mac through mlx-vlm; `pip install fdem-extract`.

## Libraries and Tools

- [indextts-mlx](https://github.com/realAllenSong/indextts-mlx): IndexTTS-2.5 voice cloning on Apple Silicon in one 2.4 GB model download, with the reference-voice front end (W2V-BERT, CAMPPlus) on MLX too, so no PyTorch or librosa at run time. Packaged from the vanch007 and blossomstack MLX ports. (MIT; model under the bilibili licence)
- [fastforks](https://github.com/kleinicke/fastforks): Faster versions of ~600 published computer-vision models (depth, stereo, optical flow, segmentation, detection, classification, backbones) behind one API, with an MLX backend on Apple silicon (currently dynamically converted, moving to hand-written MLX ports).
- [ncm-mlx](https://github.com/janmus1c/ncm-mlx): Next-Concept Modeling (parallel coarse-to-fine text generation) in MLX. Runs the released HazyResearch TinyStories and Sudoku checkpoints on the Apple GPU with output parity to upstream PyTorch, and trains NCM models from scratch. `pip install ncm-mlx`.
- [DeeWaanAI Serve](https://github.com/DeeWaanAI/deewaanai-serve) - Open research prototype: pinned-expert MoE serving on MLX. Measured a RAM/model-size concurrency crossover (up to ~2x concurrent users vs llama.cpp) and streams models larger than RAM as a proof of concept. AGPL-3.0.
- [atlas](https://github.com/Matth21/atlas): Measured-cost LLM quantizer — profiles per-block KL sensitivity, then solves (bit-width, group-size) allocation exactly for any RAM budget (`atlas <model> --budget-gb 6`). Ships pre-computed cost tables; runs entirely on-device.
- [mlxserver](https://www.mlxserver.com/): This Python library is the easist way to begin building on top of Apple's machine learning library, MLX.
- [mlx-llm](https://github.com/riccardomusmeci/mlx-llm): Large Language Models (LLMs) applications and tools running on Apple Silicon in real-time with Apple MLX.
- [lightning-whisper-mlx](https://github.com/mustafaaljadery/lightning-whisper-mlx): An incredibly fast implementation of Whisper optimized for Apple Silicon.
- [mlx-benchmark](https://github.com/TristanBilot/mlx-benchmark): Benchmark of Apple MLX operations on all Apple Silicon chips (GPU, CPU) + MPS and CUDA.
- [MLX-VLM](https://github.com/Blaizzy/mlx-vlm): MLX-VLM is a package for running Vision LLMs locally on your Mac using MLX.
- [intern-decision-mlx](https://github.com/dex0shubham/intern-decision-mlx): Run Shanghai AI Lab's Intern-Decision vision decision model on Apple Silicon with MLX. Calibrated yes/no, choice and score answers about screenshots, about 0.9 s per 1080p screenshot (downscaled to 1024 px) on an 8 GB M2 MacBook Air.
- [mlx-llm-server](https://github.com/mzbac/mlx-llm-server): For inferring and serving local LLMs using the MLX framework
- [mlx-transformers](https://github.com/ToluClassics/mlx-transformers): MLX Transformers is a library that provides model implementation in MLX. It uses a similar model interface as HuggingFace Transformers and provides a way to load and run models in Apple Silicon devices.
- [mlxcli](https://github.com/mustafaaljadery/mlxcli): Run large models from the terminal using Apple MLX.
- [MFlux](https://github.com/mflux-community/mflux):  MLX native implementations of state-of-the-art generative image & video models
- [MLX_CLIP 📚🤖](https://github.com/harperreed/mlx_clip): A simple package to use CLIP on apple silicon using the MLX libraries from Apple
- [outlinesmlx](https://github.com/sacha-ichbiah/outlines-mlx): A fast minimalistic implementation of guided generation on Apple Silicon using Outlines and MLX
- [mlx-embedding-models](https://github.com/taylorai/mlx_embedding_models): Run text embeddings on your Apple Silicon GPU. Supports any BERT- or RoBERTa-based embedding model, with a curated registry of high-performing models that just work off the shelf.
- [RLX: Reinforcement Learning with MLX](https://github.com/noahfarr/rlx): https://github.com/noahfarr/rlx
- [🍏 MLX - ResNet 🍏](https://github.com/Aavache/mlx-resnet): ResNet implementation with the MLX, Apple's DL framework.
- [mlx_stft](https://github.com/nuniz/mlx_stft): Short-Time Fourier Transform (STFT) for MLX (Apple)
- [keras-mlx](https://github.com/keras-team/keras-mlx): MLX backend for Keras 3, so Keras models can train and run on Apple silicon.
- [PyOllaMx (Ollama + MlX)](https://github.com/kspviswa/pyOllaMx): Your gateway to both Ollama & Apple MlX models
- [mlx-bench](https://github.com/argmaxinc/mlx-bench): Benchmark MLX Performance across commits
- [solvetime](https://github.com/audenvenn/solvetime): Coding-agent benchmark for local models on Apple Silicon: tasks solved and time to solution per engine and build (mlx-lm, LM Studio, oMLX, MTPLX, Ollama, llama.cpp, ...), with every trajectory published
- [mlx-image](https://github.com/riccardomusmeci/mlx-image): mlx image models for Apple Silicon machines
- [mlx-local-server](https://github.com/Doriandarko/mlx-local-server): A tiny server to run local inference on MLX model in the style of OpenAI
- [AutoMLX](https://github.com/wsvn53/AutoMLX): An easy-to-use LLMs inference tool for quickly loading models accelerated by the Apple MLX framework on Mac devices, and providing a simple and compatible API interface for integration with other LLMs tools.
- [mlx-omni-server](https://github.com/madroidmaq/mlx-omni-server): MLX Omni Server is a local inference server powered by Apple's MLX framework, specifically designed for Apple Silicon (M-series) chips. It implements OpenAI-compatible API endpoints, enabling seamless integration with existing OpenAI SDK clients while leveraging the power of local ML inference.
- [Rapid-MLX](https://github.com/raullenchai/Rapid-MLX): OpenAI-compatible LLM inference server for Apple Silicon. 2-4x faster than Ollama with full tool calling, reasoning separation, and prompt caching.
- [PostTrainLLM](https://github.com/PostTrainLLM/posttrainllm): Mac-local factory for post-training, evaluating, and packaging specialist LLMs with MLX and evidence-backed evaluation gates.
- [mlx-local-server](https://github.com/Ar9av/mlx-lm-server): OpenAI-compatible inference servers for Apple Silicon built in Rust — covers LLM (chat, embeddings, vision, LoRA, fine-tuning), image generation (FLUX.2-klein, 9s/image), and audio (TTS, STT, source separation). 8MB idle RAM, 16ms cold start.
- [mlx-serve](https://github.com/ddalcu/mlx-serve): Native Zig inference server for Apple Silicon. OpenAI- and Anthropic-compatible APIs (works with Claude Code), runs both MLX and GGUF models, with speculative decoding and KV-cache quantization. Ships MLX Core, a macOS menu-bar app with chat, agent mode, and tool calling.
- [MTPLX](https://github.com/youssofal/MTPLX): Native multi-token prediction inference engine and Mac app for Apple Silicon. Runs Qwen 3.5, 3.6 and 3.8 with their MTP heads, exact at any temperature, up to 125 tok/s on Qwen 3.8 Flash Next on an M5 Max. OpenAI and Anthropic compatible server, works with Claude Code, OpenCode and Continue.
- [Espetero](https://github.com/JarJarFran/espetero): Native C++20/Metal inference server for Apple Silicon (not built on MLX) that loads MLX-format models, and GGUF, and serves OpenAI, Anthropic and Ollama APIs; continuous batching in one GPU pass per step, MTP drafts, grammar-constrained output.
- [docker_mlx_cpp](https://github.com/RobotFlow-Labs/docker_mlx_cpp) - The NVIDIA Container Toolkit for Mac. Give any Docker container full Metal GPU access. 107+ GPU operations via MLX.
- [mlx-teacache](https://github.com/IonDen/mlx-teacache): TeaCache step-skipping wrapper for mflux FLUX models on Apple Silicon, with per-variant benchmark notes.
- [mlx-taef](https://github.com/IonDen/mlx-taef): TAESD/TAEF tiny autoencoders in MLX for fast diffusion latent previews and low-memory decode on Apple Silicon.
- [mlx-sparse](https://github.com/waleed-sh/mlx-sparse): Sparse array containers, primitives and linear algebra for MLX.
- [MacProvider](https://github.com/Augustas11/macprovider): Coordinator + gateway that turns any Apple Silicon Mac into a remote-addressable mlx-lm endpoint. OpenAI-compatible API, outbound-WebSocket provider daemon (no port-forwarding), and signed receipts binding (prompt, output, provider) for verifiable inference.
- [mlx-smolvla](https://github.com/daniiarabdiev/mlx-smolvla): SmolVLA on Apple Silicon with an MLX-native runtime for checkpoint inference, LeRobot-protocol serving, preview LoRA training, and PyTorch parity gates.
- [claude-code-local](https://github.com/nicedreamzapp/claude-code-local): MLX-native local server that speaks the Anthropic Messages API, so Claude Code runs fully on-device on Apple Silicon. Includes tool-call parsing for Qwen, Gemma, Hermes and other open models.
- [nemotron-omni-mlx](https://github.com/nicedreamzapp/nemotron-omni-mlx): Pure MLX runtime for NVIDIA Nemotron Omni (text, vision and audio) on Apple Silicon, with parity tests against NVIDIA's PyTorch reference.
- [MLX Direct Decider](https://github.com/ItsOdeLeo/MLX-Direct-Decider): Python library for local action selection and semantic routing on Apple Silicon with existing compatible MLX models, without fine-tuning.
- [JuL](https://github.com/usejul/jul): Typed decisions (choice, yes/no, score) read from the hidden states of a local LLM on MLX, without generating a token. Also runs on PyTorch.
- [TrainJudge](https://github.com/Himanshukurrey/trainjudge): Diagnoses whether fine-tuning fits a goal, trains LoRA adapters with mlx-lm (or PyTorch on CUDA), and verifies them on held-out task metrics and a general-skills regression suite instead of training loss.
- [mlxtrace](https://github.com/Arthur031221/mlxtrace): MLX training step profiler with power and memory sampling, producing a standalone HTML timeline. Works with hand-written MLX training loops or mlx-lm-lora callbacks.
- [decision-tune](https://github.com/decision-tune/decision-tune): A 395M decision model with an MLX backend on Apple silicon. It picks one option from a list, or gives an uncalibrated P(yes) score, with one encoder pass. About 10 ms per short decision.
- [pydecide](https://github.com/gopaljigaur/decide): One Python client for typed decisions (choice, score, yes/no) that runs the laya-mlx checkpoints on Apple Silicon first and calls a hosted model only when the local one errors or answers below a confidence threshold, with the backend that answered recorded on every response.
- [Ollama Herd](https://github.com/geeks-accelerator/ollama-herd): Routes LLM, image, speech-to-text and embedding requests across a fleet of Macs. Runs `mlx_lm.server` as a first-class backend alongside Ollama, auto-discovers nodes over mDNS, and picks a node by memory fit, thermal state, queue depth and which models are already loaded.
- [taskdistill](https://github.com/B0yko/taskdistill): Distils single-turn classification and JSON extraction tasks into local models with MLX LoRA on Apple Silicon, then serves an OpenAI-compatible cascade with a validation-selected threshold for API fallback. Includes cached teacher-response replay. Apache-2.0.
- [Kapitsa](https://github.com/nace-ai/kapitsa): Native C++ inference engine for Apple Silicon that does not use MLX: hand-written Metal kernels plus the Neural Engine. Serves OpenAI- and Anthropic-compatible APIs and starts coding agents on a local model (`kapitsa opencode|claude|codex|pi`). Runs Qwen 3.5/3.6/3.8 and NVIDIA Nemotron models. Apache-2.0.
- [LLMTraceFX](https://github.com/Siddhant-K-code/LLMTraceFX): Evidence-first inference measurement for MLX-LM on Apple Silicon, with Apple Instruments (Metal) trace import, per-metric provenance and correctness-checked workloads. Apache-2.0.
- [inference-vitals](https://github.com/urbanmorph/inference-vitals): One screen for MLX inference and fine-tunes on Apple Silicon: tokens per second, training and validation loss, memory pressure, swap, GPU temperature and power on the same timeline. `uv tool install inference-vitals`.
- [mlxvs](https://github.com/mikepapadim/mlxvs): Vector search on the Apple Silicon GPU with MLX. A CAGRA graph index (as in NVIDIA cuVS) with filtered search, exact k-NN, k-means and k-NN graphs (NN-Descent), exported to hnswlib and JVector, with a C API. `pip install mlxvs`. Apache-2.0.
- [ModelTower](https://github.com/dan-cube/modeltower): Native macOS console for oMLX: installs it, loads and switches models with memory estimates (does it fit, the most it can reach at full context), self-tests each model after loading, and gives each client app its own key through a gateway that only passes loaded models. Apache-2.0.
- [MLX Stack](https://github.com/mukhanov/mlx-stack): Native macOS menu-bar app that runs local LLMs on Apple Silicon with MLX or llama.cpp and serves them to coding agents (pi, omp, opencode, Claude Code, DeepSeek Harness) over OpenAI- and Anthropic-compatible APIs on localhost. Model manager with RAM-budgeted downloads, launch parameters with a live memory forecast, and a live monitor of decode rate, context usage and system load. Installable via Homebrew.
- [MLXL3](https://github.com/0xZKnw/mlxl3): Rust inference engine for EXL3-quantized models on Apple Silicon, built on MLX with custom Metal kernels. Native SwiftUI app with an agent that works in your folders, image generation and an OpenAI-compatible server, plus a CLI. Optional speculative decoding with MTP heads or DFlash2 drafters, always verified by the target model. `brew install 0xzknw/mlxl3/mlxl3`. GPL-3.0.
- [story-forge](https://github.com/nicedreamzapp/story-forge): Local generative film pipeline on Apple Silicon, from script to finished film, no cloud.
- [podcast-to-notion-skill](https://github.com/JinghaoZhao/podcast-to-notion-skill): Local-first Apple Silicon podcast diarization and ASR pipeline using Senko CoreML + MLX Qwen3-ASR-1.7B (~75× real-time) with bilingual Notion MCP sync. (MIT)
- [RawMetal](https://github.com/anarh1st47/rawmetal): Native C++20/Metal 3 & 4 and Apple Neural Engine inference engine for Apple Silicon (not built on MLX) that zero-copy mmaps MLX affine (2–8 bit & mixed), all 21 GGUF formats, HuggingFace BF16/F16, and Ollama models with SIP on. Supports Gemma 4 (+ Vision), Qwen 4 (direct-NVMe PLE, MTP), Qwen 3.5/3.8 (+ DFlash2), Llama 3/4, DeepSeek MLA, wired NVMe SSD MoE streaming (125B on 48 GB Macs), checksummed SSD prefix caching, and OpenAI/Anthropic APIs. `brew install anarh1st47/rawmetal/rawmetal`. Apache-2.0.
- [distill](https://github.com/modelpath-dev/Distill): Captures what you ask Claude Code or Codex through a local proxy, trains a LoRA adapter per repeated task (commit messages, docstrings, tests) with mlx-lm, and hands a task to the local model once it beats the untrained model on held-out examples. `brew install modelpath-dev/tap/distill`. Apache-2.0.
- [mlx-het-turbo](https://github.com/LiuTianjie/mlx-het-turbo): Metal GPU/NAX + zero-copy IOSurface CoreML ANE co-scheduling runtime, native SwiftUI macOS app, ComfyUI nodes, MCP server, and drop-in LLM prefill block (`HetLLMPrefillBlock`) across M1–M6+ Apple Silicon, built on MLX and `mflux` checkpoints. Apache-2.0.
- [PrismMLX](https://github.com/tudor-22/PrismMLX): High-throughput MLX inference engine for Apple Silicon with lookup and DFlash speculative decoding, exact target verification and an OpenAI-compatible server.
- [LocalKVFlash](https://github.com/jfson/LocalKVFlash): SSD-backed KV-cache, cold sparse-table offloading (zero weight re-quantization, `0 B` exit residue), and 6-tier lossless speculative decoding (DFlash 2/v1, native MTP, EAGLE-3, adaptive N-gram prompt lookup, `mx.async_eval`) for Apple Silicon MLX and GGUF models, with OpenAI/Ollama APIs, native macOS app, Python/TS SDK, and zero-install CLI (`npx localkvflash run -d`). MIT.
- [MedMLX](https://github.com/MedMLX/medmlx): Medical imaging models ported to MLX and checked against their original implementations, including TotalSegmentator, nnU-Net, MedSAM2 and NVIDIA VISTA-3D. Segmentation, detection, synthetic CT, MRI and PET, and CT question answering through one Python API, CLI and MCP server. `uv tool install --python 3.13 "medmlx[all,mcp]"`. Apache-2.0.
- [inkling2-mlx](https://github.com/internet-projects/inkling2-mlx): MLX-VLM with Inkling-specific decode and prefill kernels for running Thinking Machines' Inkling 2 Mini (a looped mixture-of-experts model) on Apple Silicon, with text and image input.

## Demo

- [MFlux](https://github.com/mflux-community/mflux):  MLX native implementations of state-of-the-art generative image & video models
- [phobos-stream](https://github.com/martianacademy/phobos-stream): Zero-VRAM universal diffusion streaming engine for massive 12B–20B+ Video & Image DiTs (Wan2.1 14B, FLUX.1 12B, HunyuanVideo 13B) on Apple Silicon Metal via MLX with ComfyUI native custom node support.
- [flux-generator](https://github.com/voipnuggets/flux-generator): Flux Generatoe is a high-performance macOS web application that enabled local image generation using Blackforest Flux models (Schnell/Dev) and Stable Diffusion (sdxl-turbo/stable-diffusion-2-1) and musci generation using facebook/musicgen. It also provides an API for image generation compatable with third party applications like open-webui.
- [mlx-chat-app](https://github.com/mlx-chat/mlx-chat-app): Chat with MLX is a high-performance macOS application that connects your local documents to a personalized large language model (LLM).
- [photo-similarity-search](https://github.com/harperreed/photo-similarity-search): Super simple MLX (apple silicon) CLIP based photo similarity web app
- [Video Summarization](https://github.com/Peter-obi/Video_summarization_mlx): Transcribe and summarize videos using whisper and llms on apple mlx framework
- [MLX Assistant](https://github.com/Doriandarko/mlx-assistant): A simple script to enhance text editing across your Mac, leveraging the power of MLX. Designed for seamless integration, it offers real-time text correction everywhere you type.
- [MLX RAG With GGUF Model Weights](https://github.com/Jaykef/mlx-rag-gguf): Minimal, clean code implementation of RAG with mlx using gguf model weights
- [Enhancing Video Analysis with MLX: A Guide](https://github.com/abhishek-ch/mlx-video-qa): Explore the capabilities of the MLX library and leverage the genAI stack on MacOS to interact with any video.
- [MLX Demos](https://github.com/RAHB-REALTORS-Association/mlx-demos): Explore machine learning techniques with Gradio interfaces for Stable Diffusion image generation and LoRA text generation with the Apple MLX framework.
- [PyOMlx](https://github.com/kspviswa/PyOMlx): A wannabe Ollama equivalent for Apple MlX models
- [MLX Community Projects](https://github.com/ml-explore/mlx/discussions/654): Let's collect some cool MLX integrations and community lead projects here for visibility!
- [nanoGPT_mlx](https://github.com/vithursant/nanoGPT_mlx): Port of Andrej Karpathy's nanoGPT to Apple MLX framework.
- [Autogram](https://github.com/ivanfioravanti/autogram): Grammar checker with a keyboard shortcut for Ollama and Apple MLX with Automator on macOS.
- [MLX RAG](https://github.com/AbeEstrada/mlx-rag): Retrieval Augmented Generation (RAG) example using Langchain (loader), Chroma (vector database), Hugging Face sentence-transformers (embeddings) and MLX (LLM).

* [Sumika](https://github.com/ngutech21/sumika-chat): Local-first macOS agent for private AI workflows with chat, workspace context, and tool execution, running Gemma models with MLX/MLX Swift.
* [browser-agent](https://github.com/nicedreamzapp/browser-agent): Local agent that drives a real browser over the Chrome DevTools Protocol using MLX models on Apple Silicon, no cloud APIs.
* [Libratory](https://github.com/subev/libratory): Turns PDFs into read-along audiobooks on Apple Silicon; its Bulgarian narrators and the KugelAudio multilingual narrator run on MLX through mlx-audio, one model at a time behind a GPU lock.
* [songforge](https://github.com/Arthur031221/songforge): Local Suno-style song studio for Apple Silicon. Generates full songs with vocals and covers from lyrics using the YuE2-3B model running locally via MLX, no GPU rental or account required.
* [snipmd](https://github.com/Arthur031221/snipmd): Hotkey a screen region on macOS and get Markdown or LaTeX on the clipboard. Runs the 0.9B GLM-OCR model locally via MLX (or Ollama off Apple Silicon).
* [ThunderTalk](https://github.com/realAllenSong/ThunderTalk): Local voice toolkit for macOS. Hotkey dictation in any app (Qwen3-ASR and MOSS-Transcribe-Diarize on MLX), file transcription with speaker labels, and text-to-speech with voice cloning (VoxCPM2 through mlx-audio and IndexTTS-2.5 on MLX). Chinese, English and mixed speech, fully on-device.
* [Local Transcriber](https://github.com/teconomix/local-transcriber): macOS menu bar app that records meetings and calls and transcribes them locally with Whisper large-v3-turbo on MLX, with pyannote speaker recognition, dictation into any app, a CLI and an MCP server. (MIT)
* [Just Think](https://github.com/pragyaangaur/Just-Think): A preregistered boredom study that steers Qwen 2.5 7B's residual stream on a 4-bit MLX model, running under 8 GB on a 16 GB Apple Silicon Mac.
- [Phosphene](https://github.com/mrbizarro/Phosphene): Local AI video studio for Apple Silicon Macs, running LTX-2.5 and MiniMax H3 through MLX to generate video from text and images.
* [Murmury](https://github.com/GianlucaBave/murmury): macOS app that transcribes the other side of a video call on-device with Whisper large-v3-turbo on MLX (mlx-whisper) and shows short answers from your own documents in a floating window excluded from screen capture. GPL-3.0.
* [Boulito](https://github.com/Bouliw/boulito): Voice assistant for macOS that runs entirely on the Mac, with Parakeet speech recognition and a Qwen 3.5 model on MLX, to control apps, YouTube in Safari, music, timers and dictation in English or French.
* [Live Translator](https://github.com/umutcetinkaya/live-translator): macOS menu bar app that captures any system audio, transcribes it with Apple speech recognition and shows live translated subtitles, translating on-device with TranslateGemma on MLX and optionally reading them aloud. (MIT)
* [VoxtMini](https://github.com/hehehai/VoxtMini): Dictation for macOS on Apple Silicon. Qwen3-ASR runs on native MLX servers (C++, no Python) and Qwen3.5 or Hy-MT2 in a Swift MLX process, so speech is typed, translated or rewritten at the cursor in any app without a cloud service. (Apache-2.0)
* [claudie-talkie](https://github.com/pavel-mikhalchuk/claudie-talkie): Hands-free voice input for Claude Code on macOS. Silero VAD hears when you stop talking (or say "over"), Whisper large-v3-turbo transcribes it on MLX (mlx-whisper), and the text goes straight into the running Claude Code session. (MIT)
* [Athena](https://github.com/alaskanloosemoose-dotcom/athena-lattice-agent): Local chat companion for Apple Silicon that paints its replies with FLUX.2 [klein] 4B through MFlux, next to a 9B model in Ollama. Unloads the LLM before each render so both fit in 16 GB.

## MLX Swift
- [MLX Swift](https://github.com/ml-explore/mlx-swift): Swift API for MLX
- [MLX Swift Examples](https://github.com/ml-explore/mlx-swift-examples): Examples using MLX Swift
- [PrivateFoundationModels](https://github.com/john-rocky/PrivateFoundationModels): Drop-in API-compatible mirror of Apple's FoundationModels framework on iOS 18+. Routes `LanguageModelSession.respond(...)` to MLX-Swift (`mlx-community/*` LLMs + VLMs) via `PrivateFoundationModelsMLX`, or to CoreML / Apple's native FM on iOS 26+.
- [mlx-swift-chat](https://github.com/preternatural-explore/mlx-swift-chat): A multi-platform SwiftUI frontend for running local LLMs with Apple's MLX framework.
- [ChatMLX](https://github.com/johnmai-dev/ChatMLX): ChatMLX is a large model real-time conversation app implemented using MLX
- [Ph3iOSOnDeviceChatApp](https://inkysquid4.gumroad.com/l/lghejp): Source code to run Microsoft's Phi 3 Min 4K model completely on device
- [fullmoon-ios](https://github.com/mainframecomputer/fullmoon-ios): fullmoon is an iOS app to chat with local large language models that’s optimized for Apple silicon and works on iPhone, iPad, and Mac. your chat history is saved locally, and you can customize the appearance of the app.
- [asiai](https://github.com/druide67/asiai): Multi-engine LLM benchmark & monitoring CLI for Apple Silicon. Compare MLX engines (LM Studio, mlx-lm, oMLX) against llama.cpp (Ollama) — tok/s, TTFT, power efficiency. Web dashboard and MCP server included.
- [Chaty](https://github.com/Fangyuan025/Chaty): Local, private desktop AI app (Windows/macOS) with a native MLX backend — a process-isolated Swift sidecar built on mlx-swift-lm — alongside GGUF/llama.cpp. Chat, RAG, vision, voice, and an agentic coding mode, fully offline. (MIT)
- [Logue](https://github.com/bitwize-ai/Logue): Privacy-first AI meeting-notes and writing assistant for macOS. Runs transcription, speaker diarization, and LLM inference on-device via MLX-Swift on Apple Silicon — nothing leaves your Mac. (MIT)
- [Stenografista](https://github.com/pantafive/stenografista): macOS call recorder. Transcribes calls on the Mac, labels speakers, and writes a summary of each call with a local model on MLX Swift. (MIT)
- [Everest](https://github.com/kabrapratik28/Everest): Menu-bar writing assistant for macOS. Select text in any app, press ⌥R, and it is rewritten in place by a local model running on MLX-Swift. No account, no server, no telemetry. (MIT)
- [Quail](https://github.com/adatoo/quail): Menu bar app for Apple Silicon that serves GGUF (llama.cpp) and MLX (MLX Swift) models from one folder behind OpenAI- and Anthropic-compatible APIs, so Claude Code, Codex, Continue and Open WebUI connect to it. Native Swift, no Python. (MIT)
- [Outmake](https://outmake.app): Free Mac app that runs local models for chat, pictures, video, voices and dictation. Its voices (Qwen3-TTS and others from Hugging Face) run on MLX Swift through mlx-audio-swift.
- [mlx-agent](https://github.com/cavi-ai/mlx-agent): Discover, verify, and wire local MLX-optimized models on Apple Silicon with coding-agent adapters (Claude Code, Codex, Antigravity) and AgentSkill.
- [mlx-workbench](https://github.com/cavi-ai/mlx-workbench): Local web and SwiftUI UI for the MLX model lifecycle on Apple Silicon (scan, convert, benchmark, serve).
- [Pretype](https://github.com/nikiomori/Pretype): System-wide autocomplete for macOS. Copilot-style suggestions, typo fixes, rewrites and dictation in any text field, from Gemma, Qwen and MiniCPM models running on MLX Swift. Fully offline. (MIT)
- [Pocket AI Lab](https://github.com/ananasDDA/pocket-ai-lab): Offline LLM app for iPhone. Runs MLX models from Hugging Face on-device through MLX Swift (text and vision), alongside llama.cpp, Core ML and Apple Foundation Models, with a memory-fit check before download and a built-in benchmark. On the App Store, no account. (MIT)
- [OLIV](https://github.com/chayapats/oliv): Push-to-talk Thai and English dictation for macOS. Typhoon Whisper Turbo and Gemma E2B run on-device through MLX Swift, and a Rust core turns tech words that Thai speech-to-text spells in Thai script back into English. Offline after the model download, no account. (MIT)
- [Stelix](https://github.com/stelix-app/stelix): Live stem separation on MLX Swift. Menu bar app for Apple Silicon Macs that splits what any app is playing into vocals, drums, bass and other in real time with htdemucs, about one second behind on a fast Mac. It can also separate recordings into six stems. Fully on-device. (GPL-3.0)
- [AudioSmith](https://github.com/hehehai/AudioSmith): Voice studio for Apple Silicon Macs. Its models (Qwen3-TTS, Kokoro, VoxCPM2, Qwen3-ASR, Whisper and others) run in a Swift helper on mlx-swift and mlx-audio-swift: text to speech, voice cloning and design, audiobooks, video dubbing and transcription with speakers. Local OpenAI-compatible API and MCP server. (AGPL-3.0)
- [Iris](https://iris.imabhishek.fyi/) ([GitHub](https://github.com/imaxisXD/iris)): Free, 100% offline grammar fixer and tone rewriter for Apple Silicon Macs (MLX Swift + GPUI) and Windows (GGUF). Press ⌃⌥G in any app for word-level diffs, custom per-app tones, protected words, and Hinglish/multilingual-to-English translation — no account, no cloud. (MIT)
