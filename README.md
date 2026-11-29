# Kindi + Open WebUI Stack for Ternary-Bonsai-2-9B (Bazzite / Podman)

A complete, reproducible setup for self-hosting the **Ternary-Bonsai-2-9B (PTQ 1.0)** ternary quantized LLM on **Bazzite Linux** using **Podman**, **Kindi (`v0.7.2`)**, **Open WebUI**, **Portainer**, and **Tailscale**.

## Overview

This is a Self-hosted deployment Portainer stack demo for self-hosting the **Ternary-Bonsai-2-9B (PTQ 1.0)** model via **Kindi** and **Open WebUI** on a **Bazzite Linux VM** with passthrough GPU using **Podman**, **NVIDIA CDI**, **Portainer**, and **Tailscale** all hosted on a local **proxmox VE** cluster node with a passthrough **NVIDIA 2060 GPU** with **6GB VRAM**.... podman or docker should run equally well... I used the install script from https://amirhusain.com/kindi/install.sh and adapted it for my needs. It uses temporary podman/docker to download the GGUF from **huggingface**.

To build the Kindi inference engine locally with Podman, download and convert the `Ternary-Bonsai-2-9B-PTQ1_0` GGUF weights into Kindi's optimized pack format, follow the steps in theis README. Then deploy both the OpenAI-compatible API server (`kindi`) and frontend (`open-webui`) via Portainer with GPU passthrough (`nvidia.com/gpu=all`). Optionally, run it on a PVE node with passthrough GPU, or over real hardware and also optionally secure remote access over Tailscale funnel or serve it via HTTPS/TLS tailnet only. (hints below)

## Architecture

* **Inference Engine:** [Kindi `v0.7.2`](https://github.com/ahtx/kindi) (built locally from source)
* **Model:** [`prism-ml/Ternary-Bonsai-2-9B-gguf`](https://huggingface.co/prism-ml/Ternary-Bonsai-2-9B-gguf) (`Ternary-Bonsai-2-9B-PTQ1_0.gguf`, 65,536 context window)
* **Frontend:** [Open WebUI](https://github.com/open-webui/open-webui)
* **Container Runtime & Orchestration:** Rootful Podman + Portainer Compose Stack
* **Networking & TLS:** Tailscale Serve (exposing Portainer and Open WebUI over MagicDNS HTTPS)

## Prerequisites

* **OS:** Bazzite Linux (or Fedora Atomic/Silverblue derivative)
* **GPU:** NVIDIA GPU configured with NVIDIA Container Toolkit / CDI (`nvidia.com/gpu=all`)
* **Tools:** `podman`, `curl`, `tar`, `sha256sum`, `openssl`, `tailscale`
* **Management:** Portainer connected to the local Podman socket

---

## Step 1: Host Setup & Directory Preparation

1. **Enable the Podman socket** so Portainer can manage containers:
   ```bash
   sudo systemctl enable --now podman.socket
   ```
2. **Create persistent host directories** under `/var/home/$USER`:
   ```bash 
   mkdir -p "/var/home/$USER/.kindi/models" \
             "/var/home/$USER/.kindi/pack-9b" \
             "/var/home/$USER/open-webui-data"
   ```
---

## Step 2: Build Kindi `v0.7.2` Image

Fetch the Kindi `v0.7.2` release archive and build the container image locally using Podman:
   ```bash
    mkdir -p "/var/home/$USER/.kindi/src-0.7.2"

    curl -fsSL https://github.com/ahtx/kindi/archive/refs/tags/v0.7.2.tar.gz \
      | tar -xz -C "/var/home/$USER/.kindi/src-0.7.2" --strip-components=1

    sudo podman build \
      --label kindi.source=manual-0.7.2 \
      -t kindi:0.7.2 \
      -f "/var/home/$USER/.kindi/src-0.7.2/docker/Dockerfile" \
      "/var/home/$USER/.kindi/src-0.7.2"
   ```
---

## Step 3: Download, Verify, and Convert the 9B Model

1. **Download the GGUF weights and verify the SHA-256 checksum:**
   ```bash
    cd "/var/home/$USER/.kindi/models"

    curl -fL --retry 5 --retry-delay 5 -C - -o Ternary-Bonsai-2-9B-PTQ1_0.gguf \
      https://huggingface.co/prism-ml/Ternary-Bonsai-2-9B-gguf/resolve/main/Ternary-Bonsai-2-9B-PTQ1_0.gguf

    echo "3561df7ac7d26a71ffa991ac2db740b10841c3a350aa2676ccd3ff5d428b4e8b  Ternary-Bonsai-2-9B-PTQ1_0.gguf" | sha256sum -c -

    touch Ternary-Bonsai-2-9B-PTQ1_0.gguf.sha256-ok
   ```
2. **Convert the GGUF model into a Kindi pack:**
   ```bash
    sudo podman run --rm \
      --security-opt label=disable \
      -v "/var/home/$USER/.kindi:/data" \
      -e HOME=/tmp \
      -e CUPY_CACHE_DIR=/data/state-9b/cupy \
      -e CUDA_CACHE_PATH=/data/state-9b/cudacache \
      -e KINDI_STATE_DIR=/data/state-9b \
      -e KINDI_CPU_CACHE=/data/cpu \
      kindi:0.7.2 convert /data/models/Ternary-Bonsai-2-9B-PTQ1_0.gguf --out /data/pack-9b --force
   ```
3. **Verify the converted pack on your GPU:**
   ```bash
    sudo podman run --rm \
      --security-opt label=disable \
      --device nvidia.com/gpu=all \
      -v "/var/home/$USER/.kindi:/data" \
      -e HOME=/tmp \
      -e CUPY_CACHE_DIR=/data/state-9b/cupy \
      -e CUDA_CACHE_PATH=/data/state-9b/cudacache \
      -e KINDI_STATE_DIR=/data/state-9b \
      -e KINDI_CPU_CACHE=/data/cpu \
      -e KINDI_PACK=/data/pack-9b \
      -e KINDI_HEAD=exact \
      -e KINDI_CARDS=1 \
      -e KINDI_REPEAT_STOP=1 \
      -e KINDI_CHECKPOINT_BUDGET_MB=1280 \
      -e KINDI_PARK_MAX=1 \
      -e KINDI_DENSE_SPACING=2048 \
      -e KINDI_PREFIX_MAX=2 \
      -e KINDI_MAX_TOKENS=65536 \
      -e CUDA_DEVICE_ORDER=PCI_BUS_ID \
      -e CUDA_VISIBLE_DEVICES=0 \
      -e KINDI_BLOCKING_SYNC=0 \
      kindi:0.7.2 verify
   ```
4. **Set directory ownership** for the container runtime user (`1000:1000`):
   ```bash
    sudo mkdir -p "/var/home/$USER/.kindi/state-9b"
    sudo chown -R 1000:1000 "/var/home/$USER/.kindi/pack-9b" "/var/home/$USER/.kindi/state-9b"
   ```
---

## Step 4: Deploy via Portainer Stack

1. **Generate an API key** for securing communication between Open WebUI and Kindi:
   ```bash
    openssl rand -hex 24
   ```
2. **Create a new Stack in Portainer** using compose.yml:
   ```YAML
   services:
     kindi:
       image: kindi:0.7.2
       container_name: kindi-bonsai-9b
       command: serve
       restart: unless-stopped
       security_opt:
         - label=disable
       devices:
         - nvidia.com/gpu=all
       ports:
         - 8093:8093
       volumes:
         - ${KINDI_DATA_DIR}:/data
       environment:
         - KINDI_PACK=/data/pack-9b
         - KINDI_CTX=65536
         - KINDI_HEAD=exact
         - KINDI_MODEL_NAME=bonsai2-9b
         - KINDI_HOST=0.0.0.0
         - KINDI_CARDS=1
         - KINDI_REPEAT_STOP=1
         - KINDI_CHECKPOINT_BUDGET_MB=1280
         - KINDI_PARK_MAX=1
         - KINDI_DENSE_SPACING=2048
         - KINDI_PREFIX_MAX=2
         - KINDI_MAX_TOKENS=65536
         - CUDA_DEVICE_ORDER=PCI_BUS_ID
         - CUDA_VISIBLE_DEVICES=0
         - KINDI_BLOCKING_SYNC=0
         - CUPY_CACHE_DIR=/data/state-9b/cupy
         - CUDA_CACHE_PATH=/data/state-9b/cudacache
         - KINDI_STATE_DIR=/data/state-9b
         - KINDI_CPU_CACHE=/data/cpu
         - HOME=/tmp
         - KINDI_API_KEY=${KINDI_API_KEY}
   
       networks:
         - kindi-net
   
     open-webui:
       image: ghcr.io/open-webui/open-webui:main
       container_name: open-webui-kindi
       restart: unless-stopped
       security_opt:
         - label=disable
       ports:
         - 3000:8080
       depends_on:
         - kindi
       volumes:
         - ${OPENWEBUI_DATA_DIR}:/app/backend/data
       environment:
         - OPENAI_API_BASE_URLS=http://kindi:8093/v1
         - OPENAI_API_KEYS=${KINDI_API_KEY}
         - ENABLE_OLLAMA_API=false
       networks:
         - kindi-net

   networks:
     kindi-net:
       driver: bridge
   ```
   NOTE: This is the values I came up with after testing my NViDIA 2060 GPU with 6GB VRAM, your experience may vary / you may want to adjust these values to your GPU...

4. **Configure Environment Variables in Portainer** before deploying the stack:

| Variable | Value |
| :--- | :--- |
| `KINDI_DATA_DIR` | `/var/home/<your-username>/.kindi` |
| `OPENWEBUI_DATA_DIR` | `/var/home/<your-username>/open-webui-data` |
| `KINDI_API_KEY` | `<output-from-openssl-rand>` |

---

## Step 5: Expose Services Over Tailscale (HTTPS) - (Optional)

Provision a TLS certificate for your Tailscale node and proxy Portainer (`9443`) and Open WebUI (`3000`) over your tailnet:
   ```bash
    tailscale cert <yourhost>.<your-magicdns>.ts.net

    tailscale serve --bg --https=9443 https+insecure://127.0.0.1:9443

    tailscale serve --bg --https=3000 3000
   ```
    (or optionally expose it via tailscale funnel --bg --https=443 3000)

Once active, you can reach the services over your tailnet:

* **Open WebUI:** `https://<yourhost>.<your-magicdns>.ts.net:3000` (with the funnel no port needed, accessible from everywhere...)
* **Portainer:** `https://<yourhost>.<your-magicdns>.ts.net:9443`
* **Local Kindi OpenAI API Endpoint:** `http://localhost:8093/v1` (Model ID: `bonsai2-9b`)

## Notes on Bazzite / SELinux

* `--security-opt label=disable` (`security_opt: [label=disable]`) is included in both `podman run` commands and the Compose file to prevent SELinux volume relabeling issues on Bazzite.
* Host paths use `/var/home/$USER` because `/home` is a symlink to `/var/home` on ostree-based systems, avoiding bind-mount path mismatches in Podman and Portainer.
