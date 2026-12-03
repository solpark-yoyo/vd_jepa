# aris_ps_v0 run image: run_20261114_jepa → target server H100 (ideas: idea_01)
# base  : junwha/ddiff-base:cu12.4.1-py3.10-torch-251214  (python 3.10 / torch 2.9.0+cu126 (base CUDA 12.4.1))
# format: ref div_prf (/home/geonsoo/Desktop/Datasets/Parksol/past_prj/div_DM/div_prf/Dockerfile)
# move  : ddiff diff junwha/ddiff-base:cu12.4.1-py3.10-torch-251214 aris-ps-run_20261114_jepa:h100  →  폐쇄망: ddiff load <tar>  (두 서버의 base 이미지 ID가 같아야 함)
# rules : no ENV, no caches in layers, base packages pinned (constraints-base.txt)
FROM junwha/ddiff-base:cu12.4.1-py3.10-torch-251214
WORKDIR /workspace
RUN bash -c uv_init_torch2.9.0
RUN apt-get update && DEBIAN_FRONTEND=noninteractive apt-get install -y --no-install-recommends openmpi-bin libopenmpi-dev && rm -rf /var/lib/apt/lists/*
RUN uv pip freeze --python /ddiff-base/py3.10-torch2.9.0/.venv/bin/python | grep -iE '^(torch|torchvision|torchaudio|triton|numpy|pillow|nvidia-[a-z0-9-]+)==' > /workspace/constraints-base.txt
COPY requirements.txt /workspace/requirements.txt
RUN uv pip install --no-cache --python /ddiff-base/py3.10-torch2.9.0/.venv/bin/python -c /workspace/constraints-base.txt -r /workspace/requirements.txt
