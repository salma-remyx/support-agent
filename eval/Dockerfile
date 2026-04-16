FROM remyxai/2410.05779v3:latest
RUN apt-get update && apt-get install -y --no-install-recommends git && rm -rf /var/lib/apt/lists/* || true
WORKDIR /workspace
# Clone the repo inside the image (no local build context — Modal cloud build)
ARG GITHUB_TOKEN=""
RUN git clone --depth=1 https://x-access-token:${GITHUB_TOKEN}@github.com/salma-remyx/support-agent /workspace/target_repo 2>/dev/null || \
    git clone --depth=1 https://github.com/salma-remyx/support-agent /workspace/target_repo
RUN cd /workspace/target_repo && pip install -e . 2>/dev/null || \
    pip install -r /workspace/target_repo/requirements.txt 2>/dev/null || true
# eval_env_builder appends lighteval + runner layers
