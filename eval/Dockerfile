FROM remyxai/2501.06713v3:latest
RUN apt-get update && apt-get install -y --no-install-recommends git && rm -rf /var/lib/apt/lists/* || true
WORKDIR /workspace
# IMPORTANT: Clone the repo INSIDE the image (do NOT use COPY)
# Modal builds this in its own cloud with no local build context.
ARG GITHUB_TOKEN=""
RUN git clone --depth=1 https://x-access-token:${GITHUB_TOKEN}@github.com/salma-remyx/support-agent /workspace/target_repo 2>/dev/null || \
    git clone --depth=1 https://github.com/salma-remyx/support-agent /workspace/target_repo
RUN cd /workspace/target_repo && pip install -e . 2>/dev/null || \
    pip install -r /workspace/target_repo/requirements.txt 2>/dev/null || true
# The eval_env_builder will append lighteval + runner layers
