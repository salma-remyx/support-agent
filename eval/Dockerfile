FROM remyxai/2501.06713v3:latest
# Last-mile specialization for MiniRAG (Experiment 6) on support-agent
WORKDIR /workspace
COPY . /workspace/target_repo
RUN cd /workspace/target_repo && pip install -e . 2>/dev/null || \
    pip install -r /workspace/target_repo/requirements.txt 2>/dev/null || true
# The eval_env_builder will append lighteval + runner layers
