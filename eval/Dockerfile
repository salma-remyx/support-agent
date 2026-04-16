FROM remyxai/2501.06713v3:latest
# Last-mile specialization for MRAGv3 experiment (arXiv:2501.06713v3)
WORKDIR /workspace
COPY . /workspace/target_repo
RUN cd /workspace/target_repo && pip install -e . 2>/dev/null || \
    pip install -r /workspace/target_repo/requirements.txt 2>/dev/null || true
# The eval_env_builder will append lighteval + runner layers
