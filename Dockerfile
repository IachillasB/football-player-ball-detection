# Video inference and the speed benchmark, without weights and without video.
#
#   docker build -t football-detect .
#   docker run --rm --gpus all --network none \
#       -v "$PWD/weights:/weights:ro" -v "$PWD/video:/data:ro" -v "$PWD/out:/out" \
#       football-detect infer.py /data/clip.mp4 --weights /weights/best.pt \
#       --config configs/infer_finetuned.json --out /out/clip
#
# The weights and the video are mounted when the container starts. Neither is in the
# image, so the image holds no trained model and no footage. Without `--gpus all` the
# run uses the CPU; the first lines of the output name the device.
FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    YOLO_CONFIG_DIR=/tmp/ultralytics \
    MPLCONFIGDIR=/tmp/matplotlib

RUN useradd --create-home app && mkdir /out && chown app /out
WORKDIR /app

# Every package is pinned in requirements-docker.txt, so pip resolves nothing
# (--no-deps). Ultralytics asks for opencv-python, which needs display libraries that
# this base image lacks; the file lists opencv-python-headless in its place.
COPY requirements-docker.txt .
RUN pip install --no-cache-dir --no-deps -r requirements-docker.txt

COPY infer.py postprocess.py benchmark.py ./
COPY configs/infer_finetuned.json configs/infer_pretrained_coco.json configs/
COPY scripts/make_synthetic_clip.py scripts/

USER app
ENTRYPOINT ["python"]
CMD ["infer.py", "--help"]
