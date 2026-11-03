#!/bin/sh
set -eu
cd "${MRI_DEPLOY_DIR:?set MRI_DEPLOY_DIR to the isolated deployment directory}"

if ! docker network inspect cwb-mri-internal >/dev/null 2>&1; then docker network create --internal cwb-mri-internal; fi
docker run -d --name cwb-totalsegmentator-mri-service --restart unless-stopped --network cwb-mri-internal --memory 24g --memory-swap 24g --cpus 4 --shm-size 2g --device nvidia.com/gpu=0 --read-only --tmpfs /tmp:rw,size=2g -e HOME=/tmp -e OMP_NUM_THREADS=4 -e PYTHONPATH=/app -e MRI_INPUT_ROOT=/input -e MRI_OUTPUT_ROOT=/output/service -e MRI_MANIFEST=/config/manifest.json -e MRI_TOKEN_FILE=/config/token -v /mnt/nas/data:/input:ro -v "$PWD/config:/config:ro" -v "$PWD/weights:/weights:ro" -v "$PWD/outputs:/output" -v "$PWD/examples/mri_segmentation:/app/examples/mri_segmentation:ro" --entrypoint python3 cwb-totalsegmentator-mri:prototype -m uvicorn examples.mri_segmentation.service:from_env --factory --host 0.0.0.0 --port 8093 --workers 1 --no-access-log

docker create --name cwb-totalsegmentator-mri-ingress --restart unless-stopped --network bridge -p 127.0.0.1:18093:8093 --read-only --memory 128m --cpus .5 -v "$PWD/examples/mri_segmentation/loopback_proxy.py:/relay.py:ro" --entrypoint python3 cwb-totalsegmentator-mri:prototype /relay.py
docker network connect cwb-mri-internal cwb-totalsegmentator-mri-ingress
docker start cwb-totalsegmentator-mri-ingress
