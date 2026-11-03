#!/bin/sh
set -eu
docker stop -t 30 cwb-totalsegmentator-mri-ingress cwb-totalsegmentator-mri-service
