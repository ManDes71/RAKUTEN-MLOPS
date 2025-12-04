#!/bin/bash
set -e

echo "Fixing permissions..."
sudo chown -R $(id -u):$(id -g) mlruns models artifacts logs data

echo "Monitoring..."
make monitoring

echo "Training models..."
make train-gpu

#docker container stop ml-api
#make down
#make clean
#make full-stack
#make test
