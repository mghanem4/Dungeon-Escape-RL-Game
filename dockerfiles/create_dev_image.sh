#!/bin/bash

IMAGE_NAME="ghcr.io/hamzaalsarakbi/dungeon-escape"
IMAGE_TAG="dev"
DOCKERFILE_PATH="./dockerfiles/Dockerfile.dev"

echo "Building Docker image $IMAGE_NAME:$IMAGE_TAG from $DOCKERFILE_PATH"
docker build --platform=linux/amd64 -t "$IMAGE_NAME:$IMAGE_TAG" .. -f "$DOCKERFILE_PATH"
if [ $? -ne 0 ]; then
    echo "Error: Docker build failed."
    exit 1
fi

# echo "Pushing Docker image to GitHub Container Registry"
# docker push "$IMAGE_NAME:$IMAGE_TAG"
# if [ $? -ne 0 ]; then
#     echo "Error: Docker push failed. Are you logged in?"
#     exit 1
# fi