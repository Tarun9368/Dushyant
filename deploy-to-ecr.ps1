# Stop execution on error
$ErrorActionPreference = "Stop"

# Variables
$REGION = "eu-north-1"
$ACCOUNT_ID = "910504055599"
$REPO_NAME = "acs-playerai-repo"
$IMAGE_TAG = "latest"
$ECR_URL = "$ACCOUNT_ID.dkr.ecr.$REGION.amazonaws.com"

Write-Host "Logging in to Amazon ECR..."
aws ecr get-login-password --region $REGION | docker login --username AWS --password-stdin $ECR_URL

Write-Host " Building Docker image for Linux AMD64..."
# docker buildx build --no-cache -f Dockerfile_lambda --platform linux/amd64 --provenance=false -t "${REPO_NAME}:${IMAGE_TAG}" .
docker buildx build -f Dockerfile_lambda --platform linux/amd64 --provenance=false -t "${REPO_NAME}:${IMAGE_TAG}" .

Write-Host " Tagging image..."
docker tag "${REPO_NAME}:${IMAGE_TAG}" "${ECR_URL}/${REPO_NAME}:${IMAGE_TAG}"

Write-Host " Pushing image to ECR..."
docker push "${ECR_URL}/${REPO_NAME}:${IMAGE_TAG}"

Write-Host "Docker image pushed successfully"
