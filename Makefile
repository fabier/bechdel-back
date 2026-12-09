#-------------
# Main commands
#-------------

# Complete command to build and run docker locally
local-build-run:docker-build-local docker-run

# Complete command to build, push and deploy
cloud-build-push-deploy:docker-build-cloud docker-push docker-deploy

#-------------
# Internal commands
#-------------

# Run uvicorn locally
run-api:
	uvicorn api.fast:app --reload

# Build docker locally
docker-build-local:
	docker build --no-cache --platform linux/amd64 -t ${IMAGE_NAME}:dev .

# Run docker locally
docker-run:
	docker run --env-file .env \
		-p 8001:8080 \
		-v ~/.config/gcloud/application_default_credentials.json:/tmp/keys/gackey.json:ro \
		-e GOOGLE_APPLICATION_CREDENTIALS=/tmp/keys/gackey.json \
		${IMAGE_NAME}:dev

# Build docker for cloud
docker-build-cloud:
	docker build --no-cache --platform linux/amd64 -t ${GAR_IMAGE_NAME}:prod .

# Push docker image
docker-push:
	docker push ${GAR_IMAGE_NAME}:prod

# Deploy docker image to Google Cloud
docker-deploy:
	gcloud run deploy ${CLOUD_RUN_SERVICE_NAME} \
		--image ${GAR_IMAGE_NAME}:prod \
		--allow-unauthenticated \
		--env-vars-file production.env \
		--region ${GCP_REGION}
