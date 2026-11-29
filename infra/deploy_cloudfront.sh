#!/usr/bin/env bash
# Deploy PerfLens to AWS ($0.00/mo idle serverless)
# Stack: CloudFront + Private S3 (OAC) + AWS Lambda Function URL (/api/*) + On-Demand Amazon Bedrock
set -euo pipefail

export AWS_DEFAULT_REGION="${AWS_DEFAULT_REGION:-us-west-2}"
if ! aws sts get-caller-identity >/dev/null 2>&1; then
  unset AWS_ACCESS_KEY_ID AWS_SECRET_ACCESS_KEY AWS_SESSION_TOKEN
  export AWS_PROFILE="${AWS_PROFILE:-portfolio}"
fi

ROOT_DIR="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT_DIR"

ACCOUNT_ID="$(aws sts get-caller-identity --query Account --output text)"
REGION="$AWS_DEFAULT_REGION"
APP_SLUG="perflens"
BUCKET_NAME="${APP_SLUG}-web-${ACCOUNT_ID}-${REGION}"
FN_NAME="${APP_SLUG}-api-origin"
DIST_COMMENT="perflens-ai-infra-workbench"
ROLE_ARN="arn:aws:iam::${ACCOUNT_ID}:role/DeskPilotBedrockApiRole"

echo "[1/5] Ensuring private S3 bucket: s3://${BUCKET_NAME}"
if ! aws s3api head-bucket --bucket "$BUCKET_NAME" 2>/dev/null; then
  aws s3api create-bucket \
    --bucket "$BUCKET_NAME" \
    --region "$REGION" \
    --create-bucket-configuration LocationConstraint="$REGION" >/dev/null
  aws s3api put-public-access-block \
    --bucket "$BUCKET_NAME" \
    --public-access-block-configuration BlockPublicAcls=true,IgnorePublicAcls=true,BlockPublicPolicy=true,RestrictPublicBuckets=true
fi

echo "[2/5] Packaging AWS Lambda bundle (perflens + compact HF seed + benchmark snapshot)"
BUILD_DIR="$ROOT_DIR/.aws-build"
rm -rf "$BUILD_DIR" "$ROOT_DIR/lambda_bundle.zip"
mkdir -p "$BUILD_DIR"
cp -R "$ROOT_DIR/perflens" "$BUILD_DIR/perflens"
find "$BUILD_DIR" -name "__pycache__" -exec rm -rf {} + 2>/dev/null || true
(cd "$BUILD_DIR" && zip -qr "$ROOT_DIR/lambda_bundle.zip" perflens)
ls -lh "$ROOT_DIR/lambda_bundle.zip"

echo "[3/5] Deploying AWS Lambda Function: ${FN_NAME}"
if aws lambda get-function --function-name "$FN_NAME" >/dev/null 2>&1; then
  aws lambda update-function-code \
    --function-name "$FN_NAME" \
    --zip-file "fileb://$ROOT_DIR/lambda_bundle.zip" >/dev/null
  aws lambda wait function-updated --function-name "$FN_NAME"
else
  aws lambda create-function \
    --function-name "$FN_NAME" \
    --runtime python3.12 \
    --role "$ROLE_ARN" \
    --handler perflens.server.lambda_handler \
    --timeout 30 \
    --memory-size 512 \
    --zip-file "fileb://$ROOT_DIR/lambda_bundle.zip" >/dev/null
  aws lambda wait function-active-v2 --function-name "$FN_NAME"
fi

if ! aws lambda get-function-url-config --function-name "$FN_NAME" >/dev/null 2>&1; then
  aws lambda create-function-url-config \
    --function-name "$FN_NAME" \
    --auth-type NONE >/dev/null
  aws lambda add-permission \
    --function-name "$FN_NAME" \
    --statement-id PublicFunctionUrlInvoke \
    --action lambda:InvokeFunctionUrl \
    --principal "*" \
    --function-url-auth-type NONE >/dev/null 2>&1 || true
  aws lambda add-permission \
    --function-name "$FN_NAME" \
    --statement-id PublicFunctionInvoke \
    --action lambda:InvokeFunction \
    --principal "*" >/dev/null 2>&1 || true
fi

FN_URL="$(aws lambda get-function-url-config --function-name "$FN_NAME" --query FunctionUrl --output text)"
FN_DOMAIN="$(echo "$FN_URL" | sed -E 's#https?://([^/]+)/?#\1#')"
echo "    Lambda Function URL: ${FN_URL}"

echo "[4/5] Syncing static editorial UI & Excalidraw assets to S3"
aws s3 sync "$ROOT_DIR/web/" "s3://${BUCKET_NAME}/" --delete

echo "[5/5] Ensuring CloudFront OAC + Distribution (${DIST_COMMENT})"
OAC_ID="$(aws cloudfront list-origin-access-controls --query "OriginAccessControlList.Items[?Name=='${APP_SLUG}-oac'].Id | [0]" --output text)"
if [ -z "$OAC_ID" ] || [ "$OAC_ID" = "None" ]; then
  OAC_ID="$(aws cloudfront create-origin-access-control --origin-access-control-config "{
    \"Name\": \"${APP_SLUG}-oac\",
    \"Description\": \"OAC for ${BUCKET_NAME}\",
    \"SigningProtocol\": \"sigv4\",
    \"SigningBehavior\": \"always\",
    \"OriginAccessControlOriginType\": \"s3\"
  }" --query "OriginAccessControl.Id" --output text)"
fi

EXISTING_DIST_ID="$(aws cloudfront list-distributions --query "DistributionList.Items[?Comment=='${DIST_COMMENT}'].Id | [0]" --output text)"
if [ -z "$EXISTING_DIST_ID" ] || [ "$EXISTING_DIST_ID" = "None" ]; then
  CALLER_REF="${APP_SLUG}-$(date +%s)"
  DIST_JSON="$(aws cloudfront create-distribution --distribution-config "{
    \"CallerReference\": \"${CALLER_REF}\",
    \"Comment\": \"${DIST_COMMENT}\",
    \"Enabled\": true,
    \"DefaultRootObject\": \"index.html\",
    \"Origins\": {
      \"Quantity\": 2,
      \"Items\": [
        {
          \"Id\": \"s3-web\",
          \"DomainName\": \"${BUCKET_NAME}.s3.${REGION}.amazonaws.com\",
          \"OriginAccessControlId\": \"${OAC_ID}\",
          \"S3OriginConfig\": { \"OriginAccessIdentity\": \"\" }
        },
        {
          \"Id\": \"lambda-api\",
          \"DomainName\": \"${FN_DOMAIN}\",
          \"CustomOriginConfig\": {
            \"HTTPPort\": 80,
            \"HTTPSPort\": 443,
            \"OriginProtocolPolicy\": \"https-only\",
            \"OriginSslProtocols\": { \"Quantity\": 1, \"Items\": [\"TLSv1.2\"] },
            \"OriginReadTimeout\": 30,
            \"OriginKeepaliveTimeout\": 5
          }
        }
      ]
    },
    \"DefaultCacheBehavior\": {
      \"TargetOriginId\": \"s3-web\",
      \"ViewerProtocolPolicy\": \"redirect-to-https\",
      \"AllowedMethods\": { \"Quantity\": 2, \"Items\": [\"GET\", \"HEAD\"], \"CachedMethods\": { \"Quantity\": 2, \"Items\": [\"GET\", \"HEAD\"] } },
      \"Compress\": true,
      \"CachePolicyId\": \"658327ea-f89d-4fab-a63d-7e88639e58f6\"
    },
    \"CacheBehaviors\": {
      \"Quantity\": 1,
      \"Items\": [
        {
          \"PathPattern\": \"/api/*\",
          \"TargetOriginId\": \"lambda-api\",
          \"ViewerProtocolPolicy\": \"https-only\",
          \"AllowedMethods\": {
            \"Quantity\": 7,
            \"Items\": [\"GET\", \"HEAD\", \"OPTIONS\", \"PUT\", \"POST\", \"PATCH\", \"DELETE\"],
            \"CachedMethods\": { \"Quantity\": 2, \"Items\": [\"GET\", \"HEAD\"] }
          },
          \"Compress\": true,
          \"CachePolicyId\": \"4135ea2d-6df8-44a3-9df3-4b5a84be39ad\",
          \"OriginRequestPolicyId\": \"b689b0a8-53d0-40ab-baf2-68738e2966ac\"
        }
      ]
    },
    \"PriceClass\": \"PriceClass_100\"
  }")"
  DIST_ID="$(echo "$DIST_JSON" | python3 -c "import sys,json; print(json.load(sys.stdin)['Distribution']['Id'])")"
else
  DIST_ID="$EXISTING_DIST_ID"
fi

DIST_DOMAIN="$(aws cloudfront get-distribution --id "$DIST_ID" --query "Distribution.DomainName" --output text)"
DIST_ARN="arn:aws:cloudfront::${ACCOUNT_ID}:distribution/${DIST_ID}"

aws s3api put-bucket-policy --bucket "$BUCKET_NAME" --policy "{
  \"Version\": \"2012-10-17\",
  \"Statement\": [{
    \"Sid\": \"AllowCloudFrontServicePrincipalReadOnly\",
    \"Effect\": \"Allow\",
    \"Principal\": { \"Service\": \"cloudfront.amazonaws.com\" },
    \"Action\": \"s3:GetObject\",
    \"Resource\": \"arn:aws:s3:::${BUCKET_NAME}/*\",
    \"Condition\": { \"StringEquals\": { \"AWS:SourceArn\": \"${DIST_ARN}\" } }
  }]
}"

aws cloudfront create-invalidation --distribution-id "$DIST_ID" --paths "/*" >/dev/null
echo "=================================================="
echo "CloudFront Distribution ID : ${DIST_ID}"
echo "Live Workbench URL         : https://${DIST_DOMAIN}"
echo "Lambda Origin URL          : ${FN_URL}"
echo "=================================================="
