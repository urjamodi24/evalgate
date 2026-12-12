# Lumora Notes API Reference (v2)

This is a fictional API reference for the fictional Lumora Notes product. It is synthetic test data for the evaluation harness.

## 1. Basics

The base URL is https://api.lumora.example/v2. All requests and responses use JSON. All timestamps are ISO 8601 strings in UTC. The maximum request body size is 1 MB.

API access is available on the Team and Enterprise plans.

## 2. Authentication

Requests are authenticated with an API key sent in the Authorization header as a Bearer token. Live keys start with the prefix lum_live_ and test keys start with the prefix lum_test_. Test keys only access a sandbox workspace. Keys can be rotated from the admin console, and a rotated key keeps working for 24 hours.

## 3. Rate Limits

Team plan keys are limited to 120 requests per minute. Enterprise plan keys are limited to 600 requests per minute. When a client exceeds the limit, the API returns HTTP 429 with a Retry-After header that gives the number of seconds to wait.

## 4. Pagination

List endpoints use cursor-based pagination. The default page size is 50 items and the maximum page size is 200 items. Pass the next_cursor value from a response as the cursor parameter to get the next page.

## 5. Endpoints

GET /notes lists notes. POST /notes creates a note. GET /notes/{id} returns one note. PATCH /notes/{id} updates a note. DELETE /notes/{id} moves a note to the Trash; it can be restored for 30 days.

PATCH requests must include the note's current version number. If the version does not match, the API returns HTTP 409 with the error code version_conflict.

## 6. Idempotency

POST requests accept an Idempotency-Key header. If the same key is sent again within 24 hours, the API returns the original response instead of creating a duplicate.

## 7. Webhooks

Webhooks are sent for three events: note.created, note.updated and note.deleted. Each webhook is signed with HMAC-SHA256, and the signature is sent in the X-Lumora-Signature header. Failed webhook deliveries are retried up to 5 times with exponential backoff over 24 hours.

## 8. Errors

Errors return a JSON body with a code field. The error codes are: 400 validation_error, 401 invalid_api_key, 403 insufficient_scope, 404 not_found, 409 version_conflict, and 429 rate_limited.

## 9. Versioning and SDKs

API v1 is deprecated and will be shut down on January 31, 2027. Official SDKs are available for Python and JavaScript.
