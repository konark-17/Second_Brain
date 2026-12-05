# System Architecture Notes

## Overview
Our backend services run as stateless containers behind an API gateway.
All persistent state lives in PostgreSQL 16 (primary + 1 read replica) and Redis 7 for short-lived session caching.

## Caching Strategy
- User profile reads use a read-through cache in Redis with a 300-second TTL.
- Cache invalidation happens synchronously on profile updates to prevent stale reads.
- If Redis is unreachable, requests fall back to the PostgreSQL read replica with circuit breaking enabled.

## Rate Limiting
Public endpoints enforce a token-bucket rate limit of 120 requests per minute per IP.
Internal service-to-service calls bypass rate limiting using signed mTLS certificates.
