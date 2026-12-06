# Production Incident Runbook

## Database Connection Pool Exhaustion (ERR-4092)
Symptom: API returns HTTP 503 with error code `ERR-4092` (`PG-POOL-EXHAUSTED`).
Root Cause: Long-running analytical queries on the primary database hold connections beyond the 30s timeout.
Immediate Mitigation:
1. Run `SELECT pid, now() - query_start AS duration, query FROM pg_stat_activity WHERE state = 'active';`
2. Terminate offending analytical queries with `SELECT pg_terminate_backend(<pid>);`.
3. Route reporting traffic to the read replica by setting `USE_READ_REPLICA=true` in the config service.

## High Memory Pressure on Worker Nodes (ERR-5108)
Symptom: Background workers restart with OOMKilled (`ERR-5108`).
Mitigation: Reduce `WORKER_CONCURRENCY` from 16 to 8 and verify batch chunk sizes do not exceed 500 records.
